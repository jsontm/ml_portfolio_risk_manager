"""Tests for pure-stdlib multi-factor OLS + Newey-West HAC attribution and WF ledger parity."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from src.cli import main as cli_main
from src.data.json_functions import AlignedStockDataset
from src.data.synthetic import generate_regime_stress_dataset
from src.reporting.attribution import (
    build_attribution_report_dict,
    build_dataset_factors,
    compute_suite_attribution,
    fit_factor_attribution,
    format_attribution_report,
)
from src.reporting.export_web_data import (
    FACTORS_BUDGET_BYTES,
    build_compact_walk_forward_ledgers,
    decode_factor_bps,
    encode_factor_bps,
    splice_walk_forward_wealth,
    verify_bundle_budgets,
)
from src.reporting.main_report import build_default_strategies, load_named_dataset
from src.reporting.metrics import run_portfolio_backtest
from src.reporting.walk_forward import (
    resolve_default_walk_forward_schedule,
    run_embargoed_walk_forward,
)


def _direct_reference_hac_se(
    y: list[float],
    factors: list[list[float]],
    lag: int,
) -> tuple[list[float], list[float]]:
    """Independent brute-force 2x2/3x3 normal-equation + Bartlett HAC reference."""
    n = len(y)
    p = len(factors) + 1
    x = [[1.0] + [factors[k][t] for k in range(p - 1)] for t in range(n)]

    # Form X'X and X'y directly
    xtx = [[sum(x[t][i] * x[t][j] for t in range(n)) for j in range(p)] for i in range(p)]
    xty = [sum(x[t][i] * y[t] for t in range(n)) for i in range(p)]

    # Simple Gauss-Jordan on raw X'X for tiny synthetic p=3
    aug = [xtx[i][:] + [1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(p):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(2 * p)]
    inv = [row[p:] for row in aug]
    beta = [sum(inv[i][j] * xty[j] for j in range(p)) for i in range(p)]
    u = [y[t] - sum(x[t][j] * beta[j] for j in range(p)) for t in range(n)]

    # Gamma_0 and symmetrized Bartlett sum
    s_nw = [
        [sum(x[t][i] * x[t][j] * u[t] * u[t] for t in range(n)) for j in range(p)]
        for i in range(p)
    ]
    for k in range(1, lag + 1):
        w = 1.0 - float(k) / float(lag + 1)
        for i in range(p):
            for j in range(p):
                g_k = sum(x[t][i] * u[t] * x[t - k][j] * u[t - k] for t in range(k, n))
                g_kt = sum(x[t - k][i] * u[t - k] * x[t][j] * u[t] for t in range(k, n))
                s_nw[i][j] += w * (g_k + g_kt)

    # Sandwich (n / (n - p)) * inv @ s_nw @ inv
    tmp = [[sum(inv[i][m] * s_nw[m][j] for m in range(p)) for j in range(p)] for i in range(p)]
    cov = [[sum(tmp[i][m] * inv[m][j] for m in range(p)) for j in range(p)] for i in range(p)]
    dof_scale = float(n) / float(n - p)
    ses = [math.sqrt(dof_scale * cov[i][i]) for i in range(p)]
    return beta, ses


def test_ols_hc1_and_symmetrized_bartlett_hac_exact_identities() -> None:
    rng = random.Random(202607)
    n = 400
    f1 = [rng.gauss(0.0004, 0.011) for _ in range(n)]
    f2 = [rng.gauss(0.0001, 0.008) for _ in range(n)]

    # Strongly autocorrelated AR(1) residuals (phi = 0.72) with heteroskedasticity.
    u: list[float] = []
    prev_u = 0.0
    for t in range(n):
        vol_mult = 1.0 + 30.0 * abs(f1[t])
        eps = rng.gauss(0.0, 0.004 * vol_mult)
        cur = 0.72 * prev_u + eps
        u.append(cur)
        prev_u = cur

    true_alpha_daily = 0.00025
    y = [true_alpha_daily + 0.85 * f1[t] - 0.35 * f2[t] + u[t] for t in range(n)]

    # 1. Exact HC1 parity when nw_lag=0.
    res_hc1 = fit_factor_attribution(
        y,
        [f1, f2],
        factor_names=("F1", "F2"),
        strategy_name="synth_ar1",
        nw_lag=0,
    )
    ref_beta, ref_se_hc1 = _direct_reference_hac_se(y, [f1, f2], lag=0)
    assert res_hc1.daily_alpha == pytest.approx(ref_beta[0], abs=1e-13)
    assert res_hc1.exposures[0].beta == pytest.approx(ref_beta[1], abs=1e-13)
    assert res_hc1.exposures[1].beta == pytest.approx(ref_beta[2], abs=1e-13)
    assert res_hc1.annualized_alpha_se_hac == pytest.approx(ref_se_hc1[0] * 252.0, abs=1e-12)
    assert res_hc1.exposures[0].se_hac == pytest.approx(ref_se_hc1[1], abs=1e-12)
    assert res_hc1.exposures[1].se_hac == pytest.approx(ref_se_hc1[2], abs=1e-12)

    # 2. Exact symmetrized Bartlett Newey-West HAC parity when nw_lag=5.
    res_nw5 = fit_factor_attribution(
        y,
        [f1, f2],
        factor_names=("F1", "F2"),
        strategy_name="synth_ar1",
        nw_lag=5,
    )
    _, ref_se_nw5 = _direct_reference_hac_se(y, [f1, f2], lag=5)
    assert res_nw5.nw_lag == 5
    assert res_nw5.annualized_alpha_se_hac == pytest.approx(ref_se_nw5[0] * 252.0, abs=1e-12)
    assert res_nw5.exposures[0].se_hac == pytest.approx(ref_se_nw5[1], abs=1e-12)
    assert res_nw5.exposures[1].se_hac == pytest.approx(ref_se_nw5[2], abs=1e-12)

    # Positive AR(1) residual persistence must strictly inflate alpha SE vs HC1.
    assert res_nw5.annualized_alpha_se_hac > 1.5 * res_hc1.annualized_alpha_se_hac

    # 3. Exact arithmetic annualized excess-return decomposition identity.
    contrib_sum = res_nw5.annualized_alpha + sum(
        exp.annualized_return_contrib for exp in res_nw5.exposures
    )
    assert contrib_sum == pytest.approx(res_nw5.annualized_excess_return, abs=1e-12)

    # 4. Exact excess-return invariance under arbitrary time-varying risk-free shifts.
    rf = [0.0001 + 0.00005 * math.sin(t / 20.0) for t in range(n)]
    y_plus_rf = [y[t] + rf[t] for t in range(n)]
    res_with_rf = fit_factor_attribution(
        y_plus_rf,
        [f1, f2],
        factor_names=("F1", "F2"),
        risk_free_returns=rf,
        nw_lag=5,
    )
    assert res_with_rf.annualized_alpha == pytest.approx(res_nw5.annualized_alpha, abs=1e-13)
    assert res_with_rf.annualized_alpha_se_hac == pytest.approx(
        res_nw5.annualized_alpha_se_hac, abs=1e-13
    )
    assert res_with_rf.r_squared == pytest.approx(res_nw5.r_squared, abs=1e-13)


def test_noiseless_exact_fit_and_collinearity_guards() -> None:
    rng = random.Random(19)
    n = 120
    f1 = [rng.gauss(0.0003, 0.01) for _ in range(n)]
    f2 = [rng.gauss(0.0, 0.008) for _ in range(n)]

    # Exact noiseless replication (mirrors equal_weight on Market (EW) at 0 bps).
    exact = fit_factor_attribution(
        f1,
        [f1, f2],
        factor_names=("MKT", "TREND"),
        strategy_name="equal_weight",
        nw_lag=3,
    )
    assert exact.annualized_alpha == pytest.approx(0.0, abs=1e-12)
    assert exact.exposures[0].beta == pytest.approx(1.0, abs=1e-12)
    assert exact.exposures[1].beta == pytest.approx(0.0, abs=1e-12)
    assert exact.r_squared == pytest.approx(1.0, abs=1e-12)
    assert exact.information_ratio == pytest.approx(0.0, abs=1e-12)
    # Must serialize as strictly valid RFC 8259 JSON (no NaN / Infinity).
    dumped = json.dumps(exact.to_dict(), allow_nan=False)
    assert '"r_squared": 1.0' in dumped

    # Perfectly collinear factor columns must raise ValueError cleanly.
    f1_dup = [2.5 * v for v in f1]
    with pytest.raises(ValueError, match="singular or nearly collinear"):
        fit_factor_attribution(f1, [f1, f1_dup], factor_names=("F1", "F1_DUP"))

    # Zero-variance factor column must raise ValueError cleanly.
    zeros = [0.0] * n
    with pytest.raises(ValueError, match="near-zero variance"):
        fit_factor_attribution(f1, [f1, zeros], factor_names=("F1", "ZERO"))

    # Too-short sample must raise ValueError cleanly.
    with pytest.raises(ValueError, match="Insufficient observations"):
        fit_factor_attribution(f1[:4], [f1[:4], f2[:4]], factor_names=("F1", "F2"))


def test_dataset_factor_builders_and_strict_zero_lookahead() -> None:
    # 1. Cross-asset macro ETFs trigger 4-factor macro_etf model.
    modern = load_named_dataset("modern_regimes")
    macro_factors = build_dataset_factors(modern, dataset_name="modern_regimes")
    assert macro_factors.model_type == "macro_etf"
    assert macro_factors.factor_names == ("SPY", "TLT", "GLD", "DBC")
    assert macro_factors.n_periods == modern.n_periods
    assert all(len(col) == modern.n_periods for col in macro_factors.factor_excess_returns)

    # 2. Equity universe triggers 3-factor equity_style model with zero lookahead.
    base_ds = load_named_dataset("big")
    base_factors = build_dataset_factors(base_ds, dataset_name="big")
    assert base_factors.model_type == "equity_style"
    assert base_factors.factor_names == ("MKT", "TREND", "LOWVOL")
    assert base_factors.n_periods == base_ds.n_periods

    # Perturb returns from t0 = 300 onward dramatically; all days < t0 must be bit-identical.
    t0 = 300
    perturbed_matrix = list(base_ds.return_matrix)
    for t in range(t0, base_ds.n_periods):
        perturbed_matrix[t] = tuple(
            (0.95 if i % 2 == 0 else -0.45) for i in range(base_ds.n_assets)
        )
    perturbed_returns = {
        tk: tuple(perturbed_matrix[t][i] for t in range(base_ds.n_periods))
        for i, tk in enumerate(base_ds.tickers)
    }
    perturbed_ds = AlignedStockDataset(
        tickers=base_ds.tickers,
        dates=base_ds.dates,
        price_dates=base_ds.price_dates,
        prices=base_ds.prices,
        returns=perturbed_returns,
        return_matrix=tuple(perturbed_matrix),
        uses_adjusted_close=dict(base_ds.uses_adjusted_close),
        anomalies=(),
        risk_free_returns=base_ds.risk_free_returns,
    )
    pert_factors = build_dataset_factors(perturbed_ds, dataset_name="big_perturbed")

    for k in range(base_factors.n_factors):
        assert pert_factors.factor_excess_returns[k][:t0] == (
            base_factors.factor_excess_returns[k][:t0]
        )


def test_cli_attribution_report_json_and_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_json = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--mc-trials",
            "20",
            "--no-write",
            "--attribution-report",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    attr = payload["datasets"]["increasing"]["attribution_report"]
    assert attr["model_type"] == "equity_style"
    assert attr["factor_names"] == ["MKT", "TREND", "LOWVOL"]
    assert len(attr["strategies"]) == 13
    ew_row = next(s for s in attr["strategies"] if s["strategy_name"] == "equal_weight")
    assert ew_row["r_squared"] > 0.999
    assert ew_row["exposures"][0]["beta"] == pytest.approx(1.0, abs=0.01)

    rc_text = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--mc-trials",
            "15",
            "--no-write",
            "--attribution-report",
        ]
    )
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "Multi-Factor HAC Attribution (increasing" in out_text
    assert "b_MKT" in out_text
    assert "b_TREND" in out_text

    # Verify graceful skip formatting when attribution is skipped.
    skipped_text = format_attribution_report(
        {"dataset": "tiny", "skipped_reason": "Insufficient observations"}
    )
    assert "skipped (Insufficient observations)" in skipped_text


def test_walk_forward_compact_ledger_exact_algebraic_splice_parity() -> None:
    ds = generate_regime_stress_dataset(seed=23, n_assets=6)
    strategies = build_default_strategies(seed=42, cost_bps=15.0, suite="all")

    # Include a diverse subset including long-short ls_tsmom to verify L/S fold switches too.
    selected_keys = {
        "equal_weight",
        "composite_lb_ftrl",
        "block_ram",
        "online_erc",
        "tsmom_vol_scaled",
        "ls_tsmom",
        "bocpd_schur",
    }
    results_by_name = {}
    for key, strat in strategies:
        if key in selected_keys or strat.name in selected_keys:
            res = run_portfolio_backtest(strat, ds, cost_bps=15.0)
            results_by_name[res.strategy_name] = res

    strategy_ids = list(results_by_name.keys())
    ew_res = results_by_name["equal_weight"]
    ledgers = build_compact_walk_forward_ledgers(
        ds,
        results_by_name,
        strategy_ids,
        dataset_name="synth_stress",
        equal_weight_result=ew_res,
        cost_bps=15.0,
    )
    assert ledgers is not None
    min_train, test_days, embargo_days = resolve_default_walk_forward_schedule(ds.n_periods)
    oos_start = ledgers["oos_start"]
    assert oos_start == min_train + embargo_days

    cum_traces = {sid: res.cumulative_net_returns for sid, res in results_by_name.items()}
    non_ew_map = {sid: res for sid, res in results_by_name.items() if sid != "equal_weight"}

    for metric in ("sharpe", "calmar", "return"):
        for window_mode in ("expanding", "rolling"):
            run_key = f"{metric}_{window_mode}"
            assert run_key in ledgers["runs"]
            run_obj = ledgers["runs"][run_key]
            spliced = splice_walk_forward_wealth(
                run_obj["folds"],
                oos_start,
                cum_traces,
                strategy_ids,
            )
            direct_wf = run_embargoed_walk_forward(
                ds,
                non_ew_map,
                dataset_name="synth_stress",
                equal_weight_result=ew_res,
                min_train_days=min_train,
                test_days=test_days,
                embargo_days=embargo_days,
                selection_metric=metric,
                window_mode=window_mode,
                top_m=1,
                cost_bps=15.0,
            )
            expected = list(direct_wf.stitched_result.cumulative_net_returns)
            assert len(spliced) == len(expected)
            max_err = max(abs(a - b) for a, b in zip(spliced, expected, strict=True))
            assert max_err < 1e-12, f"{run_key}: max splice err {max_err:.3e}"


def test_factors_budget_fail_closed_and_quantization_accuracy(tmp_path: Path) -> None:
    modern = load_named_dataset("modern_regimes")
    factor_set = build_dataset_factors(modern, dataset_name="modern_regimes")

    # Verify quantized 1-bps encoding stays well below 100 KB on 20Y modern_regimes.
    factors_payload = {
        "schema_version": 4,
        "id": "modern_regimes",
        "model_type": factor_set.model_type,
        "n_periods": factor_set.n_periods,
        "scale": 10000,
        "factors": [
            {
                "id": fn,
                "label": fl,
                "excess_bps": encode_factor_bps(fs, scale=10_000.0),
            }
            for fn, fl, fs in zip(
                factor_set.factor_names,
                factor_set.factor_labels,
                factor_set.factor_excess_returns,
                strict=True,
            )
        ],
    }
    fpath = tmp_path / "factors_modern_regimes.json"
    fpath.write_text(json.dumps(factors_payload, separators=(",", ":")), encoding="utf-8")
    sizes = verify_bundle_budgets({"factors_modern_regimes.json": fpath})
    assert sizes["factors_modern_regimes.json"] <= FACTORS_BUDGET_BYTES

    # Oversized factors_*.json must fail closed.
    oversized = tmp_path / "factors_oversized.json"
    oversized.write_bytes(b"x" * (FACTORS_BUDGET_BYTES + 1))
    with pytest.raises(ValueError, match="payload budget exceeded"):
        verify_bundle_budgets({"factors_oversized.json": oversized})

    # Quantized factor bps must preserve betas (< 0.001) and annualized alpha (< 0.05%/yr).
    strategies = dict(build_default_strategies(seed=42, cost_bps=10.0, suite="all"))
    tsmom_res = run_portfolio_backtest(strategies["tsmom_vol_scaled"], modern, cost_bps=10.0)
    full_attr = fit_factor_attribution(
        tsmom_res.net_returns,
        factor_set.factor_excess_returns,
        factor_names=factor_set.factor_names,
        risk_free_returns=modern.risk_free_returns,
    )
    quant_cols = [
        decode_factor_bps(encode_factor_bps(col, scale=10_000.0), scale=10_000.0)
        for col in factor_set.factor_excess_returns
    ]
    quant_attr = fit_factor_attribution(
        tsmom_res.net_returns,
        quant_cols,
        factor_names=factor_set.factor_names,
        risk_free_returns=modern.risk_free_returns,
    )
    assert abs(full_attr.annualized_alpha - quant_attr.annualized_alpha) < 5e-4
    assert abs(full_attr.r_squared - quant_attr.r_squared) < 5e-4
    for exp_f, exp_q in zip(full_attr.exposures, quant_attr.exposures, strict=True):
        assert abs(exp_f.beta - exp_q.beta) < 1e-3
        assert abs(exp_f.se_hac - exp_q.se_hac) < 1e-3


def test_nodejs_cross_language_parity_ols_hac_and_wf_splice() -> None:
    if shutil.which("node") is None:
        pytest.skip("node binary not available for JS/Python cross-language parity check")

    modern = load_named_dataset("modern_regimes")
    strats = dict(build_default_strategies(seed=42, cost_bps=10.0, suite="all"))
    sample_keys = ("equal_weight", "tsmom_vol_scaled", "ls_tsmom", "block_ram", "online_erc")
    results = {
        strats[k].name: run_portfolio_backtest(strats[k], modern, cost_bps=10.0)
        for k in sample_keys
    }
    factor_set, attrs = compute_suite_attribution(
        modern,
        [results["tsmom_vol_scaled"], results["ls_tsmom"]],
        dataset_name="modern_regimes",
    )
    report_dict = build_attribution_report_dict(factor_set, attrs)
    assert len(report_dict["strategies"]) == 2

    # Build compact walk-forward ledger on a fast 6-asset stress dataset for exact WF splice check.
    synth = generate_regime_stress_dataset(seed=31, n_assets=6)
    synth_strats = dict(build_default_strategies(seed=42, cost_bps=10.0, suite="all"))
    synth_results = {
        synth_strats[k].name: run_portfolio_backtest(synth_strats[k], synth, cost_bps=10.0)
        for k in sample_keys
    }
    synth_ids = list(synth_results.keys())
    ledgers = build_compact_walk_forward_ledgers(
        synth,
        synth_results,
        synth_ids,
        dataset_name="synth",
        equal_weight_result=synth_results["equal_weight"],
        cost_bps=10.0,
    )
    assert ledgers is not None

    min_train, test_days, embargo_days = resolve_default_walk_forward_schedule(synth.n_periods)
    non_ew_synth = {k: v for k, v in synth_results.items() if k != "equal_weight"}
    wf_direct = run_embargoed_walk_forward(
        synth,
        non_ew_synth,
        dataset_name="synth",
        equal_weight_result=synth_results["equal_weight"],
        min_train_days=min_train,
        test_days=test_days,
        embargo_days=embargo_days,
        selection_metric="sharpe",
        window_mode="rolling",
        top_m=1,
        cost_bps=10.0,
    )

    rf = modern.risk_free_returns
    y_tsmom = [
        results["tsmom_vol_scaled"].net_returns[t] - (rf[t] if rf is not None else 0.0)
        for t in range(modern.n_periods)
    ]
    y_ls = [
        results["ls_tsmom"].net_returns[t] - (rf[t] if rf is not None else 0.0)
        for t in range(modern.n_periods)
    ]

    repo_root = Path(__file__).resolve().parents[2]
    math_url = (repo_root / "web" / "js" / "math.js").as_uri()
    js_script = (
        f"import {{ computeFactorAttributionOLS, spliceWalkForwardTrace }} "
        f"from '{math_url}';\n"
        "const chunks = [];\n"
        "for await (const c of process.stdin) chunks.push(c);\n"
        "const inp = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
        "const attr1 = computeFactorAttributionOLS(inp.y_tsmom, inp.factors, "
        "{ factorIds: inp.factor_names, factorLabels: inp.factor_labels });\n"
        "const attr2 = computeFactorAttributionOLS(inp.y_ls, inp.factors, "
        "{ factorIds: inp.factor_names, factorLabels: inp.factor_labels });\n"
        "const wf = spliceWalkForwardTrace(inp.wf_folds, inp.oos_start, "
        "(id) => inp.synth_traces[id], inp.synth_ids, inp.ew_day0_factor);\n"
        "console.log(JSON.stringify({\n"
        "  attr1, attr2,\n"
        "  wf_cum: Array.from(wf.oosCum),\n"
        "  ew_cum: Array.from(wf.ewOosCum),\n"
        "}));\n"
    )
    stdin_payload = json.dumps(
        {
            "y_tsmom": y_tsmom,
            "y_ls": y_ls,
            "factors": [list(col) for col in factor_set.factor_excess_returns],
            "factor_names": list(factor_set.factor_names),
            "factor_labels": list(factor_set.factor_labels),
            "wf_folds": ledgers["runs"]["sharpe_rolling"]["folds"],
            "oos_start": ledgers["oos_start"],
            "ew_day0_factor": ledgers["ew_day0_factor"],
            "synth_ids": synth_ids,
            "synth_traces": {
                sid: list(res.cumulative_net_returns) for sid, res in synth_results.items()
            },
        }
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=True,
    )
    js_out = json.loads(proc.stdout)

    # 1. Verify < 1e-10 cross-language parity on OLS + Symmetrized Newey-West HAC.
    for py_attr, js_attr in zip(attrs, (js_out["attr1"], js_out["attr2"]), strict=True):
        assert js_attr["valid"] is True
        assert js_attr["nObs"] == py_attr.n_obs
        assert js_attr["nwLag"] == py_attr.nw_lag
        assert js_attr["annualizedAlpha"] == pytest.approx(py_attr.annualized_alpha, abs=1e-10)
        assert js_attr["annualizedAlphaSeHac"] == pytest.approx(
            py_attr.annualized_alpha_se_hac, abs=1e-10
        )
        assert js_attr["alphaTStat"] == pytest.approx(py_attr.alpha_t_stat, abs=1e-10)
        assert js_attr["alphaPValue"] == pytest.approx(py_attr.alpha_p_value, abs=1e-10)
        assert js_attr["rSquared"] == pytest.approx(py_attr.r_squared, abs=1e-10)
        assert js_attr["adjRSquared"] == pytest.approx(py_attr.adj_r_squared, abs=1e-10)
        assert js_attr["idiosyncraticVol"] == pytest.approx(py_attr.idiosyncratic_vol, abs=1e-10)
        assert js_attr["informationRatio"] == pytest.approx(py_attr.information_ratio, abs=1e-10)
        for py_e, js_e in zip(py_attr.exposures, js_attr["exposures"], strict=True):
            assert js_e["beta"] == pytest.approx(py_e.beta, abs=1e-10)
            assert js_e["seHac"] == pytest.approx(py_e.se_hac, abs=1e-10)
            assert js_e["tStat"] == pytest.approx(py_e.t_stat, abs=1e-10)
            assert js_e["pValue"] == pytest.approx(py_e.p_value, abs=1e-10)
            assert js_e["annualizedReturnContrib"] == pytest.approx(
                py_e.annualized_return_contrib, abs=1e-10
            )

    # 2. Verify < 1e-12 cross-language parity on Walk-Forward stitched OOS curve.
    py_wf_cum = list(wf_direct.stitched_result.cumulative_net_returns)
    js_wf_cum = js_out["wf_cum"]
    assert len(js_wf_cum) == len(py_wf_cum)
    max_wf_err = max(abs(a - b) for a, b in zip(js_wf_cum, py_wf_cum, strict=True))
    assert max_wf_err < 1e-12, f"JS vs Python WF splice error {max_wf_err:.3e}"
    assert js_out["ew_cum"][-1] == pytest.approx(
        wf_direct.ew_oos_metrics.cumulative_return, abs=1e-12
    )
