"""Tests for pure-stdlib web explorer JSON export (chunked v2 bundle and legacy v1 single-file)."""

from __future__ import annotations

import json
from pathlib import Path

from src.reporting.export_web_data import (
    BUNDLE_SCHEMA_VERSION,
    build_web_explorer_payload,
    decode_delta_bps,
    decode_rf_ann_bps_delta,
    encode_delta_bps,
    encode_rf_ann_bps_delta,
    export_web_data,
    export_web_data_bundle,
    verify_bundle_budgets,
)
from src.reporting.export_web_data import (
    main as export_main,
)


def test_delta_bps_and_rf_encoding_round_trip_and_budget_guard(tmp_path: Path) -> None:
    import pytest

    cum = [0.0, 0.01234, -0.05678, 1.45678, 1.45682, -0.23451]
    deltas = encode_delta_bps(cum)
    reconstructed = decode_delta_bps(deltas)
    expected_quantized = [round(v * 10_000.0) / 10_000.0 for v in cum]
    assert reconstructed == pytest.approx(expected_quantized, abs=1e-12)

    # Verify daily risk-free rate encoding accuracy (< 1e-7 daily return error)
    rf_daily = [0.0, 0.00019, 0.00019, 0.000205, 0.00015, 0.0]
    rf_deltas = encode_rf_ann_bps_delta(rf_daily)
    rf_decoded = decode_rf_ann_bps_delta(rf_deltas)
    assert rf_decoded == pytest.approx(rf_daily, abs=1e-6)

    # Verify budget verifier raises cleanly when a file exceeds its hard limit
    oversized = tmp_path / "manifest.json"
    oversized.write_bytes(b"x" * 35_000)
    with pytest.raises(ValueError, match="payload budget exceeded"):
        verify_bundle_budgets({"manifest.json": oversized})


def test_build_legacy_web_explorer_payload_structure() -> None:
    payload = build_web_explorer_payload()
    assert payload["schema_version"] == 1
    assert payload["repo_url"] == "https://github.com/jsontm/ml_portfolio_risk_manager"
    assert payload["dataset_order"] == ["increasing", "mixed", "big"]

    for ds_key in ("increasing", "mixed", "big"):
        ds = payload["datasets"][ds_key]
        assert len(ds["dates"]) == ds["n_periods"]
        assert len(ds["strategies"]) >= 13
        assert len(ds["epsilon_sweep"]) == 5
        for strat in ds["strategies"]:
            trace = ds["traces"][strat["id"]]
            assert len(trace) == ds["n_periods"]


def test_export_legacy_single_file_and_cli(tmp_path: Path) -> None:
    out_file = tmp_path / "explorer.json"
    written = export_web_data(output_path=out_file)
    assert written == out_file
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert "big" in parsed["datasets"]
    assert list(tmp_path.glob("*.tmp")) == []

    cli_out = tmp_path / "cli_explorer.json"
    exit_code = export_main(["--output", str(cli_out)])
    assert exit_code == 0
    assert cli_out.is_file()


def test_export_chunked_v3_bundle_payload_budgets_and_invariants(tmp_path: Path) -> None:
    written = export_web_data_bundle(
        output_dir=tmp_path,
        dataset_names=("increasing", "mixed", "big"),
        bps_presets=(0.0, 10.0, 25.0, 50.0),
        mc_trials=30,
        seed=42,
    )
    assert "manifest.json" in written
    assert "ds_big.json" in written
    assert "ds_increasing.json" in written
    assert "ds_mixed.json" in written
    assert "weights_big.json" in written

    # Hard payload budgets enforced via verify_bundle_budgets (all <= 600 KiB for legacy datasets).
    sizes = verify_bundle_budgets(written)
    assert sizes["manifest.json"] < 30_000
    assert sizes["ds_big.json"] <= 614_400
    assert sizes["ds_increasing.json"] <= 614_400
    assert sizes["ds_mixed.json"] <= 614_400
    assert sizes["weights_big.json"] < 350_000

    manifest = json.loads(written["manifest.json"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["bps_presets"] == ["0", "10", "25", "50"]
    assert manifest["default_bps"] == "10"
    assert len(manifest["strategies"]) == 28
    assert "online_schur" in manifest["presets"]["risk"]
    assert len(manifest["presets"]["featured"]) == 8

    ds_big = json.loads(written["ds_big.json"].read_text(encoding="utf-8"))
    assert ds_big["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert ds_big["trace_encoding"] == "delta_bps"
    assert "rf_ann_bps_delta" not in ds_big
    assert set(ds_big["by_bps"].keys()) == {"0", "10", "25", "50"}

    # Verify cost-aware strategies and MC medians reflect real bps impact.
    mc_0 = ds_big["by_bps"]["0"]["mc_median_return"]
    mc_50 = ds_big["by_bps"]["50"]["mc_median_return"]
    assert mc_50 < mc_0

    for bps_key in ("0", "10", "25", "50"):
        snap = ds_big["by_bps"][bps_key]
        assert len(snap["strategies"]) == 28
        assert "traces_delta_bps" in snap
        assert "traces_bps" not in snap
        for strat in snap["strategies"]:
            delta_trace = snap["traces_delta_bps"][strat["id"]]
            assert len(delta_trace) == ds_big["n_periods"]
            decoded = decode_delta_bps(delta_trace, scale=float(ds_big["trace_scale"]))
            assert abs(decoded[-1] - strat["cumulative_return"]) <= 0.00015
            assert strat["deflated_sharpe_ratio"] is not None

    # Verify quantized weekly weights and signed causal Euler risk budgets sum to exact 1000.
    weights_big = json.loads(written["weights_big.json"].read_text(encoding="utf-8"))
    assert weights_big["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert weights_big["unit"] == "permille"
    assert len(weights_big["tickers"]) == 15
    n_weeks = len(weights_big["dates"])
    assert 150 <= n_weeks <= 210
    for strat_id, w_obj in weights_big["strategies"].items():
        labels = w_obj["labels"]
        series = w_obj["series"]
        assert len(labels) == len(series)
        assert labels[-1] == "Cash"
        assert len(labels) <= 8  # Top-6 + Other + Cash
        for t in range(n_weeks):
            col_sum = sum(band[t] for band in series)
            assert col_sum == 1000, f"{strat_id} weights summed to {col_sum} != 1000 at t={t}"
        rb_full = w_obj["risk_budget"]["full"]
        assert len(rb_full["w"]) == 15
        assert len(rb_full["rc"]) == 15
        assert sum(rb_full["w"]) == 1000
        assert sum(rb_full["rc"]) == 1000
        assert rb_full["dr"] >= 1.0
        assert 0.0 < rb_full["act"] <= 100.0

    # Online ERC should keep Euler risk contributions tightly clustered near 1000/15 (~67).
    erc_rc = weights_big["strategies"]["online_erc"]["risk_budget"]["full"]["rc"]
    assert max(erc_rc) - min(erc_rc) < 25


def test_reprice_backtest_result_exact_parity() -> None:
    import pytest

    from src.data.synthetic import generate_regime_stress_dataset
    from src.model.portfolio_oco import ExponentiatedGradientPortfolio
    from src.reporting.export_web_data import _reprice_backtest_result
    from src.reporting.metrics import run_portfolio_backtest

    ds = generate_regime_stress_dataset(seed=7, n_assets=5)
    base = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds, cost_bps=0.0)
    direct = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds, cost_bps=50.0)
    repriced = _reprice_backtest_result(base, 50.0)
    assert repriced.net_returns == pytest.approx(direct.net_returns, abs=1e-14)
    assert repriced.cumulative_net_returns == pytest.approx(
        direct.cumulative_net_returns, abs=1e-14
    )


def test_modern_regimes_csv_end_to_end_cli_and_web_bundle(tmp_path: Path) -> None:
    import csv

    import pytest

    from src.cli import main as cli_main
    from src.data.synthetic import generate_regime_stress_dataset
    from src.reporting.main_report import available_datasets, load_named_dataset

    missing_csv = tmp_path / "does_not_exist.csv"
    assert available_datasets(modern_etfs_csv=missing_csv) == ["increasing", "mixed", "big"]
    with pytest.raises(FileNotFoundError, match=r"fetch_modern_etfs\.py"):
        load_named_dataset("modern_regimes", modern_etfs_csv=missing_csv)

    # Materialize a realistic synthetic modern ETF CSV with RF_PCT_ANN spanning 2020-2023.
    synth = generate_regime_stress_dataset(seed=11, n_assets=7)
    csv_path = tmp_path / "modern_regimes_etfs.csv"
    etf_names = ("SPY", "QQQ", "IWM", "TLT", "IEF", "GLD", "VNQ")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["date", *etf_names, "RF_PCT_ANN"])
        for i, dt in enumerate(synth.price_dates):
            prices = [f"{synth.prices[t][i]:.6f}" for t in synth.tickers]
            rf_daily = (
                0.0
                if i == 0 or synth.risk_free_returns is None
                else synth.risk_free_returns[i - 1]
            )
            rf_ann_pct = ((1.0 + rf_daily) ** 252.0 - 1.0) * 100.0
            writer.writerow([dt, *prices, f"{rf_ann_pct:.4f}"])

    assert available_datasets(modern_etfs_csv=csv_path) == [
        "increasing",
        "mixed",
        "big",
        "modern_regimes",
    ]

    # Verify CLI --dataset modern_regimes runs cleanly with RF_PCT_ANN.
    cli_out = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--dataset",
            "modern_regimes",
            "--modern-etfs-csv",
            str(csv_path),
            "--cost-bps",
            "10",
            "--mc-trials",
            "10",
            "--output-dir",
            str(cli_out),
            "--no-write",
        ]
    )
    assert rc == 0

    # Verify chunked v2 web export auto-detects modern_regimes and emits has_risk_free=True.
    web_dir = tmp_path / "web_out"
    written = export_web_data_bundle(
        output_dir=web_dir,
        dataset_names=("modern_regimes",),
        bps_presets=(0.0, 10.0),
        mc_trials=15,
        seed=42,
        modern_etfs_csv=csv_path,
    )
    assert "manifest.json" in written
    assert "ds_modern_regimes.json" in written
    assert "weights_modern_regimes.json" in written

    manifest = json.loads(written["manifest.json"].read_text(encoding="utf-8"))
    assert manifest["dataset_order"] == ["modern_regimes"]
    assert manifest["datasets"]["modern_regimes"]["has_risk_free"] is True
    assert manifest["datasets"]["modern_regimes"]["short_label"] == "Modern ETFs (9)"

    ds_modern = json.loads(written["ds_modern_regimes.json"].read_text(encoding="utf-8"))
    assert ds_modern["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert ds_modern["has_risk_free"] is True
    assert ds_modern["n_periods"] == synth.n_periods
    assert "rf_ann_bps_delta" in ds_modern
    assert len(ds_modern["rf_ann_bps_delta"]) == synth.n_periods
    decoded_rf = decode_rf_ann_bps_delta(ds_modern["rf_ann_bps_delta"])
    assert synth.risk_free_returns is not None
    assert decoded_rf == pytest.approx(list(synth.risk_free_returns), abs=2e-6)
    assert set(ds_modern["by_bps"].keys()) == {"0", "10"}
    assert len(ds_modern["by_bps"]["10"]["strategies"]) == 28


def test_euler_risk_budget_preserves_negative_hedges_causality_and_cash_guard() -> None:
    """Euler risk budget preserves negative hedging RC, has zero lookahead, and guards 100% cash."""
    import random

    from src.data.json_functions import AlignedStockDataset
    from src.model.portfolio_oco import EqualWeightPortfolio
    from src.reporting.export_web_data import (
        compute_euler_risk_budget,
        precompute_causal_ewma_covariances,
    )
    from src.reporting.metrics import BacktestResult, run_portfolio_backtest

    rng = random.Random(123)
    n_periods = 140
    rows: list[tuple[float, float, float]] = []
    for _ in range(n_periods):
        mkt = rng.gauss(0.0, 0.015)
        eq1 = mkt + rng.gauss(0.0, 0.005)
        eq2 = mkt + rng.gauss(0.0, 0.005)
        # Strong negative-beta Treasury hedge (rho ~ -0.75 vs equities).
        hedge = -0.60 * mkt + rng.gauss(0.0, 0.004)
        rows.append((eq1, eq2, hedge))

    def _build_ds(ret_rows: list[tuple[float, float, float]]) -> AlignedStockDataset:
        tickers = ("EQ1", "EQ2", "HEDGE")
        prices: dict[str, list[float]] = {t: [100.0] for t in tickers}
        for r in ret_rows:
            for j, t in enumerate(tickers):
                prices[t].append(prices[t][-1] * (1.0 + r[j]))
        price_dates = tuple(
            f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(len(ret_rows) + 1)
        )
        return AlignedStockDataset(
            tickers=tickers,
            price_dates=price_dates,
            dates=price_dates[1:],
            prices={t: tuple(v) for t, v in prices.items()},
            returns={
                t: tuple(ret_rows[i][j] for i in range(len(ret_rows)))
                for j, t in enumerate(tickers)
            },
            return_matrix=tuple(ret_rows),
            uses_adjusted_close={t: False for t in tickers},
            anomalies=(),
        )

    ds_base = _build_ds(rows)
    split = 70
    rows_pert = list(rows)
    for t in range(split, n_periods):
        rows_pert[t] = (-0.20, 0.25, 0.15)
    ds_pert = _build_ds(rows_pert)

    covs_base = precompute_causal_ewma_covariances(ds_base)
    covs_pert = precompute_causal_ewma_covariances(ds_pert)

    # Strict causality: day-split return perturbation must not alter Sigma_t for t <= split.
    assert covs_base[: split + 1] == covs_pert[: split + 1]

    res_ew = run_portfolio_backtest(EqualWeightPortfolio(), ds_base, cost_bps=0.0)
    rb_ew = compute_euler_risk_budget(
        res_ew,
        covs_base,
        [{"id": "full", "start": None, "end": None}],
    )["full"]
    assert sum(rb_ew["w"]) == 1000
    assert sum(rb_ew["rc"]) == 1000
    # Negative-beta hedge must exhibit strictly negative signed Euler Risk Contribution!
    assert rb_ew["rc"][2] < -20
    assert rb_ew["dr"] > 1.2

    # 100% Cash zero-variance guard must never divide by zero or produce NaN.
    cash_only = BacktestResult(
        strategy_name="cash_only",
        dates=ds_base.dates,
        tickers=ds_base.tickers,
        weights_history=tuple((0.0, 0.0, 0.0) for _ in range(n_periods)),
        cash_weights=tuple(1.0 for _ in range(n_periods)),
        gross_returns=tuple(0.0 for _ in range(n_periods)),
        net_returns=tuple(0.0 for _ in range(n_periods)),
        turnovers=tuple(0.0 for _ in range(n_periods)),
        transaction_costs=tuple(0.0 for _ in range(n_periods)),
        cumulative_gross_returns=tuple(0.0 for _ in range(n_periods)),
        cumulative_net_returns=tuple(0.0 for _ in range(n_periods)),
        chosen_assets=tuple(0 for _ in range(n_periods)),
    )
    rb_cash = compute_euler_risk_budget(
        cash_only,
        covs_base,
        [{"id": "full", "start": None, "end": None}],
    )["full"]
    assert rb_cash["act"] == 0.0
    assert rb_cash["cash"] == 100.0
    assert rb_cash["rc"] == [0, 0, 0]
    assert rb_cash["w"] == [0, 0, 0]
    assert rb_cash["dr"] == 1.0


