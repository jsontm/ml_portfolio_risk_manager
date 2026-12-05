"""Tests for v5 PR 3: CSCV PBO, guarded MinBTL, microstructure capacity curves & ETF universes."""

from __future__ import annotations

import itertools
import json
import math
import random
from pathlib import Path

import pytest

from scripts import fetch_modern_etfs
from src.cli import main as cli_main
from src.data.synthetic import generate_regime_stress_dataset
from src.model.hierarchical import OnlineSchurPortfolio
from src.model.portfolio_oco import (
    EpsilonGreedyPortfolio,
    EqualWeightPortfolio,
    PortfolioStrategy,
)
from src.reporting.capacity import format_capacity_report, run_capacity_sweep
from src.reporting.overfitting import (
    STATEFUL_CSCV_CAVEAT,
    compute_cscv_pbo,
    compute_min_btl,
    compute_return_moments,
)


def _naive_sharpe(excess: list[float], trading_days: int = 252) -> float:
    n = len(excess)
    mean = sum(excess) / float(n)
    var = sum((x - mean) ** 2 for x in excess) / float(n - 1)
    std = math.sqrt(max(0.0, var))
    return (mean / std) * math.sqrt(float(trading_days)) if std > 1e-12 else 0.0


def test_cscv_pbo_exact_concatenated_sharpe_matches_naive_brute_force() -> None:
    """O(S) mean-shifted sufficient stats match direct concatenated excess-Sharpe splits."""
    rng = random.Random(2026)
    n_obs = 247  # Non-multiple of S=8 to verify trailing-window alignment.
    n_blocks = 8
    rf = [0.0001 + 0.00015 * (t / float(n_obs)) for t in range(n_obs)]
    strat_rets = {
        f"s{k}": [rng.gauss(0.0002 * (k - 2), 0.01 + 0.002 * k) for _ in range(n_obs)]
        for k in range(5)
    }

    res = compute_cscv_pbo(
        strat_rets,
        risk_free_returns=rf,
        n_blocks=n_blocks,
        min_obs=200,
    )

    # Direct brute-force recomputation on the exact same aligned blocks.
    block_len = n_obs // n_blocks
    used = block_len * n_blocks
    offset = n_obs - used
    names = list(strat_rets.keys())
    k_strats = len(names)
    blocks_by_strat: dict[str, list[list[float]]] = {}
    for name in names:
        ex = [strat_rets[name][t] - rf[t] for t in range(offset, n_obs)]
        blocks_by_strat[name] = [
            ex[s * block_len : (s + 1) * block_len] for s in range(n_blocks)
        ]

    expected_logits: list[float] = []
    for is_combo in itertools.combinations(range(n_blocks), n_blocks // 2):
        oos_combo = [s for s in range(n_blocks) if s not in is_combo]
        is_sr = [
            _naive_sharpe([x for s in is_combo for x in blocks_by_strat[name][s]])
            for name in names
        ]
        oos_sr = [
            _naive_sharpe([x for s in oos_combo for x in blocks_by_strat[name][s]])
            for name in names
        ]
        best_is = max(range(k_strats), key=is_sr.__getitem__)
        # Distinct continuous floats -> simple 1-indexed ascending rank.
        oos_rank = 1 + sum(1 for val in oos_sr if val < oos_sr[best_is])
        omega = float(oos_rank) / float(k_strats + 1)
        expected_logits.append(math.log(omega / (1.0 - omega)))

    assert res.n_splits == math.comb(n_blocks, n_blocks // 2)
    assert res.n_obs == used
    assert list(res.logits) == pytest.approx(expected_logits, abs=1e-12)
    assert sum(count for _, _, count in res.logit_bins) == res.n_splits
    # Midpoint bin boundary must sit at exact 0.0.
    mid = len(res.logit_bins) // 2
    assert res.logit_bins[mid - 1][1] == 0.0
    assert res.logit_bins[mid][0] == 0.0
    assert res.caveat == STATEFUL_CSCV_CAVEAT


def test_cscv_pbo_iid_gaussian_null_unbiased_for_odd_and_even_k_and_planted_signal() -> None:
    """Under IID zero-mean noise, empirical mean PBO centers at 0.50 for odd and even K."""
    for k_strats in (7, 8):
        pbos: list[float] = []
        for seed in range(120):
            rng = random.Random(1000 + 37 * seed + k_strats)
            rets = {
                f"noise_{k}": [rng.gauss(0.0, 0.01) for _ in range(216)]
                for k in range(k_strats)
            }
            pbos.append(compute_cscv_pbo(rets, n_blocks=6, min_obs=200).pbo)
        mean_pbo = sum(pbos) / float(len(pbos))
        assert 0.45 <= mean_pbo <= 0.55

    # Planted clear alpha winner must yield PBO == 0.0 and strong positive mean logit.
    rng = random.Random(99)
    planted = {
        "winner": [rng.gauss(0.005, 0.008) for _ in range(250)],
        "flat_1": [rng.gauss(0.0, 0.01) for _ in range(250)],
        "flat_2": [rng.gauss(0.0, 0.01) for _ in range(250)],
        "loser": [rng.gauss(-0.002, 0.01) for _ in range(250)],
    }
    res_planted = compute_cscv_pbo(planted, n_blocks=10, min_obs=200)
    assert res_planted.pbo == 0.0
    assert res_planted.mean_logit > 0.5
    assert res_planted.top_is_winners[0][0] == "winner"


def test_cscv_pbo_exact_tie_handling_and_min_obs_guard() -> None:
    """Exact IS/OOS ties (e.g. 0 bps identical strategies) are order-invariant and tie-split."""
    rng = random.Random(55)
    top_series = [rng.gauss(0.003, 0.008) for _ in range(220)]
    other_1 = [rng.gauss(-0.001, 0.01) for _ in range(220)]
    other_2 = [rng.gauss(-0.002, 0.01) for _ in range(220)]

    res_ab = compute_cscv_pbo(
        {"a": top_series, "b": list(top_series), "c": other_1, "d": other_2},
        n_blocks=8,
        min_obs=200,
    )
    res_ba = compute_cscv_pbo(
        {"b": list(top_series), "a": top_series, "d": other_2, "c": other_1},
        n_blocks=8,
        min_obs=200,
    )
    assert res_ab.pbo == pytest.approx(res_ba.pbo, abs=1e-12)
    assert res_ab.mean_logit == pytest.approx(res_ba.mean_logit, abs=1e-12)
    winner_map = dict(res_ab.top_is_winners)
    assert winner_map["a"] == pytest.approx(0.5, abs=1e-12)
    assert winner_map["b"] == pytest.approx(0.5, abs=1e-12)

    # Guard: fewer than min_obs=200 observations must raise ValueError.
    with pytest.raises(ValueError, match="min_obs=200"):
        compute_cscv_pbo({"a": top_series[:199], "b": other_1[:199]}, n_blocks=10, min_obs=200)


def test_compute_min_btl_guards_and_non_normal_ar1_scaling() -> None:
    """MinBTL guards SR <= 0 and N_eff < 2 while scaling with skew/kurtosis/AR(1)."""
    # Non-positive Sharpe -> infinite / None MinBTL.
    res_neg = compute_min_btl(-0.15, n_trials=28, effective_trials=5.0, observed_years=4.0)
    assert res_neg.min_btl_years_raw_k is None
    assert res_neg.min_btl_years_neff is None
    assert res_neg.sufficient_raw_k is False

    # Highly correlated suite with N_eff < 2 -> min_btl_years_neff guarded to None, raw K valid.
    res_corr = compute_min_btl(1.0, n_trials=28, effective_trials=1.29, observed_years=3.77)
    assert res_corr.min_btl_years_neff is None
    assert res_corr.min_btl_years_raw_k is not None
    assert 3.8 <= res_corr.min_btl_years_raw_k <= 4.5
    assert res_corr.sufficient_raw_k is False

    # Valid N_eff >= 2 -> MinBTL(N_eff) strictly smaller than conservative MinBTL(K).
    res_neff = compute_min_btl(1.0, n_trials=28, effective_trials=10.0, observed_years=4.0)
    assert res_neff.min_btl_years_raw_k is not None
    assert res_neff.min_btl_years_neff is not None
    assert 0.0 < res_neff.min_btl_years_neff < res_neff.min_btl_years_raw_k

    # Negative skew + fat tails + positive AR(1) strictly inflate MinBTL.
    res_stressed = compute_min_btl(
        1.0,
        n_trials=28,
        effective_trials=10.0,
        skewness=-1.2,
        excess_kurtosis=6.0,
        ac1=0.20,
    )
    assert res_stressed.variance_inflation > res_neff.variance_inflation
    assert res_stressed.min_btl_years_raw_k is not None
    assert res_stressed.min_btl_years_raw_k > res_neff.min_btl_years_raw_k

    # Verify compute_return_moments runs cleanly on synthetic series.
    rng = random.Random(7)
    series = [rng.gauss(0.0005, 0.01) for _ in range(300)]
    skew, ex_kurt, ac1 = compute_return_moments(series)
    assert all(math.isfinite(x) for x in (skew, ex_kurt, ac1))


def test_capacity_sweep_monotonicity_liquidity_warning_and_formatting() -> None:
    """Capacity sweep degrades returns monotonically with AUM/ADV and flags >10% ADV."""
    ds = generate_regime_stress_dataset(seed=21, n_assets=5)

    def _mk_ew() -> PortfolioStrategy:
        return EqualWeightPortfolio(name="equal_weight")

    def _mk_schur() -> PortfolioStrategy:
        return OnlineSchurPortfolio(rebalance_every=21, name="online_schur")

    def _mk_bandit() -> PortfolioStrategy:
        return EpsilonGreedyPortfolio(epsilon=0.25, seed=42, name="epsilon_greedy_0.25")

    report = run_capacity_sweep(
        ds,
        [
            ("equal_weight", _mk_ew),
            ("online_schur", _mk_schur),
            ("epsilon_greedy_0.25", _mk_bandit),
        ],
        dataset_name="synthetic_stress",
        base_cost_bps=5.0,
        spread_vol_mult=0.25,
        impact_vol_mult=0.5,
        aum_to_adv_grid=(0.001, 0.02, 0.25),
        execution_lags=(0, 1),
        participation_limit=0.10,
    )

    by_name = {c.strategy_name: c for c in report.strategies}
    bandit_lag0 = [p for p in by_name["epsilon_greedy_0.25"].points if p.execution_lag == 0]
    ew_lag0 = [p for p in by_name["equal_weight"].points if p.execution_lag == 0]

    # Cost drag strictly increases and net return decreases as AUM/ADV scales up.
    assert bandit_lag0[0].total_cost_drag < bandit_lag0[1].total_cost_drag
    assert bandit_lag0[1].total_cost_drag < bandit_lag0[2].total_cost_drag
    assert bandit_lag0[0].cumulative_return > bandit_lag0[2].cumulative_return
    assert ew_lag0[0].total_cost_drag <= ew_lag0[2].total_cost_drag

    # High-turnover single-asset switching at 25% AUM/ADV triggers >10% ADV liquidity warning.
    assert bandit_lag0[0].liquidity_warning is False
    assert bandit_lag0[2].max_asset_participation > 0.10
    assert bandit_lag0[2].liquidity_warning is True
    assert by_name["epsilon_greedy_0.25"].any_liquidity_warning is True

    # Low-turnover monthly OnlineSchur stays well below 10% ADV at 0.1% AUM/ADV.
    schur_lag0 = [p for p in by_name["online_schur"].points if p.execution_lag == 0]
    assert schur_lag0[0].liquidity_warning is False

    # Formatting and JSON serialization succeed cleanly.
    table_text = format_capacity_report(report)
    assert "Capacity Curve: synthetic_stress" in table_text
    assert "online_schur" in table_text
    serialized = json.dumps(report.to_dict())
    assert "synthetic_stress" in serialized


def test_cli_pbo_and_capacity_flags_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --pbo-report and --capacity-report emit structured JSON without double-running."""
    rc = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--mc-trials",
            "10",
            "--pbo-report",
            "--capacity-report",
            "--capacity-strategies",
            "equal_weight,exponentiated_gradient",
            "--no-write",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    ds_payload = payload["datasets"]["increasing"]
    assert "pbo_report" in ds_payload
    assert 0.0 <= ds_payload["pbo_report"]["cscv"]["pbo"] <= 1.0
    assert ds_payload["pbo_report"]["min_btl"]["min_btl_years_raw_k"] is not None
    assert "capacity_reports" in payload
    cap_inc = payload["capacity_reports"]["increasing"]
    assert [s["strategy_name"] for s in cap_inc["strategies"]] == [
        "equal_weight",
        "exponentiated_gradient",
    ]


def test_fetch_modern_etfs_universe_paths_and_date_clipping_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-core ETF universes never clobber modern_regimes_etfs.csv, and >14d clipping warns."""
    assert fetch_modern_etfs.resolve_universe_output_path("core_9") == (
        fetch_modern_etfs.DEFAULT_OUTPUT_CSV
    )
    sector_path = fetch_modern_etfs.resolve_universe_output_path("sector_11")
    macro_path = fetch_modern_etfs.resolve_universe_output_path("global_macro_15")
    assert sector_path.name == "research_sector_11_etfs.csv"
    assert macro_path.name == "research_global_macro_15_etfs.csv"
    assert sector_path != fetch_modern_etfs.DEFAULT_OUTPUT_CSV
    assert macro_path != fetch_modern_etfs.DEFAULT_OUTPUT_CSV

    custom_path = tmp_path / "custom.csv"
    assert fetch_modern_etfs.resolve_universe_output_path("sector_11", custom_path) == custom_path
    with pytest.raises(ValueError, match="Unknown universe"):
        fetch_modern_etfs.resolve_universe_output_path("unknown_preset")

    # Mock Yahoo fetch with one late-starting bottleneck ticker (45 days after start_date).
    full_dates = [f"2019-01-{d:02d}" for d in range(2, 25)] + [
        f"2019-02-{d:02d}" for d in range(15, 25)
    ]
    late_dates = [f"2019-02-{d:02d}" for d in range(15, 25)]

    def _fake_yahoo(
        ticker: str,
        *,
        start_date: str,
        end_date: str | None = None,
    ) -> dict[str, float]:
        del start_date, end_date
        dates = late_dates if ticker == "XLC" else full_dates
        return {dt: 100.0 + float(idx) * 0.5 for idx, dt in enumerate(dates)}

    monkeypatch.setattr(fetch_modern_etfs, "_fetch_yahoo_series", _fake_yahoo)

    out_csv = tmp_path / "research_sector_test.csv"
    with pytest.warns(UserWarning, match=r"clipped start date.*XLC"):
        fetch_modern_etfs.fetch_and_write_modern_etfs(
            tickers=("XLK", "XLC"),
            start_date="2019-01-01",
            output_path=out_csv,
            include_fred_rf=False,
            source="yahoo",
            request_delay=0.0,
        )
    assert out_csv.is_file()
