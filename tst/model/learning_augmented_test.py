"""Tests for learning-augmented BlockRAMPortfolio (Zhang, Zhao & Zomaya, NeurIPS 2025)."""

from __future__ import annotations

import math
import random
import time

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.learning_augmented import BlockRAMPortfolio
from src.reporting.export_web_data import _reprice_backtest_result
from src.reporting.main_report import load_named_dataset
from src.reporting.metrics import run_portfolio_backtest


def _make_dataset(
    return_rows: list[tuple[float, ...]],
    tickers: tuple[str, ...] | None = None,
    rf_returns: tuple[float, ...] | None = None,
) -> AlignedStockDataset:
    n_periods = len(return_rows)
    n_assets = len(return_rows[0])
    names = tickers or tuple(f"A{i}" for i in range(n_assets))
    prices: dict[str, list[float]] = {t: [100.0] for t in names}
    for row in return_rows:
        for j, t in enumerate(names):
            prices[t].append(prices[t][-1] * max(1e-6, 1.0 + row[j]))
    price_dates = tuple(
        f"{2020 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    return AlignedStockDataset(
        tickers=names,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={t: tuple(v) for t, v in prices.items()},
        returns={names[j]: tuple(row[j] for row in return_rows) for j in range(n_assets)},
        return_matrix=tuple(return_rows),
        anomalies=(),
        uses_adjusted_close={t: True for t in names},
        risk_free_returns=rf_returns,
    )


def _geometric_mean_asset_wealth(dataset: AlignedStockDataset) -> float:
    d = dataset.n_assets
    log_sum = 0.0
    for j in range(d):
        asset_log_w = sum(math.log(max(1e-12, 1.0 + row[j])) for row in dataset.return_matrix)
        log_sum += asset_log_w / float(d)
    return math.exp(log_sum)


def test_block_ram_theorem_2_1_exact_am_gm_adversarial_floor() -> None:
    """Gross wealth must strictly satisfy S_T >= robustness_floor * S_T^GM on adversarial paths."""
    rng = random.Random(2025)
    # Construct adversarial rotating boom-bust returns designed to punish momentum chasing:
    # every 10 days the previous winner crashes -4%/d for 5 days while laggards rally +2%/d.
    d = 5
    rows: list[tuple[float, ...]] = []
    for t in range(300):
        phase = (t // 10) % d
        prev_phase = (phase - 1) % d
        day: list[float] = []
        for j in range(d):
            noise = rng.gauss(0.0, 0.005)
            if j == phase:
                day.append(0.015 + noise)
            elif j == prev_phase and (t % 10) < 5:
                day.append(-0.035 + noise)
            else:
                day.append(0.001 + noise)
        rows.append(tuple(day))
    ds = _make_dataset(rows)
    gm_wealth = _geometric_mean_asset_wealth(ds)

    for rho, gamma, cap in [
        (1.0, 0.0, 1.0),
        (1.0, 0.05, 0.35),
        (0.90, 0.0, 0.35),
        (0.85, 0.02, 0.30),
    ]:
        strat = BlockRAMPortfolio(
            block_days=10,
            hysteresis_z=0.15,
            robustness_floor=rho,
            max_bucket_share=cap,
            contraction_gamma=gamma,
        )
        res = run_portfolio_backtest(strat, ds, cost_bps=0.0)
        gross_wealth = 1.0 + res.cumulative_gross_returns[-1]
        assert gross_wealth >= strat.initial_floor_factor * gm_wealth - 1e-10
        assert strat.last_am_gm_floor_ratio >= strat.initial_floor_factor - 1e-10


def test_block_ram_zero_intra_block_turnover_and_simplex_invariants() -> None:
    """Intra-block holding days must exhibit exact zero drifted turnover (<= 1e-14)."""
    rng = random.Random(7)
    rows = [tuple(rng.gauss(0.0005, 0.015) for _ in range(6)) for _ in range(180)]
    ds = _make_dataset(rows)
    block_days = 10
    strat = BlockRAMPortfolio(block_days=block_days, hysteresis_z=0.20, robustness_floor=0.90)
    res = run_portfolio_backtest(strat, ds, cost_bps=10.0)

    for t, w in enumerate(res.weights_history):
        assert sum(w) == pytest.approx(1.0, abs=1e-12)
        assert all(wi >= 0.0 for wi in w)
        if t > 0 and t % block_days != 0:
            assert res.turnovers[t] <= 1e-14

    # Boundary weights right after capped-simplex Schur contraction obey max_bucket_share.
    for t in range(block_days, ds.n_periods, block_days):
        assert max(res.weights_history[t]) <= strat.max_bucket_share + 1e-12


def test_block_ram_strict_zero_lookahead_and_permutation_invariance() -> None:
    """BlockRAM must be strictly causal and 100% invariant to asset column ordering."""
    rng = random.Random(101)
    rows = [tuple(rng.gauss(0.0003 * (j + 1), 0.012) for j in range(5)) for _ in range(120)]
    ds_base = _make_dataset(rows)

    # 1. Zero-lookahead future perturbation test at t_cut = 60.
    t_cut = 60
    rows_pert = list(rows)
    for t in range(t_cut, len(rows_pert)):
        rows_pert[t] = tuple(r + (0.25 if j % 2 == 0 else -0.20) for j, r in enumerate(rows[t]))
    ds_pert = _make_dataset(rows_pert)

    res_base = run_portfolio_backtest(BlockRAMPortfolio(), ds_base, cost_bps=10.0)
    res_pert = run_portfolio_backtest(BlockRAMPortfolio(), ds_pert, cost_bps=10.0)
    for t in range(t_cut + 1):
        assert res_base.weights_history[t] == pytest.approx(res_pert.weights_history[t], abs=1e-15)

    # 2. Exact column-permutation invariance (no alphabetical ticker bias during warmup or active).
    perm = (3, 0, 4, 1, 2)
    rows_perm = [tuple(row[j] for j in perm) for row in rows]
    ds_perm = _make_dataset(rows_perm, tickers=tuple(f"P{k}" for k in range(5)))
    res_perm = run_portfolio_backtest(BlockRAMPortfolio(), ds_perm, cost_bps=10.0)

    assert res_base.net_returns == pytest.approx(res_perm.net_returns, abs=1e-12)
    for w_base, w_perm in zip(res_base.weights_history, res_perm.weights_history, strict=True):
        expected_perm_w = tuple(w_base[j] for j in perm)
        assert w_perm == pytest.approx(expected_perm_w, abs=1e-12)


def test_block_ram_hysteresis_reduces_turnover_and_cost_agnostic_repricing_parity() -> None:
    """Lazy-permutation hysteresis cuts turnover; repricing matches direct run bit-for-bit."""
    ds = load_named_dataset("big")
    res_no_h = run_portfolio_backtest(
        BlockRAMPortfolio(hysteresis_z=0.0, block_days=10), ds, cost_bps=10.0
    )
    res_h = run_portfolio_backtest(
        BlockRAMPortfolio(hysteresis_z=0.40, block_days=10), ds, cost_bps=10.0
    )
    assert sum(res_h.turnovers) < sum(res_no_h.turnovers)

    # Exact cost-agnostic repricing parity across 0 -> 50 bps.
    res_0 = run_portfolio_backtest(BlockRAMPortfolio(), ds, cost_bps=0.0)
    res_50_direct = run_portfolio_backtest(BlockRAMPortfolio(), ds, cost_bps=50.0)
    res_50_repriced = _reprice_backtest_result(res_0, 50.0)
    assert res_50_repriced.net_returns == pytest.approx(res_50_direct.net_returns, abs=1e-15)


def test_block_ram_real_20y_modern_regimes_floor_and_speed() -> None:
    """On 20-year modern_regimes (5,012d x 9), Theorem 2.1 floor holds and runtime stays < 1.0s."""
    ds = load_named_dataset("modern_regimes")
    gm_wealth = _geometric_mean_asset_wealth(ds)

    strat = BlockRAMPortfolio(
        block_days=10,
        hysteresis_z=0.20,
        robustness_floor=0.90,
        max_bucket_share=0.35,
    )
    t0 = time.perf_counter()
    res = run_portfolio_backtest(strat, ds, cost_bps=10.0)
    elapsed = time.perf_counter() - t0

    gross_wealth = 1.0 + res.cumulative_gross_returns[-1]
    assert gross_wealth >= strat.initial_floor_factor * gm_wealth - 1e-10
    assert strat.last_am_gm_floor_ratio >= 1.0
    assert elapsed < 1.0


def test_block_ram_validation_and_single_asset_edge_case() -> None:
    with pytest.raises(ValueError, match="block_days"):
        BlockRAMPortfolio(block_days=0)
    with pytest.raises(ValueError, match="hysteresis_z"):
        BlockRAMPortfolio(hysteresis_z=-0.1)
    with pytest.raises(ValueError, match="robustness_floor"):
        BlockRAMPortfolio(robustness_floor=1.5)
    with pytest.raises(ValueError, match="max_bucket_share"):
        BlockRAMPortfolio(max_bucket_share=0.0)
    with pytest.raises(ValueError, match="contraction_gamma"):
        BlockRAMPortfolio(contraction_gamma=1.0)

    # Single-asset edge case: weight stays [1.0] identically and floor ratio == 1.0.
    ds1 = _make_dataset([(0.01,), (-0.02,), (0.015,), (0.005,)] * 10)
    strat = BlockRAMPortfolio()
    res = run_portfolio_backtest(strat, ds1, cost_bps=0.0)
    assert all(w == (1.0,) for w in res.weights_history)
    assert strat.last_am_gm_floor_ratio == pytest.approx(1.0, abs=1e-12)
