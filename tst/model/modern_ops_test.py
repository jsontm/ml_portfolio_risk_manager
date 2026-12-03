"""Tests for post-2019 OPS, bandit, and scale-free meta-allocator portfolio strategies."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import pytest

from src.data.synthetic import generate_regime_stress_dataset
from src.model.modern_ops import (
    DampedOnlineNewtonPortfolio,
    LogBarrierFTRLPortfolio,
    SoftBayesPortfolio,
    TsallisINFPortfolio,
    _solve_log_barrier_simplex,
    _solve_tsallis_half_simplex,
)
from src.reporting.metrics import run_portfolio_backtest


def test_log_barrier_kkt_stationarity_and_exact_simplex_solution() -> None:
    cum_grad = [-12.5, -10.2, -14.1, -9.8]
    numerators = [0.25, 0.30, 0.20, 0.28]
    w = _solve_log_barrier_simplex(cum_grad, numerators)

    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi > 0.0 for wi in w)

    # KKT stationarity: c_i / w_i - L_i == lam (constant across all i).
    lambdas = [c_i / w_i - g_i for c_i, w_i, g_i in zip(numerators, w, cum_grad, strict=True)]
    for lam in lambdas[1:]:
        assert lam == pytest.approx(lambdas[0], abs=1e-10)


def test_log_barrier_ftrl_non_degenerate_modes_and_causality() -> None:
    ds = generate_regime_stress_dataset(seed=42, n_assets=8)
    for mode in ("multiplicative", "prev_grad", "none"):
        strat = LogBarrierFTRLPortfolio(eta=1.5, optimism=mode)
        res = run_portfolio_backtest(strat, ds, cost_bps=10.0)
        final_w = res.weights_history[-1]
        assert sum(final_w) == pytest.approx(1.0, abs=1e-12)
        assert all(wi > 0.0 for wi in final_w)
        # Must meaningfully deviate from uniform 1/8 (no Hessian-stiffness collapse to EW).
        assert max(abs(wi - 1.0 / 8.0) for wi in final_w) > 0.02

    # Strict causality check.
    strat_c = LogBarrierFTRLPortfolio(eta=1.5, optimism="multiplicative")
    res_a = run_portfolio_backtest(strat_c, ds, cost_bps=10.0)
    t0 = 120
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.20,) * ds.n_assets
    ds_pert = replace(ds, return_matrix=tuple(pert_rows))
    res_b = run_portfolio_backtest(strat_c, ds_pert, cost_bps=10.0)
    assert res_a.weights_history[: t0 + 1] == res_b.weights_history[: t0 + 1]


def test_soft_bayes_exact_buy_and_hold_at_eta_one_and_adaptive() -> None:
    # With fixed eta=1.0, Soft-Bayes equals exact buy-and-hold (zero rebalance turnover!).
    ds = generate_regime_stress_dataset(seed=7, n_assets=5)
    sb_bah = SoftBayesPortfolio(eta=1.0, adaptive_lr=False)
    res_bah = run_portfolio_backtest(sb_bah, ds, cost_bps=10.0)
    assert max(res_bah.turnovers) < 1e-12

    sb_adapt = SoftBayesPortfolio(eta=0.5, adaptive_lr=True)
    res_adapt = run_portfolio_backtest(sb_adapt, ds, cost_bps=10.0)
    assert all(abs(sum(w) - 1.0) < 1e-12 for w in res_adapt.weights_history)
    assert all(all(wi > 0.0 for wi in w) for w in res_adapt.weights_history)


def test_dons_sherman_morrison_inverse_parity_and_runtime_budget() -> None:
    ds = generate_regime_stress_dataset(seed=42, n_assets=15)
    dons = DampedOnlineNewtonPortfolio(beta=1.0, damping=1.0)
    res = run_portfolio_backtest(dons, ds, cost_bps=10.0)
    assert all(abs(sum(w) - 1.0) < 1e-10 for w in res.weights_history)
    assert all(all(wi >= -1e-12 for wi in w) for w in res.weights_history)

    # Verify A_t @ A_t^{-1} == I_d to high precision after 660 rank-1 updates.
    d = ds.n_assets
    mat_a = dons._mat_a
    mat_inv = dons._mat_a_inv
    for i in range(d):
        for j in range(d):
            prod_ij = sum(mat_a[i][k] * mat_inv[k][j] for k in range(d))
            expected = 1.0 if i == j else 0.0
            assert prod_ij == pytest.approx(expected, abs=1e-9)

    # Runtime budget check: 1000 steps x 15 assets must execute well under 0.5s.
    rows = [ds.return_matrix[t % ds.n_periods] for t in range(1000)]
    dons_bench = DampedOnlineNewtonPortfolio(beta=1.0, damping=1.0)
    dons_bench.reset(15)
    t_start = time.perf_counter()
    for row in rows:
        _ = dons_bench.select_weights()
        dons_bench.update(row)
    elapsed = time.perf_counter() - t_start
    assert elapsed < 0.5, f"DONS took {elapsed:.3f}s for 1000x15 (budget < 0.5s)"


def test_tsallis_half_simplex_kkt_and_bandit_convergence() -> None:
    # 1. Exact KKT stationarity: 1 / (eta * sqrt(p_i)) - L_i == lam (constant across i).
    losses = [2.4, 1.1, 3.8, 1.1, 5.0]
    eta = 0.75
    probs = _solve_tsallis_half_simplex(losses, eta)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)
    assert all(p > 0.0 for p in probs)
    lambdas = [1.0 / (eta * math.sqrt(p)) - l_i for p, l_i in zip(probs, losses, strict=True)]
    for lam in lambdas[1:]:
        assert lam == pytest.approx(lambdas[0], abs=1e-10)

    # 2. Stationary bandit convergence & RNG isolation + bounded loss clipping.
    b1 = TsallisINFPortfolio(eta=1.5, return_clip=0.10, seed=7)
    b2 = TsallisINFPortfolio(eta=1.5, return_clip=0.10, seed=7)
    b1.reset(4)
    b2.reset(4)
    assert b1._bounded_loss(10.0) == 0.0
    assert b1._bounded_loss(-0.99) == 1.0

    # Arm 2 dominates every day (+3% vs -2% for others).
    for _ in range(300):
        w1 = b1.select_weights()
        w2 = b2.select_weights()
        assert w1 == w2
        assert sorted(w1) == [0.0, 0.0, 0.0, 1.0]
        b1.update([-0.02, -0.02, 0.03, -0.02])
        b2.update([-0.02, -0.02, 0.03, -0.02])

    assert b1.arm_probabilities[2] > 0.75

    # 3. min_hold_days reduces bandit switching turnover materially.
    ds = generate_regime_stress_dataset(seed=42, n_assets=5)
    res_daily = run_portfolio_backtest(
        TsallisINFPortfolio(min_hold_days=1, seed=42), ds, cost_bps=10.0
    )
    res_hold5 = run_portfolio_backtest(
        TsallisINFPortfolio(min_hold_days=5, seed=42), ds, cost_bps=10.0
    )
    assert sum(res_hold5.turnovers) < 0.35 * sum(res_daily.turnovers)


