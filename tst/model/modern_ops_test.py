"""Tests for post-2019 OPS, bandit, and scale-free meta-allocator portfolio strategies."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.data.synthetic import generate_regime_stress_dataset
from src.model.modern_ops import LogBarrierFTRLPortfolio, _solve_log_barrier_simplex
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
