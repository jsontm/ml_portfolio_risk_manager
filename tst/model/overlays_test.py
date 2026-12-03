"""Tests for composable turnover regularization and adaptive conformal risk overlays."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.data.synthetic import generate_regime_stress_dataset
from src.model.overlays import (
    AdaptiveConformalRiskPortfolio,
    TurnoverRegularizedPortfolio,
    project_l1_euclidean_no_trade,
    project_l1_kl_no_trade,
)
from src.model.portfolio_oco import (
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    FTRLPredictorPortfolio,
)
from src.reporting.metrics import run_portfolio_backtest


def test_l1_euclidean_no_trade_band_kkt_and_invariance() -> None:
    anchor = [0.50, 0.30, 0.20]
    # Small perturbation strictly inside no-trade band (all |u_i - d_i| <= lambda) -> zero trade.
    target_small = [0.51, 0.29, 0.20]
    w_hold = project_l1_euclidean_no_trade(target_small, anchor, penalty=0.02, total=1.0)
    assert w_hold == pytest.approx(anchor, abs=1e-12)

    # Larger shift: verify exact KKT optimality on active coordinates.
    target_big = [0.80, 0.15, 0.05]
    lam = 0.05
    w = project_l1_euclidean_no_trade(target_big, anchor, penalty=lam, total=1.0)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi >= -1e-15 for wi in w)

    # Infer common multiplier nu from strictly moved positive coordinates.
    nus: list[float] = []
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if wi > 1e-12:
            if wi > di + 1e-10:
                nus.append(-(wi - ui + lam))
            elif wi < di - 1e-10:
                nus.append(-(wi - ui - lam))
    assert nus, "Expected at least one moved coordinate"
    nu = sum(nus) / float(len(nus))
    for val in nus:
        assert val == pytest.approx(nu, abs=1e-10)
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if abs(wi - di) <= 1e-10 and wi > 1e-12:
            assert abs(wi - ui + nu) <= lam + 1e-10


def test_l1_kl_no_trade_band_kkt_and_zero_trade() -> None:
    anchor = [0.40, 0.35, 0.25]
    # Multiplicative move within exp(+-lambda) holds anchor exactly.
    lam = 0.15
    target_small = [0.42, 0.34, 0.24]
    w_hold = project_l1_kl_no_trade(target_small, anchor, penalty=lam, total=1.0)
    assert w_hold == pytest.approx(anchor, abs=1e-12)

    # Larger shift: verify exact KL + L1 KKT conditions.
    target_big = [0.75, 0.15, 0.10]
    w = project_l1_kl_no_trade(target_big, anchor, penalty=lam, total=1.0)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi > 0.0 for wi in w)

    nus: list[float] = []
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if wi > di + 1e-10:
            nus.append(-math.log(wi / ui) - lam)
        elif wi < di - 1e-10:
            nus.append(-math.log(wi / ui) + lam)
    assert nus
    nu = sum(nus) / float(len(nus))
    for val in nus:
        assert val == pytest.approx(nu, abs=1e-10)
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if abs(wi - di) <= 1e-10:
            assert abs(math.log(wi / ui) + nu) <= lam + 1e-10


def test_turnover_regularized_portfolio_cuts_predictor_churn() -> None:
    ds = generate_regime_stress_dataset(seed=7, n_assets=5)
    raw = FTRLPredictorPortfolio(
        reg_func="FTRL_PROXIMAL",
        loss="huber",
        alpha=0.1,
        beta=1.0,
        l1=0.005,
        l2=0.5,
        temperature=12.0,
    )
    reg_kl = TurnoverRegularizedPortfolio(
        FTRLPredictorPortfolio(
            reg_func="FTRL_PROXIMAL",
            loss="huber",
            alpha=0.1,
            beta=1.0,
            l1=0.005,
            l2=0.5,
            temperature=12.0,
        ),
        turnover_penalty=0.08,
        mode="l1_kl",
    )
    reg_l2 = TurnoverRegularizedPortfolio(
        FTRLPredictorPortfolio(
            reg_func="FTRL_PROXIMAL",
            loss="huber",
            alpha=0.1,
            beta=1.0,
            l1=0.005,
            l2=0.5,
            temperature=12.0,
        ),
        turnover_penalty=0.02,
        mode="l1_l2",
    )
    res_raw = run_portfolio_backtest(raw, ds, cost_bps=25.0)
    res_kl = run_portfolio_backtest(reg_kl, ds, cost_bps=25.0)
    res_l2 = run_portfolio_backtest(reg_l2, ds, cost_bps=25.0)

    mean_turn_raw = sum(res_raw.turnovers) / float(len(res_raw.turnovers))
    mean_turn_kl = sum(res_kl.turnovers) / float(len(res_kl.turnovers))
    mean_turn_l2 = sum(res_l2.turnovers) / float(len(res_l2.turnovers))

    assert mean_turn_kl < 0.6 * mean_turn_raw
    assert mean_turn_l2 < 0.6 * mean_turn_raw
    # Strict causality: perturbing future returns must not alter weights at or before t0.
    t0 = 25
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25, 0.30, -0.15, 0.10, 0.02)
    ds_pert = replace(ds, return_matrix=tuple(pert_rows))
    res_kl_pert = run_portfolio_backtest(reg_kl, ds_pert, cost_bps=25.0)
    assert res_kl.weights_history[: t0 + 1] == res_kl_pert.weights_history[: t0 + 1]


def test_aci_boundary_safeguard_and_zero_closed_loop_feedback() -> None:
    """When alpha_t <= 1/(W+1), predicted VaR is +inf and exposure drops to min_exposure.

    Further, scaling exposure must NOT alter the unscaled score history (zero feedback).
    """
    aci_tight = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.005,
        max_weight=None,
        cal_window=30,
        min_cal_observations=20,
        min_vol_observations=5,
        gammas=(0.05,),
        min_exposure=0.10,
        exposure_deadband=0.0,
    )
    aci_loose = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.50,  # Almost never scales down
        max_weight=None,
        cal_window=30,
        min_cal_observations=20,
        min_vol_observations=5,
        gammas=(0.05,),
        min_exposure=0.10,
        exposure_deadband=0.0,
    )
    aci_tight.reset(2)
    aci_loose.reset(2)

    # Warm up past min_vol_observations + min_cal_observations with realistic daily returns.
    import random

    rng = random.Random(11)
    for _ in range(45):
        _ = aci_tight.select_weights()
        _ = aci_loose.select_weights()
        r = rng.gauss(0.0, 0.01)
        aci_tight.update([r, r])
        aci_loose.update([r, r])
    _ = aci_tight.select_weights()
    _ = aci_loose.select_weights()

    # Because both calibrate on UNSCALED risky losses, their internal alpha and predicted VaR
    # must match bit-for-bit despite totally different portfolio exposures!
    assert aci_tight.last_exposure < aci_loose.last_exposure
    assert aci_tight.current_alpha == pytest.approx(aci_loose.current_alpha, abs=1e-15)
    assert aci_tight.predicted_var == pytest.approx(aci_loose.predicted_var, abs=1e-15)

    # Repeated extreme losses push alpha_t below 1/(W+1), triggering infinite VaR -> min_exposure.
    for _ in range(5):
        _ = aci_tight.select_weights()
        aci_tight.update([-0.08, -0.08])
    w_shock = aci_tight.select_weights()
    assert aci_tight.predicted_var is not None and math.isinf(aci_tight.predicted_var)
    assert sum(w_shock) == pytest.approx(0.10, abs=1e-12)


def test_aci_dtaci_coverage_convergence_crash_protection_and_causality() -> None:
    ds = generate_regime_stress_dataset(seed=42, n_assets=8)
    aci = AdaptiveConformalRiskPortfolio(
        ExponentiatedGradientPortfolio(eta=0.5),
        target_alpha=0.05,
        var_budget=0.018,
        max_weight=0.35,
        cal_window=120,
        min_cal_observations=20,
        min_exposure=0.15,
        exposure_deadband=0.05,
    )
    res_aci = run_portfolio_backtest(aci, ds, cost_bps=10.0)
    res_eg = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds, cost_bps=10.0)

    # Empirical exceedance rate tracks target_alpha=0.05 closely across 4 severe regimes.
    exc = aci.empirical_exceedance_rate
    assert exc is not None
    assert 0.015 <= exc <= 0.10

    # Average risky exposure drops sharply during Regime 2 crash (days 205..260) vs Regime 1 calm.
    exp_calm = sum(1.0 - c for c in res_aci.cash_weights[60:200]) / 140.0
    exp_crash = sum(1.0 - c for c in res_aci.cash_weights[210:260]) / 50.0
    exp_recovery = sum(1.0 - c for c in res_aci.cash_weights[520:650]) / 130.0
    assert exp_crash < exp_calm - 0.10
    assert exp_recovery > exp_crash + 0.10

    # Cuts peak-to-trough drawdown materially vs raw EG.
    def _max_dd(cum_rets: tuple[float, ...]) -> float:
        peak = 1.0
        mdd = 0.0
        for r in cum_rets:
            w = 1.0 + r
            peak = max(peak, w)
            mdd = max(mdd, 1.0 - w / peak)
        return mdd

    assert _max_dd(res_aci.cumulative_net_returns) < _max_dd(res_eg.cumulative_net_returns)

    # Strict causality check.
    t0 = 150
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25,) * ds.n_assets
    ds_pert = replace(ds, return_matrix=tuple(pert_rows))
    res_pert = run_portfolio_backtest(aci, ds_pert, cost_bps=10.0)
    assert res_aci.weights_history[: t0 + 1] == res_pert.weights_history[: t0 + 1]

