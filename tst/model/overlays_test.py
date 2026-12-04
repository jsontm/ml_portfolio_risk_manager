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


def test_l1_projections_edge_cases_and_randomized_kkt_optimality() -> None:
    """Verify exact KKT optimality across edge cases and 100 randomized projection instances."""
    import random
    import time

    # Edge cases: total=0, penalty=0, all-zero anchor, partial total < 1, zero target coords.
    assert project_l1_euclidean_no_trade([0.6, 0.4], [0.5, 0.5], penalty=0.05, total=0.0) == [
        0.0,
        0.0,
    ]
    assert project_l1_kl_no_trade([0.6, 0.4], [0.5, 0.5], penalty=0.05, total=0.0) == [0.0, 0.0]

    w_l2_p0 = project_l1_euclidean_no_trade(
        [0.8, 0.2, 0.0], [0.3, 0.4, 0.3], penalty=0.0, total=1.0
    )
    assert w_l2_p0 == pytest.approx([0.8, 0.2, 0.0], abs=1e-13)
    w_kl_p0 = project_l1_kl_no_trade([0.6, 0.4, 0.0], [0.2, 0.5, 0.3], penalty=0.0, total=0.5)
    assert w_kl_p0 == pytest.approx([0.3, 0.2, 0.0], abs=1e-13)

    # All-zero anchor must still hit exact total and satisfy KKT.
    w_l2_zero_a = project_l1_euclidean_no_trade(
        [0.5, 0.3, 0.2], [0.0, 0.0, 0.0], penalty=0.05, total=0.6
    )
    assert sum(w_l2_zero_a) == pytest.approx(0.6, abs=1e-12)
    assert all(wi >= -1e-15 for wi in w_l2_zero_a)

    w_kl_zero_a = project_l1_kl_no_trade([0.5, 0.3, 0.2], [0.0, 0.0, 0.0], penalty=0.08, total=0.6)
    assert sum(w_kl_zero_a) == pytest.approx(0.6, abs=1e-12)
    assert w_kl_zero_a == pytest.approx([0.3, 0.18, 0.12], abs=1e-12)

    # Randomized KKT optimality checks + runtime budget across 200 instances of d=15.
    rng = random.Random(123)
    t0 = time.perf_counter()
    for trial in range(200):
        d_dim = 15
        raw_u = [0.0 if (trial % 5 == 0 and j == 0) else rng.random() + 0.02 for j in range(d_dim)]
        u_sum = sum(raw_u)
        target = [x / u_sum for x in raw_u]
        raw_d = [0.0 if (trial % 4 == 0 and j == 1) else rng.random() + 0.01 for j in range(d_dim)]
        d_sum = sum(raw_d)
        anchor = [x / d_sum for x in raw_d]
        total = 1.0 if trial % 3 != 0 else 0.45
        lam_l2 = 0.015 if trial % 2 == 0 else 0.002
        lam_kl = 0.08 if trial % 2 == 0 else 0.01

        # L1-L2 KKT check
        w_l2 = project_l1_euclidean_no_trade(target, anchor, penalty=lam_l2, total=total)
        assert sum(w_l2) == pytest.approx(total, abs=1e-11)
        assert all(wi >= -1e-15 for wi in w_l2)
        nus_l2 = [
            -(wi - ui + lam_l2) if wi > di + 1e-11 else -(wi - ui - lam_l2)
            for wi, ui, di in zip(w_l2, target, anchor, strict=True)
            if wi > 1e-11 and abs(wi - di) > 1e-11
        ]
        if nus_l2:
            nu = sum(nus_l2) / float(len(nus_l2))
            for val in nus_l2:
                assert val == pytest.approx(nu, abs=1e-10)
            for wi, ui, di in zip(w_l2, target, anchor, strict=True):
                if wi > 1e-11 and abs(wi - di) <= 1e-11:
                    assert abs(wi - ui + nu) <= lam_l2 + 1e-10

        # L1-KL KKT check
        w_kl = project_l1_kl_no_trade(target, anchor, penalty=lam_kl, total=total)
        assert sum(w_kl) == pytest.approx(total, abs=1e-11)
        assert all(wi >= -1e-15 for wi in w_kl)
        nus_kl = [
            -math.log(wi / ui) - lam_kl if wi > di + 1e-11 else -math.log(wi / ui) + lam_kl
            for wi, ui, di in zip(w_kl, target, anchor, strict=True)
            if ui > 1e-15 and wi > 1e-12 and abs(wi - di) > 1e-11
        ]
        if nus_kl:
            nu = sum(nus_kl) / float(len(nus_kl))
            for val in nus_kl:
                assert val == pytest.approx(nu, abs=1e-9)
            for wi, ui, di in zip(w_kl, target, anchor, strict=True):
                if ui > 1e-15 and abs(wi - di) <= 1e-11:
                    assert abs(math.log(wi / ui) + nu) <= lam_kl + 1e-9
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"200 L1-L2 + 200 L1-KL solves took {elapsed:.3f}s (expected < 1.0s)"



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


def test_aci_cvar_and_asymmetric_reentry_smoothing() -> None:
    """Verify Conformal CVaR >= VaR, zero-feedback alpha parity, and asymmetric smoothing."""
    import random

    aci_var = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.020,
        risk_measure="var",
        max_weight=None,
        cal_window=60,
        min_cal_observations=20,
        min_vol_observations=5,
        exposure_deadband=0.0,
    )
    aci_cvar = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.020,
        risk_measure="cvar",
        reentry_smoothing=0.35,
        max_weight=None,
        cal_window=60,
        min_cal_observations=20,
        min_vol_observations=5,
        exposure_deadband=0.0,
    )
    aci_var.reset(2)
    aci_cvar.reset(2)

    rng = random.Random(29)
    strictly_greater_seen = False
    for day in range(70):
        w_v = aci_var.select_weights()
        w_c = aci_cvar.select_weights()
        # Idempotency check: calling select_weights() twice before update() must be identical.
        assert aci_cvar.select_weights() == w_c
        assert sum(w_v) <= 1.0 + 1e-12
        assert sum(w_c) <= 1.0 + 1e-12

        if aci_cvar.predicted_var is not None and aci_cvar.predicted_risk is not None:
            # Zero closed-loop feedback: alpha and predicted VaR match bit-for-bit.
            assert aci_cvar.current_alpha == pytest.approx(aci_var.current_alpha, abs=1e-15)
            assert aci_cvar.predicted_var == pytest.approx(aci_var.predicted_var, abs=1e-15)
            if not math.isinf(aci_cvar.predicted_var):
                assert aci_cvar.predicted_risk >= aci_cvar.predicted_var - 1e-15
                if aci_cvar.predicted_risk > aci_cvar.predicted_var + 1e-6:
                    strictly_greater_seen = True

        # Inject fat-tailed shocks on days 30-31, then calm positive returns from day 40+.
        if day in (30, 31):
            r = -0.075
        elif day >= 40:
            r = 0.002
        else:
            r = rng.gauss(0.0, 0.01)
        aci_var.update([r, r])
        aci_cvar.update([r, r])

    assert strictly_greater_seen, "Expected CVaR strictly > VaR once fat-tail shocks enter window"

    # Asymmetric smoothing: immediate downward deleveraging on shock, gradual upward ramp in calm.
    aci_fast = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.015,
        risk_measure="cvar",
        reentry_smoothing=None,
        max_weight=None,
        cal_window=40,
        min_cal_observations=20,
        min_vol_observations=5,
        exposure_deadband=0.0,
    )
    aci_smooth = AdaptiveConformalRiskPortfolio(
        EqualWeightPortfolio(),
        target_alpha=0.05,
        var_budget=0.015,
        risk_measure="cvar",
        reentry_smoothing=0.25,
        max_weight=None,
        cal_window=40,
        min_cal_observations=20,
        min_vol_observations=5,
        exposure_deadband=0.0,
    )
    ds = generate_regime_stress_dataset(seed=42, n_assets=6)
    res_fast = run_portfolio_backtest(aci_fast, ds, cost_bps=10.0)
    res_smooth = run_portfolio_backtest(aci_smooth, ds, cost_bps=10.0)
    # Smooth re-entry should strictly cut total turnover across regime transitions.
    assert sum(res_smooth.turnovers) < sum(res_fast.turnovers)

    # Strict causality check for CVaR + smoothing.
    t0 = 150
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25,) * ds.n_assets
    res_pert = run_portfolio_backtest(
        aci_smooth, replace(ds, return_matrix=tuple(pert_rows)), cost_bps=10.0
    )
    assert res_smooth.weights_history[: t0 + 1] == res_pert.weights_history[: t0 + 1]


