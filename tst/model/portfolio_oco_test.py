"""Tests for OCO portfolio strategies, exact simplex projections, features, and risk controls."""

from __future__ import annotations

import math

import pytest

from src.model.portfolio_oco import (
    EpsilonGreedyPortfolio,
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    FollowTheLeaderPortfolio,
    FTRLPredictorPortfolio,
    OnlineFeatureExtractor,
    RiskManagedPortfolio,
    SimplexFTRLPortfolio,
    project_capped_entropic_simplex,
    project_capped_simplex,
    project_simplex,
)


def test_project_simplex_kkt_optimality() -> None:
    v = [0.9, -0.3, 0.4, 0.1, -1.2]
    w = project_simplex(v, z=1.0)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi >= -1e-15 for wi in w)

    # KKT: w_i - v_i = -theta for w_i > 0, and v_i <= theta for w_i == 0.
    active_thetas = [vi - wi for vi, wi in zip(v, w, strict=True) if wi > 1e-12]
    assert len(active_thetas) >= 1
    theta = active_thetas[0]
    for t in active_thetas:
        assert t == pytest.approx(theta, abs=1e-12)
    for vi, wi in zip(v, w, strict=True):
        if wi <= 1e-12:
            assert vi <= theta + 1e-12


def test_project_capped_simplex_kkt_optimality() -> None:
    v = [2.5, 1.2, 0.3, -0.4, 0.8]
    cap = 0.35
    total = 1.0
    w = project_capped_simplex(v, cap=cap, total=total)
    assert sum(w) == pytest.approx(total, abs=1e-12)
    assert all(-1e-15 <= wi <= cap + 1e-15 for wi in w)

    # KKT for capped simplex:
    #   0 < w_i < cap  => v_i - w_i == tau
    #   w_i == 0       => v_i <= tau
    #   w_i == cap     => v_i - cap >= tau
    free_taus = [vi - wi for vi, wi in zip(v, w, strict=True) if 1e-12 < wi < cap - 1e-12]
    assert len(free_taus) >= 1
    tau = free_taus[0]
    for t in free_taus:
        assert t == pytest.approx(tau, abs=1e-12)
    for vi, wi in zip(v, w, strict=True):
        if wi <= 1e-12:
            assert vi <= tau + 1e-12
        elif wi >= cap - 1e-12:
            assert vi - cap >= tau - 1e-12

    with pytest.raises(ValueError, match="Infeasible"):
        project_capped_simplex([1.0, 2.0], cap=0.4, total=1.0)


def test_project_capped_entropic_simplex_kkt_and_stability() -> None:
    scores = [500.0, 498.5, 497.0, -500.0, 498.0]
    cap = 0.35
    total = 1.0
    w = project_capped_entropic_simplex(scores, cap=cap, total=total)
    assert sum(w) == pytest.approx(total, abs=1e-12)
    assert all(0.0 <= wi <= cap + 1e-15 for wi in w)

    # KKT: log(w_i) - s_i is constant (-tau) on free positive coordinates, and <= -tau on capped.
    free_consts = [
        math.log(wi) - si for si, wi in zip(scores, w, strict=True) if 1e-12 < wi < cap - 1e-12
    ]
    assert len(free_consts) >= 1
    const = free_consts[0]
    for c in free_consts:
        assert c == pytest.approx(const, abs=1e-10)
    for si, wi in zip(scores, w, strict=True):
        if wi >= cap - 1e-12:
            assert math.log(wi) - si <= const + 1e-10


def test_ftl_best_asset_and_cover_oscillating_bcrp() -> None:
    # 1. Best-asset FTL selects the true cumulative wealth leader with zero regularization.
    ftl_best = FollowTheLeaderPortfolio(mode="best_asset")
    ftl_best.reset(3)
    assert ftl_best.select_weights() == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    ftl_best.update([0.02, 0.05, -0.01])
    assert ftl_best.select_weights() == pytest.approx([0.0, 1.0, 0.0])
    ftl_best.update([0.10, -0.05, 0.00])
    assert ftl_best.select_weights() == pytest.approx([1.0, 0.0, 0.0])

    # 2. Cover (1984) oscillating market: Asset 0 alternates (+100%, -50%), Asset 1 is cash (0%).
    # Buy-and-hold stays at 1.0, while BCRP w* = (0.5, 0.5) compounds at 1.125x every 2 days.
    ftl_bcrp = FollowTheLeaderPortfolio(mode="simplex", tol=1e-10)
    ftl_bcrp.reset(2)
    for t in range(20):
        ftl_bcrp.update([1.0, 0.0] if t % 2 == 0 else [-0.5, 0.0])
    w_opt = ftl_bcrp.select_weights()
    assert w_opt == pytest.approx([0.5, 0.5], abs=1e-6)


def test_simplex_ftrl_and_exponentiated_gradient_invariants() -> None:
    ent = SimplexFTRLPortfolio(regularizer="entropic", eta=0.5, adaptive_lr=False)
    euc = SimplexFTRLPortfolio(regularizer="euclidean", eta=0.5, adaptive_lr=True)
    eg = ExponentiatedGradientPortfolio(eta=0.5)

    for strat in (ent, euc, eg):
        strat.reset(3)
        assert strat.select_weights() == pytest.approx([1 / 3, 1 / 3, 1 / 3])

    returns = [[0.04, 0.0, -0.02], [0.03, 0.01, -0.01], [0.02, -0.01, 0.0]]
    for row in returns:
        for strat in (ent, euc, eg):
            strat.update(row)
            w = strat.select_weights()
            assert sum(w) == pytest.approx(1.0, abs=1e-12)
            assert all(wi >= 0.0 for wi in w)
            assert w[0] > w[2]  # outperforming asset gains weight

    # Constant-lr entropic FTRL and Helmbold EG share identical multiplicative updates!
    assert ent.select_weights() == pytest.approx(eg.select_weights(), abs=1e-12)


def test_online_feature_extractor_is_strictly_causal() -> None:
    ext_a = OnlineFeatureExtractor(short_window=3, long_window=6)
    ext_b = OnlineFeatureExtractor(short_window=3, long_window=6)
    ext_a.reset(2)
    ext_b.reset(2)

    assert ext_a.n_features == 7
    f0 = ext_a.extract()
    assert len(f0) == 2 and all(len(v) == 7 for v in f0)
    # Idempotency before update.
    assert ext_a.extract() == f0

    history = [
        [0.01, -0.01],
        [0.02, 0.005],
        [-0.015, 0.01],
        [0.03, -0.02],
        [0.005, 0.015],
    ]
    for row in history:
        assert ext_a.extract() == ext_b.extract()
        ext_a.update(row)
        ext_b.update(row)

    # Identical right before diverging future day.
    assert ext_a.extract() == ext_b.extract()
    # Bias coordinate stays exact 1.0, standardized features bounded within z_clip.
    for vec in ext_a.extract():
        assert vec[0] == 1.0
        assert all(-5.0 <= z <= 5.0 for z in vec[1:])

    ext_a.update([0.50, -0.40])
    ext_b.update([-0.40, 0.50])
    assert ext_a.extract() != ext_b.extract()


def test_online_feature_extractor_cross_sectional_features_and_causality() -> None:
    ext = OnlineFeatureExtractor(
        short_window=3, long_window=6, include_cross_sectional=True
    )
    assert ext.n_features == 9
    assert ext.feature_names[-2:] == ("rel_mean_long", "inv_vol_rank")
    ext.reset(3)
    assert len(ext.extract()[0]) == 9

    # Check exact centered inverse-vol rank ordering (+1 lowest vol, -1 highest vol, 0 on ties).
    assert OnlineFeatureExtractor._centered_inverse_vol_ranks([0.01, 0.03, 0.08]) == pytest.approx(
        [1.0, 0.0, -1.0]
    )
    assert OnlineFeatureExtractor._centered_inverse_vol_ranks([0.02, 0.02, 0.02]) == pytest.approx(
        [0.0, 0.0, 0.0]
    )

    # Causality: identical prefixes produce bit-for-bit identical 9-feature outputs.
    ext_b = OnlineFeatureExtractor(
        short_window=3, long_window=6, include_cross_sectional=True
    )
    ext_b.reset(3)
    for row in ([0.01, 0.05, -0.02], [0.01, -0.04, 0.02], [0.01, 0.06, -0.01], [0.01, -0.05, 0.03]):
        ext.update(row)
        ext_b.update(row)
        assert ext.extract() == ext_b.extract()
        for vec in ext.extract():
            assert len(vec) == 9
            assert all(math.isfinite(x) for x in vec)

    # FTRLPredictorPortfolio integrates 9-feature extractor cleanly end-to-end.
    strat = FTRLPredictorPortfolio(
        reg_func="FTRL_PROXIMAL",
        loss="huber",
        include_cross_sectional=True,
    )
    strat.reset(3)
    assert strat.models[0].features == 9
    for row in ([0.01, -0.01, 0.02], [-0.02, 0.03, 0.0], [0.005, 0.01, -0.01]):
        w = strat.select_weights()
        assert sum(w) == pytest.approx(1.0, abs=1e-12)
        strat.update(row)



def test_ftrl_predictor_and_epsilon_greedy_portfolio_adapters() -> None:
    for reg in ("FTRL_PROXIMAL", "RDA", "XIAO_RDA", "FOBOS"):
        strat = FTRLPredictorPortfolio(reg_func=reg, loss="logistic", allocation="softmax")
        strat.reset(3)
        for row in ([0.02, -0.01, 0.0], [0.01, 0.03, -0.02], [-0.01, 0.02, 0.01]):
            w = strat.select_weights()
            assert sum(w) == pytest.approx(1.0, abs=1e-12)
            assert all(wi >= 0.0 for wi in w)
            strat.update(row)

    eg_port = EpsilonGreedyPortfolio(epsilon=0.2, seed=42)
    eg_port.reset(3)
    w = eg_port.select_weights()
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert sorted(w) == [0.0, 0.0, 1.0]
    eg_port.update([0.01, -0.01, 0.02])


def test_risk_managed_portfolio_cap_vol_targeting_and_drawdown_brake() -> None:
    # 1. Concentration cap clips an aggressive single-asset inner strategy.
    inner_concentrated = FollowTheLeaderPortfolio(mode="best_asset")
    capped = RiskManagedPortfolio(
        inner_concentrated,
        max_weight=0.35,
        target_annual_vol=None,
        max_drawdown=None,
    )
    capped.reset(4)
    capped.select_weights()
    capped.update([0.10, 0.0, 0.0, 0.0])  # Inner FTL now wants [1, 0, 0, 0]
    w_capped = capped.select_weights()
    assert max(w_capped) <= 0.35 + 1e-12
    assert sum(w_capped) == pytest.approx(1.0, abs=1e-12)

    # 2. Volatility targeting shifts exposure into cash when realized vol exceeds target.
    vol_managed = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=0.10,
        vol_window=10,
        min_vol_observations=4,
        max_drawdown=None,
    )
    vol_managed.reset(2)
    for t in range(8):
        _ = vol_managed.select_weights()
        # High volatility +-5% daily (~79% annualized) -> exposure must scale well below 1.0
        r = 0.05 if t % 2 == 0 else -0.05
        vol_managed.update([r, r])
    w_vol = vol_managed.select_weights()
    assert sum(w_vol) < 0.25

    # 3. Drawdown circuit breaker activates at max_drawdown and cuts exposure to drawdown_scale.
    dd_managed = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=None,
        max_drawdown=0.15,
        drawdown_scale=0.25,
        recovery_drawdown=0.05,
    )
    dd_managed.reset(2)
    initial_brake = dd_managed.brake_active
    assert not initial_brake
    w_init = dd_managed.select_weights()
    assert sum(w_init) == pytest.approx(1.0, abs=1e-12)

    dd_managed.update([-0.20, -0.20])  # 20% drawdown >= 15% trigger
    assert dd_managed.brake_active
    assert dd_managed.current_drawdown == pytest.approx(0.20, abs=1e-12)
    w_braked = dd_managed.select_weights()
    assert sum(w_braked) == pytest.approx(0.25, abs=1e-12)


def test_risk_managed_portfolio_unscaled_vol_prevents_closed_loop_collapse() -> None:
    """Deleveraging must not shrink realized_annual_vol when vol_on_unscaled=True."""
    unscaled = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=0.10,
        vol_window=10,
        min_vol_observations=4,
        max_drawdown=0.15,
        drawdown_scale=0.25,
        recovery_drawdown=0.05,
        vol_on_unscaled=True,
    )
    scaled_legacy = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=0.10,
        vol_window=10,
        min_vol_observations=4,
        max_drawdown=0.15,
        drawdown_scale=0.25,
        recovery_drawdown=0.05,
        vol_on_unscaled=False,
    )
    unscaled.reset(2)
    scaled_legacy.reset(2)

    # Trigger brake on day 0, then oscillate +-3% daily (~48% annualized risky vol).
    _ = unscaled.select_weights()
    _ = scaled_legacy.select_weights()
    unscaled.update([-0.20, -0.20])
    scaled_legacy.update([-0.20, -0.20])
    assert unscaled.brake_active
    assert scaled_legacy.brake_active

    for t in range(12):
        _ = unscaled.select_weights()
        _ = scaled_legacy.select_weights()
        r = 0.03 if t % 2 == 0 else -0.03
        unscaled.update([r, r])
        scaled_legacy.update([r, r])

    assert unscaled.realized_annual_vol is not None
    assert scaled_legacy.realized_annual_vol is not None
    # Unscaled vol tracks true +-3% risky basket (~48-50%), while legacy scaled vol collapses.
    assert unscaled.realized_annual_vol > 0.40
    assert scaled_legacy.realized_annual_vol < 0.15
    # With vol_on_unscaled=True, exposure stays disciplined rather than snapping back up.
    assert sum(unscaled.select_weights()) < sum(scaled_legacy.select_weights())


def test_risk_managed_portfolio_hysteresis_and_net_cost_sync() -> None:
    """Hysteresis prevents chattering around max_drawdown and cost_bps_hint tracks net wealth."""
    rm = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=None,
        max_drawdown=0.10,
        drawdown_scale=0.25,
        recovery_drawdown=0.04,
        cost_bps_hint=50.0,
    )
    rm.reset(2)
    _ = rm.select_weights()
    rm.update([-0.12, -0.12])  # Drawdown 12% >= 10% -> brake on
    assert rm.brake_active

    # Small rebound leaves drawdown at ~10.8% (> 4% recovery_drawdown) -> stays braked.
    w_low = rm.select_weights()
    assert sum(w_low) == pytest.approx(0.25, abs=1e-12)
    rm.update([0.05, 0.05])
    assert rm.brake_active

    # Verify cost_bps_hint deducts turnover cost on the 75% cash shift (0.75 * 50bps = 37.5bps).
    # Without cost: wealth = 0.88 * (1 + 0.25 * 0.05) = 0.891.
    # With 50 bps on 0.75 turnover: 0.88 * (1 + 0.0125) * (1 - 0.75 * 0.005) = 0.88765875.
    expected_dd = 1.0 - (0.88 * 1.0125 * (1.0 - 0.75 * 0.005))
    assert rm.current_drawdown == pytest.approx(expected_dd, rel=1e-9)

