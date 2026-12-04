"""Tests for post-2019 OPS, bandit, and scale-free meta-allocator portfolio strategies."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import pytest

from src.data.synthetic import generate_regime_stress_dataset
from src.model.modern_ops import (
    AdaHedgeMetaPortfolio,
    DampedOnlineNewtonPortfolio,
    LogBarrierFTRLPortfolio,
    LogBarrierONSPortfolio,
    SoftBayesPortfolio,
    TsallisINFPortfolio,
    _cholesky_inverse,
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
    dons = DampedOnlineNewtonPortfolio(beta=0.25, damping=4.0, scale_damping_by_dim=True)
    res = run_portfolio_backtest(dons, ds, cost_bps=10.0)
    assert dons._effective_damping == pytest.approx(60.0)
    assert all(abs(sum(w) - 1.0) < 1e-10 for w in res.weights_history)
    assert all(all(wi >= -1e-12 for wi in w) for w in res.weights_history)

    # Verify A_t @ A_t^{-1} == I_d to machine precision with periodic Cholesky refresh.
    d = ds.n_assets
    mat_a = dons._mat_a
    mat_inv = dons._mat_a_inv
    mat_inv_exact = _cholesky_inverse(mat_a)
    for i in range(d):
        for j in range(d):
            prod_ij = sum(mat_a[i][k] * mat_inv[k][j] for k in range(d))
            expected = 1.0 if i == j else 0.0
            assert prod_ij == pytest.approx(expected, abs=1e-11)
            assert mat_inv[i][j] == pytest.approx(mat_inv_exact[i][j], abs=1e-11)

    # Runtime budget + 2,000-step drift control check.
    rows = [ds.return_matrix[t % ds.n_periods] for t in range(1000)]
    dons_bench = DampedOnlineNewtonPortfolio(beta=0.25, damping=4.0, refresh_interval=250)
    dons_bench.reset(15)
    t_start = time.perf_counter()
    for row in rows:
        _ = dons_bench.select_weights()
        dons_bench.update(row)
    elapsed = time.perf_counter() - t_start
    assert elapsed < 0.5, f"DONS took {elapsed:.3f}s for 1000x15 (budget < 0.5s)"

    # At step 1000 (right on a refresh_interval multiple), drift must be < 1e-12.
    max_err = max(
        abs(
            sum(dons_bench._mat_a[i][k] * dons_bench._mat_a_inv[k][j] for k in range(15))
            - (1.0 if i == j else 0.0)
        )
        for i in range(15)
        for j in range(15)
    )
    assert max_err < 1e-12


def test_lb_ons_interiority_causality_and_runtime_budget() -> None:
    ds = generate_regime_stress_dataset(seed=42, n_assets=15)
    lb_ons = LogBarrierONSPortfolio(beta=0.5, damping_per_asset=2.0, barrier_weight=0.15)
    res = run_portfolio_backtest(lb_ons, ds, cost_bps=10.0)

    # Strict simplex interiority and non-degenerate adaptation away from equal weight.
    assert all(abs(sum(w) - 1.0) < 1e-12 for w in res.weights_history)
    assert all(min(w) > 1e-4 for w in res.weights_history)
    final_w = res.weights_history[-1]
    assert max(abs(wi - 1.0 / 15.0) for wi in final_w) > 0.01

    # Strict causality check.
    t0 = 120
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25,) * ds.n_assets
    res_pert = run_portfolio_backtest(
        lb_ons, replace(ds, return_matrix=tuple(pert_rows)), cost_bps=10.0
    )
    assert res.weights_history[: t0 + 1] == res_pert.weights_history[: t0 + 1]

    # Runtime budget: 1000 x 15 must execute well under 0.5s.
    rows = [ds.return_matrix[t % ds.n_periods] for t in range(1000)]
    lb_bench = LogBarrierONSPortfolio(beta=0.5, damping_per_asset=2.0, barrier_weight=0.15)
    lb_bench.reset(15)
    t0_s = time.perf_counter()
    for row in rows:
        _ = lb_bench.select_weights()
        lb_bench.update(row)
    elapsed = time.perf_counter() - t0_s
    assert elapsed < 0.5, f"LB-ONS took {elapsed:.3f}s for 1000x15 (budget < 0.5s)"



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

    # 3. min_hold_days reduces independent switching turnover materially, and maximal
    #    coupling collapses daily turnover by >90% while preserving exact marginals.
    ds = generate_regime_stress_dataset(seed=42, n_assets=5)
    res_indep = run_portfolio_backtest(
        TsallisINFPortfolio(min_hold_days=1, coupling="independent", seed=42),
        ds,
        cost_bps=10.0,
    )
    res_hold5 = run_portfolio_backtest(
        TsallisINFPortfolio(min_hold_days=5, coupling="independent", seed=42),
        ds,
        cost_bps=10.0,
    )
    res_coupled = run_portfolio_backtest(
        TsallisINFPortfolio(min_hold_days=1, coupling="maximal", seed=42),
        ds,
        cost_bps=10.0,
    )
    assert sum(res_hold5.turnovers) < 0.35 * sum(res_indep.turnovers)
    assert sum(res_coupled.turnovers) < 0.10 * sum(res_indep.turnovers)

    # 4. Exact maximal coupling preserves marginal distribution and achieves TV switching rate.
    import random

    from src.model.modern_ops import _maximal_coupling_sample

    rng = random.Random(1234)
    p_prev = [0.40, 0.30, 0.20, 0.10]
    p_next = [0.25, 0.35, 0.25, 0.15]
    expected_tv = 0.5 * sum(abs(a - b) for a, b in zip(p_prev, p_next, strict=True))
    counts = [0, 0, 0, 0]
    switches = 0
    n_draws = 20_000
    for _ in range(n_draws):
        prev_arm = _maximal_coupling_sample(rng, None, None, p_prev)
        next_arm = _maximal_coupling_sample(rng, prev_arm, p_prev, p_next)
        counts[next_arm] += 1
        if next_arm != prev_arm:
            switches += 1
    for j, target_p in enumerate(p_next):
        assert counts[j] / float(n_draws) == pytest.approx(target_p, abs=0.015)
    assert switches / float(n_draws) == pytest.approx(expected_tv, abs=0.015)


class _ConstAssetStrategy:
    """Test helper investing 100% in a fixed asset or oscillating between two assets."""

    def __init__(self, arm: int, *, flip: bool = False, name: str = "const") -> None:
        self._arm = arm
        self._flip = flip
        self._name = name
        self._n = 0
        self._t = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        self._n = n_assets
        self._t = 0

    def select_weights(self) -> list[float]:
        idx = (self._t % 2) if self._flip else self._arm
        return [1.0 if i == idx else 0.0 for i in range(self._n)]

    def update(self, asset_returns: object) -> None:
        self._t += 1


def test_adahedge_scale_invariance_cost_awareness_and_causality() -> None:
    # 1. Scale invariance: multiplying log-returns by 0.01x vs 1.0x produces nearly identical
    #    expert weights (unlike AdaNormalHedge which collapses to 1/K on small daily returns!).
    meta_small = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        cost_bps_hint=0.0,
    )
    meta_large = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        cost_bps_hint=0.0,
    )
    meta_small.reset(2)
    meta_large.reset(2)

    base_log_rets = [
        (0.002, -0.001),
        (-0.0005, 0.0002),
        (0.0018, -0.0004),
        (0.0012, 0.0001),
        (-0.0003, 0.0005),
        (0.0025, -0.0008),
    ] * 15

    for lr0, lr1 in base_log_rets:
        _ = meta_small.select_weights()
        _ = meta_large.select_weights()
        meta_small.update([math.expm1(lr0), math.expm1(lr1)])
        meta_large.update([math.expm1(10.0 * lr0), math.expm1(10.0 * lr1)])

    # Exact scale invariance in log-loss space!
    assert meta_small.expert_weights[0] == pytest.approx(meta_large.expert_weights[0], abs=1e-9)
    assert meta_small.expert_weights[0] > 0.85

    # 2. Cost-aware scoring penalizes a high-turnover flipper vs a calm holder under 50 bps.
    meta_cost = AdaHedgeMetaPortfolio(
        [
            _ConstAssetStrategy(0, flip=False, name="calm"),
            _ConstAssetStrategy(0, flip=True, name="flipper"),
        ],
        cost_bps_hint=50.0,
    )
    meta_cost.reset(2)
    for _ in range(40):
        _ = meta_cost.select_weights()
        meta_cost.update([0.002, 0.002])  # Identical gross return, flipper pays 50 bps/day!
    assert meta_cost.expert_weights[0] > 0.90

    # 3. Causality check on full synthetic regime stress dataset.
    ds = generate_regime_stress_dataset(seed=42, n_assets=6)
    meta = AdaHedgeMetaPortfolio(
        [LogBarrierFTRLPortfolio(eta=1.5), SoftBayesPortfolio(eta=0.5)],
        cost_bps_hint=10.0,
    )
    res_a = run_portfolio_backtest(meta, ds, cost_bps=10.0)
    t0 = 100
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25,) * ds.n_assets
    res_b = run_portfolio_backtest(meta, replace(ds, return_matrix=tuple(pert_rows)), cost_bps=10.0)
    assert res_a.weights_history[: t0 + 1] == res_b.weights_history[: t0 + 1]


def test_fixed_share_adahedge_scale_invariance_floor_and_regime_recovery() -> None:
    # 1. Strict scale-invariance preserved under share_alpha > 0.
    fs_small = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        share_alpha=0.02,
    )
    fs_large = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        share_alpha=0.02,
    )
    fs_small.reset(2)
    fs_large.reset(2)

    base_log_rets = [
        (0.002, -0.001),
        (-0.0004, 0.0003),
        (0.0015, -0.0006),
        (0.0010, 0.0001),
    ] * 15
    for lr0, lr1 in base_log_rets:
        _ = fs_small.select_weights()
        _ = fs_large.select_weights()
        fs_small.update([math.expm1(lr0), math.expm1(lr1)])
        fs_large.update([math.expm1(10.0 * lr0), math.expm1(10.0 * lr1)])
        # Floor guarantee: every expert retains at least share_alpha / K.
        assert min(fs_small.expert_weights) >= 0.02 / 2.0 - 1e-12

    assert fs_small.expert_weights[0] == pytest.approx(fs_large.expert_weights[0], abs=1e-9)

    # 2. Faster regime-switch recovery vs static AdaHedge (share_alpha=0.0).
    static_meta = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        share_alpha=0.0,
    )
    fs_meta = AdaHedgeMetaPortfolio(
        [_ConstAssetStrategy(0, name="e0"), _ConstAssetStrategy(1, name="e1")],
        share_alpha=0.02,
    )
    static_meta.reset(2)
    fs_meta.reset(2)

    # Regime 1 (120 days): asset 0 strongly outperforms asset 1.
    for _ in range(120):
        _ = static_meta.select_weights()
        _ = fs_meta.select_weights()
        static_meta.update([0.006, -0.004])
        fs_meta.update([0.006, -0.004])
    assert fs_meta.expert_weights[1] >= 0.01 - 1e-12

    # Regime 2 (25 days): sharp reversal where asset 1 strongly outperforms asset 0.
    for _ in range(25):
        _ = static_meta.select_weights()
        _ = fs_meta.select_weights()
        static_meta.update([-0.005, 0.008])
        fs_meta.update([-0.005, 0.008])
    assert fs_meta.expert_weights[1] > 0.80
    assert fs_meta.expert_weights[1] > static_meta.expert_weights[1] + 0.30

    # 3. Causality check on full synthetic stress dataset.
    ds = generate_regime_stress_dataset(seed=42, n_assets=6)
    fs_causal = AdaHedgeMetaPortfolio(
        [LogBarrierFTRLPortfolio(eta=1.5), SoftBayesPortfolio(eta=0.5)],
        cost_bps_hint=10.0,
        share_alpha=0.015,
    )
    res_a = run_portfolio_backtest(fs_causal, ds, cost_bps=10.0)
    t0 = 100
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25,) * ds.n_assets
    res_b = run_portfolio_backtest(
        fs_causal, replace(ds, return_matrix=tuple(pert_rows)), cost_bps=10.0
    )
    assert res_a.weights_history[: t0 + 1] == res_b.weights_history[: t0 + 1]




