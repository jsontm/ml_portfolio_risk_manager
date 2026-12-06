"""Unit and behavioral tests for BOCPDDetector, BOCPDAdaptiveSchurPortfolio, and ContextualMeta."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.hierarchical import OnlineSchurPortfolio
from src.model.portfolio_oco import EqualWeightPortfolio, ExponentiatedGradientPortfolio
from src.model.regime_ml import (
    BOCPDAdaptiveSchurPortfolio,
    BOCPDDetector,
    ContextualMetaPortfolio,
)
from src.model.signals import OnlineTSMOMPortfolio
from src.reporting.export_web_data import _reprice_backtest_result
from src.reporting.metrics import run_portfolio_backtest


def _make_dataset(
    rows: Sequence[tuple[float, ...]],
    *,
    tickers: tuple[str, ...] = ("A", "B", "C", "D"),
    rf_daily: Sequence[float] | None = None,
) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(tickers)
    price_dates = tuple(
        f"{2020 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    returns: dict[str, tuple[float, ...]] = {
        tickers[j]: tuple(float(row[j]) for row in rows) for j in range(n_assets)
    }
    prices: dict[str, list[float]] = {tk: [100.0] for tk in tickers}
    for row in rows:
        for j, tk in enumerate(tickers):
            prices[tk].append(prices[tk][-1] * (1.0 + float(row[j])))
    return AlignedStockDataset(
        tickers=tickers,
        dates=price_dates[1:],
        price_dates=price_dates,
        prices={tk: tuple(vals) for tk, vals in prices.items()},
        returns=returns,
        return_matrix=tuple(tuple(float(x) for x in row) for row in rows),
        uses_adjusted_close={tk: True for tk in tickers},
        risk_free_returns=tuple(float(x) for x in rf_daily) if rf_daily is not None else None,
        anomalies=(),
    )


class _SingleAssetExpert:
    """Minimal deterministic child expert concentrating 100% in one asset."""

    def __init__(self, asset_index: int, name: str) -> None:
        self._asset_index = asset_index
        self._name = name
        self._n_assets = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        self._n_assets = n_assets

    def select_weights(self) -> list[float]:
        weights = [0.0] * self._n_assets
        weights[self._asset_index] = 1.0
        return weights

    def update(self, asset_returns: Sequence[float]) -> None:
        _ = asset_returns


def test_regime_ml_parameter_validation() -> None:
    """Invalid hyperparameters raise clear ValueErrors."""
    with pytest.raises(ValueError, match="hazard_rate"):
        BOCPDDetector(hazard_rate=0.0)
    with pytest.raises(ValueError, match="max_run_length"):
        BOCPDDetector(max_run_length=2)
    with pytest.raises(ValueError, match="short_run_window"):
        BOCPDDetector(max_run_length=20, short_run_window=20)
    with pytest.raises(ValueError, match="max_active_bins"):
        BOCPDDetector(max_active_bins=2)

    with pytest.raises(ValueError, match="fast_half_life"):
        BOCPDAdaptiveSchurPortfolio(slow_half_life=20.0, fast_half_life=30.0)
    with pytest.raises(ValueError, match="min_exposure"):
        BOCPDAdaptiveSchurPortfolio(min_exposure=0.0)
    with pytest.raises(ValueError, match="space"):
        BOCPDAdaptiveSchurPortfolio(space="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=">= 2 child experts"):
        ContextualMetaPortfolio([EqualWeightPortfolio()])
    with pytest.raises(ValueError, match="min_expert_weight"):
        ContextualMetaPortfolio(
            [EqualWeightPortfolio(), ExponentiatedGradientPortfolio()],
            min_expert_weight=0.6,
        )
    with pytest.raises(ValueError, match="l2_reg"):
        ContextualMetaPortfolio(
            [EqualWeightPortfolio(), ExponentiatedGradientPortfolio()],
            l2_reg=-1.0,
        )


@pytest.mark.parametrize("max_active_bins", [None, 24])
def test_bocpd_detector_simplex_and_directional_jump_gating(
    max_active_bins: int | None,
) -> None:
    """BOCPD preserves exact simplex sum 1.0 past R_max, flags upward jumps <=5d, ignores calm."""
    rng = random.Random(42)
    det = BOCPDDetector(
        mu0=-9.5,
        kappa0=0.5,
        alpha0=2.0,
        beta0=2.0,
        hazard_rate=1.0 / 126.0,
        max_run_length=250,
        short_run_window=21,
        baseline_half_life=252.0,
        upward_scale=1.25,
        upward_margin=0.40,
        max_active_bins=max_active_bins,
    )

    up_trigger_delay: int | None = None
    mid_crisis_stresses: list[float] = []
    down_max_stress = 0.0
    down_max_short_prob = 0.0

    # 300 calm days (past R_max=250), 100 crisis days, 100 calm recovery days.
    for t in range(500):
        obs = rng.gauss(-9.5, 0.7) if (t < 300 or t >= 400) else rng.gauss(-6.0, 0.7)
        state = det.update(obs)

        probs = det.run_length_probs
        assert len(probs) <= det.max_run_length + 1
        assert math.isclose(sum(probs), 1.0, rel_tol=0.0, abs_tol=1e-12)
        assert all(p >= 0.0 for p in probs)

        if 300 <= t < 305 and up_trigger_delay is None and state.upward_stress_prob > 0.4:
            up_trigger_delay = t - 300 + 1
        if 330 <= t < 400:
            mid_crisis_stresses.append(state.upward_stress_prob)
        if t >= 400:
            down_max_stress = max(down_max_stress, state.upward_stress_prob)
            if t < 415:
                down_max_short_prob = max(down_max_short_prob, state.short_run_prob)

    # Upward stress jump detected rapidly (<= 5d) and stays active across a multi-month crisis.
    assert up_trigger_delay is not None and up_trigger_delay <= 5
    assert sum(mid_crisis_stresses) / len(mid_crisis_stresses) > 0.75
    # Downward calming jump raises bidirectional short_run_prob but NEVER upward stress.
    assert down_max_short_prob > 0.85
    assert down_max_stress == 0.0


def test_bocpd_schur_zero_lookahead_cash_conservation_and_repricing_parity() -> None:
    """BOCPDAdaptiveSchurPortfolio has zero lookahead, conserves cash, and is cost-agnostic."""
    rng = random.Random(101)
    base_rows = [tuple(rng.gauss(0.0004, 0.011) for _ in range(4)) for _ in range(150)]
    pert_rows = list(base_rows)
    for t in range(80, 150):
        pert_rows[t] = (-0.09, 0.08, -0.07, 0.09)

    rf_series = [0.0002] * 150
    ds_base = _make_dataset(base_rows, rf_daily=rf_series)
    ds_pert = _make_dataset(pert_rows, rf_daily=rf_series)

    res_base = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds_base, cost_bps=10.0)
    res_pert = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds_pert, cost_bps=10.0)

    # Bit-for-bit invariance strictly prior to perturbation horizon t = 80.
    assert res_base.weights_history[:80] == res_pert.weights_history[:80]

    for w in res_base.weights_history:
        assert all(wi >= -1e-12 for wi in w)
        assert 0.35 - 1e-6 <= sum(w) <= 1.0 + 1e-9

    # Cost-agnostic exact repricing parity at 50 bps.
    res_0 = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds_base, cost_bps=0.0)
    res_50_direct = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds_base, cost_bps=50.0)
    res_50_repriced = _reprice_backtest_result(res_0, 50.0)
    assert res_50_direct.weights_history == res_50_repriced.weights_history
    assert res_50_direct.net_returns == pytest.approx(res_50_repriced.net_returns, abs=1e-12)


def test_bocpd_schur_delevers_crisis_and_recovers_on_calm() -> None:
    """BOCPD-Schur cuts exposure on a vol spike and restores exposure when volatility calms."""
    rng = random.Random(77)
    rows: list[tuple[float, float, float, float]] = []
    # 120 calm days -> 80 high-vol crash days -> 120 calm recovery days.
    for t in range(320):
        if t < 120 or t >= 200:
            rows.append(tuple(rng.gauss(0.0005, 0.006) for _ in range(4)))  # type: ignore[arg-type]
        else:
            mkt = rng.gauss(-0.003, 0.032)
            rows.append(tuple(mkt + rng.gauss(0.0, 0.012) for _ in range(4)))  # type: ignore[arg-type]

    ds = _make_dataset(rows, rf_daily=[0.00015] * 320)
    res = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds, cost_bps=10.0)

    calm_pre_exp = sum(sum(w) for w in res.weights_history[40:120]) / 80.0
    crisis_exp = sum(sum(w) for w in res.weights_history[135:200]) / 65.0
    recovery_exp = sum(sum(w) for w in res.weights_history[230:320]) / 90.0

    assert calm_pre_exp > 0.95
    assert crisis_exp < 0.72
    assert recovery_exp > crisis_exp + 0.18
    assert recovery_exp > 0.90


def test_contextual_meta_zero_lookahead_and_cash_propagation() -> None:
    """ContextualMetaPortfolio has zero lookahead, conserves simplex, and propagates rf_t."""
    rng = random.Random(303)
    base_rows = [tuple(rng.gauss(0.0005, 0.012) for _ in range(4)) for _ in range(140)]
    pert_rows = list(base_rows)
    for t in range(80, 140):
        pert_rows[t] = (0.09, -0.09, 0.07, -0.08)

    rf_series = [0.00025] * 140
    ds_base = _make_dataset(base_rows, rf_daily=rf_series)
    ds_pert = _make_dataset(pert_rows, rf_daily=rf_series)

    def _build_meta() -> ContextualMetaPortfolio:
        return ContextualMetaPortfolio(
            [
                EqualWeightPortfolio(name="m_ew"),
                OnlineSchurPortfolio(min_obs=10, rebalance_every=10, name="m_schur"),
                OnlineTSMOMPortfolio(min_obs=10, rebalance_every=5, name="m_tsmom"),
                ExponentiatedGradientPortfolio(eta=0.5, name="m_eg"),
            ],
            cost_bps_hint=10.0,
        )

    res_base = run_portfolio_backtest(_build_meta(), ds_base, cost_bps=10.0)
    res_pert = run_portfolio_backtest(_build_meta(), ds_pert, cost_bps=10.0)

    assert res_base.weights_history[:80] == res_pert.weights_history[:80]
    for w in res_base.weights_history:
        assert all(wi >= -1e-12 for wi in w)
        assert sum(w) <= 1.0 + 1e-9


def test_contextual_meta_l2_fallback_on_pure_iid_noise() -> None:
    """Under pure zero-mean i.i.d. noise, stronger L2 regularization shrinks non-bias Theta -> 0."""
    rng = random.Random(555)
    rows = [tuple(rng.gauss(0.0, 0.01) for _ in range(4)) for _ in range(600)]
    ds = _make_dataset(rows)

    meta_default = ContextualMetaPortfolio(
        [_SingleAssetExpert(i, f"e{i}") for i in range(4)],
        cost_bps_hint=0.0,
        l2_reg=2.5,
    )
    meta_heavy = ContextualMetaPortfolio(
        [_SingleAssetExpert(i, f"e{i}") for i in range(4)],
        cost_bps_hint=0.0,
        l2_reg=40.0,
    )

    run_portfolio_backtest(meta_default, ds, cost_bps=0.0)
    run_portfolio_backtest(meta_heavy, ds, cost_bps=0.0)

    nonbias_norm_default = math.sqrt(
        sum(val * val for row in meta_default.theta_matrix for val in row[1:])
    )
    nonbias_norm_heavy = math.sqrt(
        sum(val * val for row in meta_heavy.theta_matrix for val in row[1:])
    )
    assert nonbias_norm_heavy < 0.25 * nonbias_norm_default
    assert max(abs(w - 0.25) for w in meta_heavy.expert_weights) < 0.12


def test_contextual_meta_learns_regime_conditional_rotation() -> None:
    """When Expert 0 wins in calm bull and Expert 1 wins in high-vol stress, Meta tilts cleanly."""
    rng = random.Random(808)
    rows: list[tuple[float, float, float, float]] = []
    # Alternating 100-day calm and 100-day high-vol stress blocks over 1,000 days.
    for block in range(10):
        calm = block % 2 == 0
        for _ in range(100):
            if calm:
                a0 = rng.gauss(0.0020, 0.004)
                a1 = rng.gauss(-0.0003, 0.004)
                a2 = rng.gauss(0.0010, 0.005)
                a3 = rng.gauss(0.0008, 0.005)
            else:
                a0 = rng.gauss(-0.0035, 0.025)
                a1 = rng.gauss(0.0025, 0.006)
                a2 = rng.gauss(-0.0030, 0.025)
                a3 = rng.gauss(-0.0025, 0.024)
            rows.append((a0, a1, a2, a3))

    ds = _make_dataset(rows)
    meta = ContextualMetaPortfolio(
        [_SingleAssetExpert(0, "risk_on"), _SingleAssetExpert(1, "crisis_hedge")],
        cost_bps_hint=0.0,
        learning_rate=0.5,
        l2_reg=2.0,
    )
    res_meta = run_portfolio_backtest(meta, ds, cost_bps=0.0)

    # Compare cumulative wealth over the second half (after learning regimes) vs 50/50 static blend.
    w_meta = 1.0
    w_uniform = 1.0
    for t in range(500, 1000):
        w_meta *= 1.0 + res_meta.net_returns[t]
        r_unif = 0.5 * rows[t][0] + 0.5 * rows[t][1]
        w_uniform *= 1.0 + r_unif

    assert w_meta > w_uniform * 1.10


def test_bocpd_schur_and_contextual_meta_runtime_5012x9() -> None:
    """BOCPDAdaptiveSchurPortfolio and ContextualMetaPortfolio overhead run fast on 5,012x9."""
    rng = random.Random(2026)
    tickers = ("A", "B", "C", "D", "E", "F", "G", "H", "I")
    rows = [tuple(rng.gauss(0.0003, 0.011) for _ in range(9)) for _ in range(5012)]
    ds = _make_dataset(rows, tickers=tickers, rf_daily=[0.0001] * 5012)

    t0 = time.perf_counter()
    res_bocpd = run_portfolio_backtest(BOCPDAdaptiveSchurPortfolio(), ds, cost_bps=10.0)
    dt_bocpd = time.perf_counter() - t0
    assert len(res_bocpd.net_returns) == 5012
    assert dt_bocpd < 1.5

    # Verify ContextualMetaPortfolio's own meta-update overhead stays < 1.0s on 5,012x9.
    t1 = time.perf_counter()
    meta_fast = ContextualMetaPortfolio(
        [_SingleAssetExpert(i, f"e{i}") for i in range(4)],
        cost_bps_hint=10.0,
    )
    res_meta = run_portfolio_backtest(meta_fast, ds, cost_bps=10.0)
    dt_meta = time.perf_counter() - t1
    assert len(res_meta.net_returns) == 5012
    assert dt_meta < 1.0
