"""Tests for PR 1: causal RF yield propagation, CostModel, execution_lag, and cash asset."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

import pytest

from src.cli import main as cli_main
from src.data.json_functions import AlignedStockDataset
from src.model.modern_ops import AdaHedgeMetaPortfolio
from src.model.overlays import AdaptiveConformalRiskPortfolio, TurnoverRegularizedPortfolio
from src.model.portfolio_oco import (
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    PortfolioStrategy,
    RiskManagedPortfolio,
)
from src.reporting.export_web_data import _reprice_backtest_result
from src.reporting.metrics import CostModel, run_portfolio_backtest


def _make_synthetic_dataset(
    returns_rows: Sequence[Sequence[float]],
    *,
    tickers: Sequence[str] = ("AAA", "BBB", "CCC"),
    risk_free_returns: Sequence[float] | None = None,
) -> AlignedStockDataset:
    n_periods = len(returns_rows)
    price_dates = tuple(f"2022-01-{idx + 1:02d}" for idx in range(n_periods + 1))
    dates = price_dates[1:]

    prices: dict[str, tuple[float, ...]] = {}
    returns: dict[str, tuple[float, ...]] = {}
    for a_idx, ticker in enumerate(tickers):
        r_series = tuple(float(row[a_idx]) for row in returns_rows)
        p_list = [100.0]
        for r in r_series:
            p_list.append(p_list[-1] * (1.0 + r))
        prices[ticker] = tuple(p_list)
        returns[ticker] = r_series

    matrix = tuple(tuple(float(v) for v in row) for row in returns_rows)
    rf_tuple = tuple(float(v) for v in risk_free_returns) if risk_free_returns is not None else None
    return AlignedStockDataset(
        tickers=tuple(tickers),
        price_dates=price_dates,
        dates=dates,
        prices=prices,
        returns=returns,
        return_matrix=matrix,
        anomalies=(),
        uses_adjusted_close={t: True for t in tickers},
        risk_free_returns=rf_tuple,
    )


class _AllCashStrategy:
    """Deterministic test helper that holds 100% cash every day."""

    def __init__(self, name: str = "all_cash") -> None:
        self._name = name
        self._n_assets = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        self._n_assets = n_assets

    def select_weights(self) -> list[float]:
        return [0.0] * self._n_assets

    def update(self, asset_returns: Sequence[float]) -> None:
        _ = asset_returns


class _DeterministicFlipStrategy:
    """Test helper that switches weights based strictly on step count after Day 0."""

    def __init__(self, name: str = "flip_strat") -> None:
        self._name = name
        self._n_assets = 0
        self._step = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        self._n_assets = n_assets
        self._step = 0

    def select_weights(self) -> list[float]:
        if self._step == 0:
            return [1.0 / float(self._n_assets)] * self._n_assets
        active = (self._step - 1) % self._n_assets
        return [1.0 if idx == active else 0.0 for idx in range(self._n_assets)]

    def update(self, asset_returns: Sequence[float]) -> None:
        _ = asset_returns
        self._step += 1


# ---------------------------------------------------------------------------
# Issue #30: Causal risk-free yield propagation to wrappers & meta-allocators
# ---------------------------------------------------------------------------


def test_causal_rf_propagation_has_zero_lookahead() -> None:
    """Mutating future returns and RF yields must leave past weights bit-for-bit identical."""
    rows_base = [
        (0.015 * math.sin(0.3 * t), -0.02 * math.cos(0.2 * t), 0.01 * math.sin(0.5 * t))
        for t in range(80)
    ]
    rf_base = [0.0002 + 0.00005 * (t % 5) for t in range(80)]
    split = 45

    rows_perturbed = list(rows_base)
    rf_perturbed = list(rf_base)
    for t in range(split, 80):
        rows_perturbed[t] = (-0.25, 0.30, -0.18)
        rf_perturbed[t] = 0.0025

    ds_base = _make_synthetic_dataset(rows_base, risk_free_returns=rf_base)
    ds_pert = _make_synthetic_dataset(rows_perturbed, risk_free_returns=rf_perturbed)

    factories: list[Callable[[], PortfolioStrategy]] = [
        lambda: RiskManagedPortfolio(
            ExponentiatedGradientPortfolio(eta=0.5),
            target_annual_vol=0.10,
            max_drawdown=0.08,
            cost_bps_hint=10.0,
        ),
        lambda: AdaptiveConformalRiskPortfolio(
            ExponentiatedGradientPortfolio(eta=0.5),
            cal_window=30,
            min_cal_observations=20,
            var_budget=0.012,
            risk_measure="cvar",
        ),
        lambda: TurnoverRegularizedPortfolio(
            RiskManagedPortfolio(ExponentiatedGradientPortfolio(eta=0.5), target_annual_vol=0.10),
            turnover_penalty=0.05,
            mode="l1_kl",
        ),
        lambda: AdaHedgeMetaPortfolio(
            [
                ExponentiatedGradientPortfolio(eta=0.5),
                AdaptiveConformalRiskPortfolio(
                    ExponentiatedGradientPortfolio(eta=0.5),
                    cal_window=30,
                    min_cal_observations=20,
                    var_budget=0.012,
                ),
                RiskManagedPortfolio(
                    EqualWeightPortfolio(),
                    target_annual_vol=0.10,
                    cost_bps_hint=10.0,
                ),
            ],
            cost_bps_hint=10.0,
            share_alpha=0.01,
        ),
    ]

    for make_strat in factories:
        res_base = run_portfolio_backtest(make_strat(), ds_base, cost_bps=10.0)
        res_pert = run_portfolio_backtest(make_strat(), ds_pert, cost_bps=10.0)
        assert res_base.weights_history[: split + 1] == res_pert.weights_history[: split + 1]
        assert res_base.cash_weights[: split + 1] == res_pert.cash_weights[: split + 1]


def test_risk_managed_internal_wealth_matches_high_rf_backtest() -> None:
    """RiskManagedPortfolio's internal net wealth must match run_portfolio_backtest under 5% RF."""
    # Positively correlated high-vol assets so vol targeting shifts >75% into the T-bill sleeve.
    rows = [(0.04 if t % 2 == 0 else -0.038, 0.035 if t % 2 == 0 else -0.034) for t in range(40)]
    rf_daily = (1.05 ** (1.0 / 252.0)) - 1.0
    ds = _make_synthetic_dataset(
        rows,
        tickers=("EQ1", "EQ2"),
        risk_free_returns=[rf_daily] * len(rows),
    )

    strat = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=0.6,
        target_annual_vol=0.10,
        max_drawdown=0.15,
        cost_bps_hint=10.0,
    )
    res = run_portfolio_backtest(strat, ds, cost_bps=10.0)
    assert any(cw > 0.5 for cw in res.cash_weights)
    assert math.isclose(strat._wealth, 1.0 + res.cumulative_net_returns[-1], rel_tol=1e-10)


def test_adahedge_child_scoring_matches_high_rf_cash_yield() -> None:
    """AdaHedgeMetaPortfolio must score a cash-holding child expert with realized rf_t."""
    rows = [(-0.005, -0.004) for _ in range(25)]
    rf_series = [0.0002 + 0.00001 * (t % 3) for t in range(25)]
    ds = _make_synthetic_dataset(rows, tickers=("A", "B"), risk_free_returns=rf_series)

    meta = AdaHedgeMetaPortfolio(
        [_AllCashStrategy("cash_child"), EqualWeightPortfolio(name="ew_child")],
        cost_bps_hint=10.0,
        share_alpha=0.0,
    )
    run_portfolio_backtest(meta, ds, cost_bps=10.0)

    expected_cash_cum_loss = sum(-math.log(1.0 + rf) for rf in rf_series)
    assert math.isclose(meta._cum_losses[0], expected_cash_cum_loss, rel_tol=1e-12, abs_tol=1e-12)
    assert meta.expert_weights[0] > 0.99


def test_rf_hook_resets_cleanly_for_legacy_datasets() -> None:
    """Running on a high-RF dataset must not leak active RF into a subsequent legacy run."""
    rows = [(0.03 if t % 2 == 0 else -0.025, 0.01) for t in range(25)]
    ds_rf = _make_synthetic_dataset(rows, tickers=("A", "B"), risk_free_returns=[0.001] * 25)
    ds_legacy = _make_synthetic_dataset(rows, tickers=("A", "B"), risk_free_returns=None)

    strat = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        target_annual_vol=0.10,
        cash_daily_return=0.0,
        cost_bps_hint=5.0,
    )
    res_legacy_before = run_portfolio_backtest(strat, ds_legacy, cost_bps=5.0)
    run_portfolio_backtest(strat, ds_rf, cost_bps=5.0)
    res_legacy_after = run_portfolio_backtest(strat, ds_legacy, cost_bps=5.0)
    assert res_legacy_before == res_legacy_after


# ---------------------------------------------------------------------------
# Issue #31: CostModel, execution_lag, _reprice guard, and with_cash_asset()
# ---------------------------------------------------------------------------


def test_cost_model_linear_reduction_and_day0_zero_cost() -> None:
    """CostModel with zero nonlinear multipliers must match linear cost_bps bit-for-bit."""
    rows = [
        (0.02 * math.sin(t), -0.015 * math.cos(t), 0.01 * math.sin(0.5 * t))
        for t in range(35)
    ]
    ds = _make_synthetic_dataset(rows)

    res_bps = run_portfolio_backtest(_DeterministicFlipStrategy(), ds, cost_bps=15.0)
    res_lin_model = run_portfolio_backtest(
        _DeterministicFlipStrategy(),
        ds,
        cost_model=CostModel(linear_bps=15.0),
    )
    assert res_bps == res_lin_model
    assert res_lin_model.is_linear_cost is True

    # Nonlinear microstructure model preserves Day-0 zero-cost and strictly adds cost on rebalances.
    micro = CostModel(
        linear_bps=15.0,
        half_spread_vol_mult=0.10,
        impact_vol_mult=0.25,
        aum_to_adv=0.02,
        vol_span=10,
    )
    res_micro = run_portfolio_backtest(_DeterministicFlipStrategy(), ds, cost_model=micro)
    assert res_micro.is_linear_cost is False
    assert res_micro.transaction_costs[0] == 0.0
    assert all(0.0 <= c < 0.99 for c in res_micro.transaction_costs)
    assert sum(res_micro.transaction_costs) > sum(res_bps.transaction_costs)
    assert res_micro.cumulative_net_returns[-1] < res_bps.cumulative_net_returns[-1]


def test_cost_model_strict_causality_and_adv_monotonicity() -> None:
    """Causal EWMA volatility in CostModel must not leak future returns and must scale with ADV."""
    rows_base = [(0.02 if t % 2 == 0 else -0.018, 0.005, -0.004) for t in range(30)]
    rows_pert = list(rows_base)
    split = 15
    for t in range(split, 30):
        rows_pert[t] = (0.35, -0.30, 0.25)

    ds_base = _make_synthetic_dataset(rows_base)
    ds_pert = _make_synthetic_dataset(rows_pert)
    model_lo = CostModel(
        linear_bps=5.0,
        half_spread_vol_mult=0.10,
        impact_vol_mult=0.20,
        aum_to_adv=0.01,
        vol_span=10,
    )
    model_hi = CostModel(
        linear_bps=5.0,
        half_spread_vol_mult=0.10,
        impact_vol_mult=0.20,
        aum_to_adv=0.01,
        adv_ratios_by_ticker={"AAA": 0.16},
        vol_span=10,
    )

    res_base = run_portfolio_backtest(_DeterministicFlipStrategy(), ds_base, cost_model=model_lo)
    res_pert = run_portfolio_backtest(_DeterministicFlipStrategy(), ds_pert, cost_model=model_lo)
    assert res_base.transaction_costs[: split + 1] == res_pert.transaction_costs[: split + 1]
    assert res_base.net_returns[:split] == res_pert.net_returns[:split]

    res_hi = run_portfolio_backtest(_DeterministicFlipStrategy(), ds_base, cost_model=model_hi)
    assert sum(res_hi.transaction_costs) > sum(res_base.transaction_costs)


def test_cost_model_validation_and_reprice_guard() -> None:
    """Conflicting linear rates and repricing nonlinear results must fail loudly."""
    rows = [(0.01, -0.01), (0.02, -0.01), (-0.01, 0.02)]
    ds = _make_synthetic_dataset(rows, tickers=("A", "B"))

    with pytest.raises(ValueError, match="Conflicting linear cost rates"):
        run_portfolio_backtest(
            EqualWeightPortfolio(),
            ds,
            cost_bps=10.0,
            cost_model=CostModel(linear_bps=25.0),
        )

    with pytest.raises(ValueError, match="vol_span"):
        CostModel(vol_span=1)

    res_nl = run_portfolio_backtest(
        _DeterministicFlipStrategy(),
        ds,
        cost_model=CostModel(linear_bps=5.0, half_spread_vol_mult=0.1),
    )
    with pytest.raises(ValueError, match="nonlinear CostModel"):
        _reprice_backtest_result(res_nl, 25.0)


def test_execution_lag_alignment_delay_and_zero_day0_entry_penalty() -> None:
    """execution_lag=k delays signals by k days while holding deterministic Day-0 prior."""
    rows = [(0.0, 0.0, 0.0) for _ in range(8)]
    ds = _make_synthetic_dataset(rows)

    res_lag0 = run_portfolio_backtest(_DeterministicFlipStrategy(), ds, cost_bps=10.0)
    res_lag1 = run_portfolio_backtest(
        _DeterministicFlipStrategy(), ds, cost_bps=10.0, execution_lag=1
    )
    res_lag2 = run_portfolio_backtest(
        _DeterministicFlipStrategy(), ds, cost_bps=10.0, execution_lag=2
    )

    assert len(res_lag1.dates) == ds.n_periods
    assert res_lag1.execution_lag == 1
    assert res_lag1.turnovers[0] == 0.0
    # Holding Day-0 prior at t=1 on flat returns incurs zero artificial entry turnover.
    assert res_lag1.turnovers[1] == 0.0
    assert res_lag1.weights_history[0] == res_lag0.weights_history[0]
    assert res_lag1.weights_history[1] == res_lag0.weights_history[0]
    assert res_lag1.weights_history[2:] == res_lag0.weights_history[1:-1]

    assert res_lag2.weights_history[0] == res_lag0.weights_history[0]
    assert res_lag2.weights_history[1] == res_lag0.weights_history[0]
    assert res_lag2.weights_history[2] == res_lag0.weights_history[0]
    assert res_lag2.weights_history[3:] == res_lag0.weights_history[1:-2]

    repriced = _reprice_backtest_result(res_lag1, 25.0)
    assert repriced.execution_lag == 1


def test_with_cash_asset_appends_tbill_and_guards_missing_rf() -> None:
    """with_cash_asset() appends compounded TBILL_3M when RF exists and raises otherwise."""
    rows = [(0.02, -0.01), (-0.01, 0.03), (0.01, 0.01)]
    rf = [0.0002, 0.0002, 0.0003]
    ds_no_rf = _make_synthetic_dataset(rows, tickers=("SPY", "TLT"), risk_free_returns=None)
    with pytest.raises(ValueError, match="no risk_free_returns"):
        ds_no_rf.with_cash_asset()

    ds_rf = _make_synthetic_dataset(rows, tickers=("SPY", "TLT"), risk_free_returns=rf)
    ds_cash = ds_rf.with_cash_asset()
    assert ds_cash.tickers == ("SPY", "TLT", "TBILL_3M")
    assert ds_cash.n_assets == 3
    assert ds_cash.returns["TBILL_3M"] == tuple(rf)
    assert ds_cash.risk_free_returns == tuple(rf)
    assert len(ds_cash.prices["TBILL_3M"]) == len(ds_rf.price_dates)
    assert math.isclose(
        ds_cash.prices["TBILL_3M"][-1],
        (1.0 + rf[0]) * (1.0 + rf[1]) * (1.0 + rf[2]),
        rel_tol=1e-12,
    )
    assert ds_cash.return_matrix[0] == (0.02, -0.01, 0.0002)

    with pytest.raises(ValueError, match="already exists"):
        ds_cash.with_cash_asset("TBILL_3M")


def test_cli_microstructure_and_execution_lag_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI accepts microstructure and execution-lag flags and emits metadata in JSON mode."""
    rc = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--spread-vol-mult",
            "0.05",
            "--impact-vol-mult",
            "0.10",
            "--aum-to-adv",
            "0.02",
            "--execution-lag",
            "1",
            "--max-entries",
            "60",
            "--mc-trials",
            "20",
            "--no-write",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execution_lag"] == 1
    assert payload["include_cash_asset"] is False
    assert payload["cost_model"]["half_spread_vol_mult"] == 0.05
    assert payload["cost_model"]["impact_vol_mult"] == 0.10
    assert payload["cost_model"]["aum_to_adv"] == 0.02
    assert payload["datasets"]["increasing"]["execution_lag"] == 1
