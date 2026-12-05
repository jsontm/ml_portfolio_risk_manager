"""Tests for strictly causal multi-horizon OnlineTSMOMPortfolio (src/model/signals.py)."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import EqualWeightPortfolio
from src.model.signals import OnlineTSMOMPortfolio
from src.reporting.export_web_data import _reprice_backtest_result
from src.reporting.main_report import load_named_dataset
from src.reporting.metrics import compute_portfolio_metrics, run_portfolio_backtest


def _make_dataset(
    rows: Sequence[tuple[float, ...]],
    *,
    tickers: tuple[str, ...] | None = None,
    rf_daily: tuple[float, ...] | None = None,
) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(rows[0])
    names = tickers or tuple(f"A{i}" for i in range(n_assets))
    prices: dict[str, list[float]] = {t: [100.0] for t in names}
    for row in rows:
        for j, t in enumerate(names):
            prices[t].append(prices[t][-1] * (1.0 + row[j]))
    price_dates = tuple(
        f"{2020 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    return AlignedStockDataset(
        tickers=names,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={t: tuple(v) for t, v in prices.items()},
        returns={t: tuple(rows[i][j] for i in range(n_periods)) for j, t in enumerate(names)},
        return_matrix=tuple(rows),
        uses_adjusted_close={t: True for t in names},
        anomalies=(),
        risk_free_returns=rf_daily,
    )


def _pearson_corr(xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    n = len(xs)
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else 0.0


def test_tsmom_validation_errors() -> None:
    with pytest.raises(ValueError, match="horizons"):
        OnlineTSMOMPortfolio(horizons=())
    with pytest.raises(ValueError, match="horizons"):
        OnlineTSMOMPortfolio(horizons=(1, 21))
    with pytest.raises(ValueError, match="vol_half_life"):
        OnlineTSMOMPortfolio(vol_half_life=0.0)
    with pytest.raises(ValueError, match="target_annual_vol"):
        OnlineTSMOMPortfolio(target_annual_vol=-0.1)
    with pytest.raises(ValueError, match="signal_scale"):
        OnlineTSMOMPortfolio(signal_scale=0.0)
    with pytest.raises(ValueError, match="trade_smoothing"):
        OnlineTSMOMPortfolio(trade_smoothing=1.5)
    with pytest.raises(ValueError, match="max_weight"):
        OnlineTSMOMPortfolio(max_weight=0.0)
    with pytest.raises(ValueError, match="Strategy not initialized"):
        OnlineTSMOMPortfolio().select_weights()


def test_tsmom_zero_lookahead_and_exact_cash_conservation() -> None:
    rng = random.Random(101)
    n_periods = 160
    rows = [
        (
            0.001 + rng.gauss(0.0, 0.012),
            -0.0005 + rng.gauss(0.0, 0.015),
            0.0004 + rng.gauss(0.0, 0.006),
            0.0002 + rng.gauss(0.0, 0.010),
        )
        for _ in range(n_periods)
    ]
    rf = tuple(0.00015 if t < 80 else 0.00020 for t in range(n_periods))

    split = 90
    rows_pert = list(rows)
    rf_pert = list(rf)
    for t in range(split, n_periods):
        rows_pert[t] = (-0.18, 0.22, -0.12, 0.15)
        rf_pert[t] = 0.001

    ds_base = _make_dataset(rows, rf_daily=rf)
    ds_pert = _make_dataset(rows_pert, rf_daily=tuple(rf_pert))

    res_base = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds_base, cost_bps=10.0)
    res_pert = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds_pert, cost_bps=10.0)

    # Strict causality: perturbing returns and RF from split onward cannot alter weights[0..split].
    assert res_base.weights_history[: split + 1] == res_pert.weights_history[: split + 1]
    assert res_base.cash_weights[: split + 1] == res_pert.cash_weights[: split + 1]
    # After split, strategy must adapt to the regime shock.
    assert res_base.weights_history[-1] != res_pert.weights_history[-1]

    # Exact simplex + cash-residual conservation on every day (including off-rebalance drift).
    for w_row, c_w in zip(res_base.weights_history, res_base.cash_weights, strict=True):
        assert all(0.0 <= w <= 1.0 + 1e-12 for w in w_row)
        assert 0.0 <= c_w <= 1.0 + 1e-12
        assert sum(w_row) + c_w == pytest.approx(1.0, abs=1e-12)

    # Under exact daily rebalancing (no drift), per-asset max_weight cap holds strictly every day.
    res_capped = run_portfolio_backtest(
        OnlineTSMOMPortfolio(rebalance_every=1, trade_smoothing=1.0, max_weight=0.35),
        ds_base,
        cost_bps=0.0,
    )
    for w_row, c_w in zip(res_capped.weights_history, res_capped.cash_weights, strict=True):
        assert all(0.0 <= w <= 0.35 + 1e-12 for w in w_row)
        assert sum(w_row) + c_w == pytest.approx(1.0, abs=1e-12)


def test_tsmom_available_horizon_warmup_uptrend_vs_bear_cash_rotation_and_rf_hurdle() -> None:
    rng = random.Random(7)
    # 120d steady bull uptrend followed by 120d broad bear drawdown across 4 assets.
    bull_rows = [
        tuple(0.004 + rng.gauss(0.0, 0.004) for _ in range(4)) for _ in range(120)
    ]
    bear_rows = [
        tuple(-0.005 + rng.gauss(0.0, 0.005) for _ in range(4)) for _ in range(120)
    ]
    ds = _make_dataset(bull_rows + bear_rows)

    res = run_portfolio_backtest(
        OnlineTSMOMPortfolio(min_obs=21, rebalance_every=5, trade_smoothing=0.5),
        ds,
        cost_bps=0.0,
    )
    # Active immediately after min_obs=21 (available-horizon warmup), well before 252d.
    assert res.weights_history[25] != (0.25, 0.25, 0.25, 0.25)

    # Strong deployment during sustained uptrend (days 60..119).
    bull_invested = sum(1.0 - res.cash_weights[t] for t in range(60, 120)) / 60.0
    assert bull_invested >= 0.70

    # Rotates decisively into cash during sustained bear drawdown (days 180..239).
    bear_cash = sum(res.cash_weights[t] for t in range(180, 240)) / 60.0
    assert bear_cash >= 0.85

    # Higher T-bill hurdle reduces risky deployment on marginally positive (+3%/yr) assets.
    mild_rows = [
        tuple(0.00012 + rng.gauss(0.0, 0.004) for _ in range(4)) for _ in range(120)
    ]
    ds_low_rf = _make_dataset(mild_rows, rf_daily=(0.0,) * 120)
    ds_high_rf = _make_dataset(mild_rows, rf_daily=(0.00035,) * 120)  # ~9.2% ann T-bill
    res_low = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds_low_rf, cost_bps=0.0)
    res_high = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds_high_rf, cost_bps=0.0)
    assert sum(res_high.cash_weights[40:]) > sum(res_low.cash_weights[40:])


def test_tsmom_cost_agnostic_repricing_and_20y_orthogonality_gate() -> None:
    ds = load_named_dataset("modern_regimes")

    t0 = time.perf_counter()
    res_0 = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds, cost_bps=0.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"OnlineTSMOMPortfolio took {elapsed:.3f}s on 20y modern_regimes"

    res_50 = run_portfolio_backtest(OnlineTSMOMPortfolio(), ds, cost_bps=50.0)
    repriced = _reprice_backtest_result(res_0, 50.0)
    assert repriced.net_returns == pytest.approx(res_50.net_returns, abs=1e-13)

    res_10 = _reprice_backtest_result(res_0, 10.0)
    ew_10 = run_portfolio_backtest(EqualWeightPortfolio(), ds, cost_bps=10.0)
    m_ts = compute_portfolio_metrics(res_10, dataset=ds, equal_weight_result=ew_10)
    m_ew = compute_portfolio_metrics(ew_10, dataset=ds, equal_weight_result=ew_10)

    rho_ew = _pearson_corr(res_10.net_returns, ew_10.net_returns)
    assert rho_ew < 0.65, f"Expected orthogonal rho(EW) < 0.65, got {rho_ew:.3f}"
    assert m_ts.mean_daily_turnover < 0.012, f"Turnover {m_ts.mean_daily_turnover:.4f} >= 1.2%"
    assert m_ts.max_drawdown < 0.20, f"MaxDD {m_ts.max_drawdown:.3f} >= 20%"
    assert m_ts.max_drawdown < 0.55 * m_ew.max_drawdown
