"""Institutional microstructure capacity curves across AUM/ADV participation & execution lag.

Evaluates portfolio strategies directly via :func:`run_portfolio_backtest` under a nonlinear
square-root impact + vol-scaled half-spread :class:`CostModel` (never linear repricing),
tracks single-day asset participation ``rho_i * |dw_{t,i}|`` with explicit ``>10% ADV``
liquidity warnings, and estimates breakeven AUM/ADV capacity vs. Equal-Weight and ``SR=0.50``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import PortfolioStrategy
from src.reporting.metrics import (
    BacktestResult,
    CostModel,
    compute_portfolio_metrics,
    run_portfolio_backtest,
)

_MIN_WEALTH = 1e-12

# Representative default strategy subset for fast CLI capacity sweeps (low-to-high turnover).
DEFAULT_CAPACITY_STRATEGIES: tuple[str, ...] = (
    "equal_weight",
    "exponentiated_gradient",
    "composite_lb_ftrl",
    "dynamic_lb_ftrl",
    "vb_ftrl",
    "online_erc",
    "online_schur",
    "fixed_share_adahedge",
    "aci_cvar_eg",
    "ftrl_opg",
)


@dataclass(frozen=True)
class CapacityPoint:
    """Single ``(aum_to_adv, execution_lag)`` point on a strategy's capacity curve."""

    aum_to_adv: float
    execution_lag: int
    cumulative_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    mean_daily_turnover: float
    total_cost_drag: float
    max_asset_participation: float
    liquidity_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "aum_to_adv": self.aum_to_adv,
            "execution_lag": self.execution_lag,
            "cumulative_return": round(self.cumulative_return, 6),
            "cagr": round(self.cagr, 6),
            "annualized_volatility": round(self.annualized_volatility, 6),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 6),
            "mean_daily_turnover": round(self.mean_daily_turnover, 6),
            "total_cost_drag": round(self.total_cost_drag, 6),
            "max_asset_participation": round(self.max_asset_participation, 6),
            "liquidity_warning": self.liquidity_warning,
        }


@dataclass(frozen=True)
class StrategyCapacityCurve:
    """Microstructure capacity profile for a single portfolio strategy."""

    strategy_name: str
    points: tuple[CapacityPoint, ...]
    breakeven_aum_to_adv_vs_ew: float | None
    breakeven_aum_to_adv_sharpe_half: float | None
    any_liquidity_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "breakeven_aum_to_adv_vs_ew": (
                round(self.breakeven_aum_to_adv_vs_ew, 6)
                if self.breakeven_aum_to_adv_vs_ew is not None
                else None
            ),
            "breakeven_aum_to_adv_sharpe_half": (
                round(self.breakeven_aum_to_adv_sharpe_half, 6)
                if self.breakeven_aum_to_adv_sharpe_half is not None
                else None
            ),
            "any_liquidity_warning": self.any_liquidity_warning,
            "points": [pt.to_dict() for pt in self.points],
        }


@dataclass(frozen=True)
class CapacityReport:
    """Full microstructure capacity sweep report for one market universe."""

    dataset_name: str
    base_cost_bps: float
    spread_vol_mult: float
    impact_vol_mult: float
    aum_to_adv_grid: tuple[float, ...]
    execution_lags: tuple[int, ...]
    participation_limit: float
    strategies: tuple[StrategyCapacityCurve, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "base_cost_bps": self.base_cost_bps,
            "spread_vol_mult": self.spread_vol_mult,
            "impact_vol_mult": self.impact_vol_mult,
            "aum_to_adv_grid": list(self.aum_to_adv_grid),
            "execution_lags": list(self.execution_lags),
            "participation_limit": self.participation_limit,
            "strategies": [s.to_dict() for s in self.strategies],
        }


def _max_single_day_asset_participation(
    result: BacktestResult,
    dataset: AlignedStockDataset,
    *,
    aum_to_adv: float,
    adv_ratios_by_ticker: Mapping[str, float] | None = None,
) -> float:
    """Compute ``max_{t >= 1, i} rho_i * |w_{t,i} - w_{t,i}^{drift}|``."""
    n_periods = len(result.weights_history)
    n_assets = len(result.tickers)
    if n_periods < 2 or n_assets == 0:
        return 0.0

    rhos = [
        float(adv_ratios_by_ticker[ticker]) * aum_to_adv
        if adv_ratios_by_ticker is not None and ticker in adv_ratios_by_ticker
        else aum_to_adv
        for ticker in result.tickers
    ]

    max_part = 0.0
    prev_w = result.weights_history[0]
    prev_gross = result.gross_returns[0]
    prev_row = dataset.return_matrix[0]

    for t in range(1, n_periods):
        denom = 1.0 + prev_gross
        if denom > _MIN_WEALTH:
            drifted_w = [
                prev_w[i] * (1.0 + float(prev_row[i])) / denom for i in range(n_assets)
            ]
        else:
            drifted_w = [0.0] * n_assets

        curr_w = result.weights_history[t]
        for i in range(n_assets):
            part = rhos[i] * abs(curr_w[i] - drifted_w[i])
            if part > max_part:
                max_part = part

        prev_w = curr_w
        prev_gross = result.gross_returns[t]
        prev_row = dataset.return_matrix[t]

    return max_part


def _interpolate_breakeven(
    grid: Sequence[float],
    margins: Sequence[float],
) -> float | None:
    """Find first AUM/ADV crossing where ``margin = sr - threshold`` drops below 0.

    Returns:
      - ``0.0`` if already negative at the smallest tested participation ``grid[0]``.
      - Linearly interpolated crossing ``rho*`` if it crosses ``0.0`` inside the grid.
      - ``None`` if margin remains ``>= 0.0`` across the entire tested grid (``> grid[-1]``).
    """
    if not grid or not margins:
        return None
    if margins[0] < 0.0:
        return 0.0
    for idx in range(len(grid) - 1):
        m0 = margins[idx]
        m1 = margins[idx + 1]
        if m0 >= 0.0 and m1 < 0.0:
            denom = m0 - m1
            frac = m0 / denom if denom > 1e-15 else 0.0
            return float(grid[idx]) + frac * (float(grid[idx + 1]) - float(grid[idx]))
    return None


def run_capacity_sweep(
    dataset: AlignedStockDataset,
    strategy_factories: Sequence[tuple[str, Callable[[], PortfolioStrategy]]],
    *,
    dataset_name: str = "custom",
    base_cost_bps: float = 5.0,
    spread_vol_mult: float = 0.25,
    impact_vol_mult: float = 0.5,
    aum_to_adv_grid: Sequence[float] = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10),
    execution_lags: Sequence[int] = (0, 1),
    adv_ratios_by_ticker: Mapping[str, float] | None = None,
    participation_limit: float = 0.10,
) -> CapacityReport:
    """Run an honest nonlinear microstructure capacity sweep over AUM/ADV and execution lag.

    Re-runs :func:`run_portfolio_backtest` directly with a nonlinear :class:`CostModel`
    for every ``(strategy, aum_to_adv, execution_lag)`` combination so square-root market
    impact, causal vol-scaled half-spread, and delayed execution are accounted faithfully.
    """
    if not strategy_factories:
        raise ValueError("strategy_factories must be non-empty.")
    if not aum_to_adv_grid:
        raise ValueError("aum_to_adv_grid must be non-empty.")
    if not execution_lags:
        raise ValueError("execution_lags must be non-empty.")
    if not math.isfinite(participation_limit) or participation_limit <= 0.0:
        raise ValueError(
            f"participation_limit must be finite and > 0, got {participation_limit!r}."
        )

    sorted_grid = tuple(sorted(float(x) for x in aum_to_adv_grid))
    if any(not math.isfinite(x) or x < 0.0 for x in sorted_grid):
        raise ValueError("All aum_to_adv_grid values must be finite and >= 0.")
    sorted_lags = tuple(sorted(int(lag) for lag in execution_lags))
    if any(lag < 0 for lag in sorted_lags):
        raise ValueError("All execution_lags must be >= 0.")

    points_by_key: dict[str, list[CapacityPoint]] = {key: [] for key, _ in strategy_factories}
    base_lag = sorted_lags[0]

    for lag in sorted_lags:
        for rho in sorted_grid:
            scaled_adv = (
                {t: float(mult) * rho for t, mult in adv_ratios_by_ticker.items()}
                if adv_ratios_by_ticker is not None
                else None
            )
            cost_model = CostModel(
                linear_bps=base_cost_bps,
                half_spread_vol_mult=spread_vol_mult,
                impact_vol_mult=impact_vol_mult,
                aum_to_adv=rho,
                adv_ratios_by_ticker=scaled_adv,
            )
            for key, factory in strategy_factories:
                strategy = factory()
                res = run_portfolio_backtest(
                    strategy,
                    dataset,
                    cost_bps=base_cost_bps,
                    cost_model=cost_model,
                    execution_lag=lag,
                )
                metrics = compute_portfolio_metrics(res, dataset=dataset)
                max_part = _max_single_day_asset_participation(
                    res,
                    dataset,
                    aum_to_adv=rho,
                    adv_ratios_by_ticker=adv_ratios_by_ticker,
                )
                points_by_key[key].append(
                    CapacityPoint(
                        aum_to_adv=rho,
                        execution_lag=lag,
                        cumulative_return=metrics.cumulative_return,
                        cagr=metrics.cagr,
                        annualized_volatility=metrics.annualized_volatility,
                        sharpe_ratio=metrics.sharpe_ratio,
                        max_drawdown=metrics.max_drawdown,
                        mean_daily_turnover=metrics.mean_daily_turnover,
                        total_cost_drag=metrics.total_cost_drag,
                        max_asset_participation=max_part,
                        liquidity_warning=max_part > participation_limit,
                    )
                )

    # Extract Equal-Weight baseline Sharpe curve at base_lag for relative breakeven capacity.
    ew_key = next((k for k, _ in strategy_factories if k == "equal_weight"), None)
    ew_sharpes_base: list[float] | None = None
    if ew_key is not None:
        ew_sharpes_base = [
            pt.sharpe_ratio for pt in points_by_key[ew_key] if pt.execution_lag == base_lag
        ]

    curves: list[StrategyCapacityCurve] = []
    for key, _ in strategy_factories:
        pts = tuple(points_by_key[key])
        base_pts = [pt for pt in pts if pt.execution_lag == base_lag]
        sr_base = [pt.sharpe_ratio for pt in base_pts]

        be_half = _interpolate_breakeven(sorted_grid, [sr - 0.50 for sr in sr_base])
        be_ew: float | None = None
        if ew_sharpes_base is not None and key != ew_key:
            be_ew = _interpolate_breakeven(
                sorted_grid,
                [sr - ew_sr for sr, ew_sr in zip(sr_base, ew_sharpes_base, strict=True)],
            )

        curves.append(
            StrategyCapacityCurve(
                strategy_name=key,
                points=pts,
                breakeven_aum_to_adv_vs_ew=be_ew,
                breakeven_aum_to_adv_sharpe_half=be_half,
                any_liquidity_warning=any(pt.liquidity_warning for pt in pts),
            )
        )

    return CapacityReport(
        dataset_name=dataset_name,
        base_cost_bps=base_cost_bps,
        spread_vol_mult=spread_vol_mult,
        impact_vol_mult=impact_vol_mult,
        aum_to_adv_grid=sorted_grid,
        execution_lags=sorted_lags,
        participation_limit=participation_limit,
        strategies=tuple(curves),
    )


def _fmt_breakeven(val: float | None, max_grid: float) -> str:
    if val is None:
        return f">{max_grid * 100.0:.1f}%"
    if val <= 0.0:
        return " <min"
    return f"{val * 100.0:5.2f}%"


def format_capacity_report(report: CapacityReport) -> str:
    """Format a :class:`CapacityReport` into a concise monospace CLI table."""
    lines: list[str] = [
        f"--- Capacity Curve: {report.dataset_name} "
        f"(base={report.base_cost_bps:.1f} bps, spread={report.spread_vol_mult:.2f}, "
        f"impact={report.impact_vol_mult:.2f}, "
        f"warn>{report.participation_limit * 100:.0f}% ADV) ---"
    ]
    grid_hdr = " ".join(f"{rho * 100.0:>6.1f}%" for rho in report.aum_to_adv_grid)
    lag1_hdr = " Lag1@1%" if 1 in report.execution_lags else ""
    lines.append(
        f"{'Strategy':<24} {grid_hdr}{lag1_hdr} {'BE(EW)':>7} {'BE(.5)':>7} {'MaxPart':>8}"
    )
    lines.append("-" * (52 + 8 * len(report.aum_to_adv_grid) + (8 if lag1_hdr else 0)))

    base_lag = report.execution_lags[0]
    max_grid = report.aum_to_adv_grid[-1]

    for curve in report.strategies:
        base_pts = [pt for pt in curve.points if pt.execution_lag == base_lag]
        sr_cells = " ".join(f"{pt.sharpe_ratio:7.2f}" for pt in base_pts)
        lag1_cell = ""
        if 1 in report.execution_lags:
            lag1_pts = [pt for pt in curve.points if pt.execution_lag == 1]
            # Pick point closest to 1% AUM/ADV for concise lag comparison.
            pt_1 = min(lag1_pts, key=lambda p: abs(p.aum_to_adv - 0.01))
            lag1_cell = f" {pt_1.sharpe_ratio:7.2f}"
        max_part = max(pt.max_asset_participation for pt in curve.points)
        flag = "!" if curve.any_liquidity_warning else " "
        be_ew_str = (
            "   base"
            if curve.strategy_name == "equal_weight"
            else _fmt_breakeven(curve.breakeven_aum_to_adv_vs_ew, max_grid)
        )
        be_half_str = _fmt_breakeven(curve.breakeven_aum_to_adv_sharpe_half, max_grid)
        lines.append(
            f"{curve.strategy_name:<24} {sr_cells}{lag1_cell} "
            f"{be_ew_str:>7} {be_half_str:>7} {max_part * 100.0:6.2f}%{flag}"
        )
    lines.append("")
    return "\n".join(lines)
