"""Single-pass Selection-Cutoff Embargo Walk-Forward Cross-Validation (pure stdlib).

Addresses the stateful-CSCV limitation for online portfolio learners by evaluating
candidate strategies in a single strictly causal pass over ``[0, T)``, then running
contiguous out-of-sample (OOS) model selection with an explicit temporal embargo:

  1. For each OOS fold ``k`` covering ``[T_k, T_{k+1})``, candidate selection metrics
     (excess Sharpe, Calmar, or cumulative net return) are computed strictly on the
     embargoed training window ``[T_train_start, T_k - embargo_days)``.
  2. The selected top-1 strategy (or equal-weight blend of top-``m`` strategies) is
     deployed across ``[T_k, T_{k+1})`` using its causal daily target weights.
  3. The contiguous stitched OOS portfolio is repriced day-by-day with exact drifted
     one-way turnover and transaction costs (supporting both linear ``cost_bps`` and
     nonlinear :class:`CostModel`), paying full real switching costs whenever the
     selected winner changes across a fold boundary.
"""

from __future__ import annotations

import math
import operator
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import PortfolioStrategy
from src.reporting.metrics import (
    _MIN_WEALTH,
    BacktestResult,
    CostModel,
    PortfolioMetrics,
    compute_portfolio_metrics,
    run_portfolio_backtest,
)

SelectionMetric = Literal["sharpe", "calmar", "return"]
WindowMode = Literal["expanding", "rolling"]


@dataclass(frozen=True)
class WalkForwardFold:
    """Audit record for one contiguous embargoed out-of-sample walk-forward fold."""

    fold_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_start_date: str
    train_end_date: str
    test_start_date: str
    test_end_date: str
    selected_strategies: tuple[str, ...]
    is_score: float
    is_sharpe: float
    oos_return: float
    oos_sharpe: float
    oos_max_drawdown: float
    switched_from_prev: bool
    boundary_turnover: float
    boundary_switch_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_index": self.fold_index,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "train_start_date": self.train_start_date,
            "train_end_date": self.train_end_date,
            "test_start_date": self.test_start_date,
            "test_end_date": self.test_end_date,
            "selected_strategies": list(self.selected_strategies),
            "is_score": self.is_score,
            "is_sharpe": self.is_sharpe,
            "oos_return": self.oos_return,
            "oos_sharpe": self.oos_sharpe,
            "oos_max_drawdown": self.oos_max_drawdown,
            "switched_from_prev": self.switched_from_prev,
            "boundary_turnover": self.boundary_turnover,
            "boundary_switch_cost": self.boundary_switch_cost,
        }


@dataclass(frozen=True)
class WalkForwardResult:
    """Complete audit report from single-pass embargoed walk-forward cross-validation."""

    dataset_name: str
    selection_metric: SelectionMetric
    window_mode: WindowMode
    min_train_days: int
    test_days: int
    embargo_days: int
    top_m: int
    n_candidates: int
    n_folds: int
    n_oos_periods: int
    oos_start_date: str
    oos_end_date: str
    cost_bps: float
    stitched_result: BacktestResult
    oos_metrics: PortfolioMetrics
    ew_oos_metrics: PortfolioMetrics
    mean_is_sharpe: float
    mean_fold_oos_sharpe: float
    sharpe_degradation_ratio: float | None
    n_switches: int
    total_switch_turnover: float
    total_switch_cost_bps: float
    switching_cost_drag: float
    winner_frequency: tuple[tuple[str, int], ...]
    folds: tuple[WalkForwardFold, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "selection_metric": self.selection_metric,
            "window_mode": self.window_mode,
            "min_train_days": self.min_train_days,
            "test_days": self.test_days,
            "embargo_days": self.embargo_days,
            "top_m": self.top_m,
            "n_candidates": self.n_candidates,
            "n_folds": self.n_folds,
            "n_oos_periods": self.n_oos_periods,
            "oos_start_date": self.oos_start_date,
            "oos_end_date": self.oos_end_date,
            "cost_bps": self.cost_bps,
            "oos_metrics": self.oos_metrics.to_dict(),
            "ew_oos_metrics": self.ew_oos_metrics.to_dict(),
            "mean_is_sharpe": self.mean_is_sharpe,
            "mean_fold_oos_sharpe": self.mean_fold_oos_sharpe,
            "sharpe_degradation_ratio": self.sharpe_degradation_ratio,
            "n_switches": self.n_switches,
            "total_switch_turnover": self.total_switch_turnover,
            "total_switch_cost_bps": self.total_switch_cost_bps,
            "switching_cost_drag": self.switching_cost_drag,
            "winner_frequency": [
                {"strategy": name, "folds": count} for name, count in self.winner_frequency
            ],
            "folds": [f.to_dict() for f in self.folds],
        }


def resolve_default_walk_forward_schedule(n_periods: int) -> tuple[int, int, int]:
    """Return horizon-appropriate default ``(min_train_days, test_days, embargo_days)``.

    Uses 2-year train / 1-year test / 1-month embargo ``(504, 252, 21)`` on multi-decade
    histories (``>= 2,000`` days, yielding ~17-18 annual OOS folds) and 1-year train /
    semi-annual test / 1-month embargo ``(252, 126, 21)`` on 3-5 year histories (~5 folds).
    """
    if n_periods >= 2000:
        return (504, 252, 21)
    return (252, 126, 21)


def _window_stats(
    net_returns: Sequence[float],
    rf_returns: Sequence[float] | None,
    start: int,
    end: int,
    trading_days: int = 252,
) -> tuple[float, float, float, float]:
    """Compute ``(cum_ret, excess_sharpe, max_drawdown, calmar)`` over ``[start, end)``."""
    n = end - start
    if n < 2:
        return (0.0, 0.0, 0.0, 0.0)

    wealth = 1.0
    peak = 1.0
    max_dd = 0.0
    sum_ex = 0.0
    ex_vals: list[float] = []
    for t in range(start, end):
        r = net_returns[t]
        rf = rf_returns[t] if rf_returns is not None else 0.0
        wealth = max(_MIN_WEALTH, wealth * (1.0 + r))
        if wealth > peak:
            peak = wealth
        dd = 1.0 - wealth / peak
        if dd > max_dd:
            max_dd = dd
        ex = r - rf
        sum_ex += ex
        ex_vals.append(ex)

    cum_ret = wealth - 1.0
    mean_ex = sum_ex / float(n)
    var_ex = sum((x - mean_ex) ** 2 for x in ex_vals) / float(n - 1)
    sharpe = (
        (mean_ex / math.sqrt(var_ex)) * math.sqrt(float(trading_days))
        if var_ex > 1e-24
        else 0.0
    )

    years = float(n) / float(trading_days)
    cagr = (wealth ** (1.0 / years)) - 1.0 if years > 0.0 else 0.0
    if max_dd > 1e-12:
        calmar = cagr / max_dd
    elif cagr > 0.0:
        calmar = cagr * 1e6
    else:
        calmar = 0.0

    return (cum_ret, sharpe, max_dd, calmar)


def _score_from_stats(
    metric: SelectionMetric,
    cum_ret: float,
    sharpe: float,
    calmar: float,
) -> float:
    if metric == "sharpe":
        return sharpe
    if metric == "calmar":
        return calmar
    return cum_ret


def _slice_dataset_oos(dataset: AlignedStockDataset, oos_start: int) -> AlignedStockDataset:
    """Create a calendar-aligned OOS slice of ``dataset`` starting at ``oos_start``."""
    tickers = dataset.tickers
    oos_dates = dataset.dates[oos_start:]
    oos_price_dates = dataset.price_dates[oos_start:]
    oos_prices = {tk: dataset.prices[tk][oos_start:] for tk in tickers}
    oos_returns = {tk: dataset.returns[tk][oos_start:] for tk in tickers}
    oos_matrix = dataset.return_matrix[oos_start:]
    oos_rf = (
        dataset.risk_free_returns[oos_start:]
        if dataset.risk_free_returns is not None
        else None
    )
    return AlignedStockDataset(
        tickers=tickers,
        dates=oos_dates,
        price_dates=oos_price_dates,
        prices=oos_prices,
        returns=oos_returns,
        return_matrix=oos_matrix,
        uses_adjusted_close=dict(dataset.uses_adjusted_close),
        anomalies=(),
        risk_free_returns=oos_rf,
    )


def _reprice_weights_over_oos(
    *,
    strategy_name: str,
    dataset: AlignedStockDataset,
    oos_start: int,
    daily_weights: Sequence[tuple[float, ...]],
    active_cost: CostModel,
) -> tuple[BacktestResult, list[float]]:
    """Reprice daily target weights over ``[oos_start, T)`` with exact drifted turnover."""
    n_periods = dataset.n_periods
    n_assets = dataset.n_assets
    n_oos = n_periods - oos_start
    if len(daily_weights) != n_oos:
        raise ValueError(
            f"Expected {n_oos} OOS weight vectors, got {len(daily_weights)}."
        )

    cost_rate = active_cost.linear_bps / 10_000.0
    is_linear_cost = active_cost.is_linear_only
    rf_series = dataset.risk_free_returns

    # Warm up causal EWMA volatility state through [0, oos_start) for nonlinear CostModel parity.
    ewma_alpha = 2.0 / float(active_cost.vol_span + 1)
    ewma_asset_var: list[float] | None = None
    adv_lookup = (
        {k.strip().upper(): float(v) for k, v in active_cost.adv_ratios_by_ticker.items()}
        if active_cost.adv_ratios_by_ticker is not None
        else {}
    )
    sqrt_adv_ratios = [
        math.sqrt(adv_lookup.get(ticker.upper(), active_cost.aum_to_adv))
        for ticker in dataset.tickers
    ]
    if not is_linear_cost:
        one_minus_a = 1.0 - ewma_alpha
        for t in range(oos_start):
            row_pre = dataset.return_matrix[t]
            if ewma_asset_var is None:
                ewma_asset_var = [float(r) * float(r) for r in row_pre]
            else:
                ewma_asset_var = [
                    one_minus_a * v + ewma_alpha * (float(r) * float(r))
                    for v, r in zip(ewma_asset_var, row_pre, strict=True)
                ]

    weights_hist: list[tuple[float, ...]] = []
    cash_hist: list[float] = []
    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []
    tx_costs: list[float] = []
    cum_gross: list[float] = []
    cum_net: list[float] = []
    chosen_assets: list[int] = []

    gross_wealth = 1.0
    net_wealth = 1.0
    drifted_w: list[float] | None = None
    drifted_cash = 1.0

    for offset in range(n_oos):
        t = oos_start + offset
        row = dataset.return_matrix[t]
        rf_t = rf_series[t] if rf_series is not None else 0.0
        w_t = daily_weights[offset]
        c_t = max(0.0, 1.0 - sum(w_t))

        if drifted_w is None:
            turnover = 0.0
            tx_cost = 0.0
        else:
            asset_diff = sum(abs(w - dw) for w, dw in zip(w_t, drifted_w, strict=True))
            turnover = 0.5 * (asset_diff + abs(c_t - drifted_cash))
            linear_cost = turnover * cost_rate
            if is_linear_cost or ewma_asset_var is None:
                tx_cost = linear_cost
            else:
                spread_cost = 0.0
                impact_cost = 0.0
                for idx, (w_i, dw_i) in enumerate(zip(w_t, drifted_w, strict=True)):
                    delta_w = abs(w_i - dw_i)
                    if delta_w <= 0.0:
                        continue
                    sigma_i = math.sqrt(max(0.0, ewma_asset_var[idx]))
                    spread_cost += active_cost.half_spread_vol_mult * sigma_i * delta_w
                    impact_cost += (
                        active_cost.impact_vol_mult
                        * sigma_i
                        * sqrt_adv_ratios[idx]
                        * (delta_w ** 1.5)
                    )
                tx_cost = min(0.99, linear_cost + spread_cost + impact_cost)

        gross_ret = sum(map(operator.mul, w_t, row)) + c_t * rf_t
        net_ret = (1.0 + gross_ret) * (1.0 - tx_cost) - 1.0

        gross_wealth = max(_MIN_WEALTH, gross_wealth * (1.0 + gross_ret))
        net_wealth = max(_MIN_WEALTH, net_wealth * (1.0 + net_ret))

        denom = 1.0 + gross_ret
        if denom > _MIN_WEALTH:
            drifted_w = [w * (1.0 + r) / denom for w, r in zip(w_t, row, strict=True)]
            drifted_cash = c_t * (1.0 + rf_t) / denom
        else:
            drifted_w = [0.0] * n_assets
            drifted_cash = 1.0

        if not is_linear_cost:
            if ewma_asset_var is None:
                ewma_asset_var = [float(r) * float(r) for r in row]
            else:
                one_minus_a = 1.0 - ewma_alpha
                ewma_asset_var = [
                    one_minus_a * v + ewma_alpha * (float(r) * float(r))
                    for v, r in zip(ewma_asset_var, row, strict=True)
                ]

        best_idx = max(range(n_assets), key=w_t.__getitem__)
        weights_hist.append(w_t)
        cash_hist.append(c_t)
        gross_rets.append(gross_ret)
        net_rets.append(net_ret)
        turnovers.append(turnover)
        tx_costs.append(tx_cost)
        cum_gross.append(gross_wealth - 1.0)
        cum_net.append(net_wealth - 1.0)
        chosen_assets.append(best_idx)

    oos_rf = rf_series[oos_start:] if rf_series is not None else None
    result = BacktestResult(
        strategy_name=strategy_name,
        dates=dataset.dates[oos_start:],
        tickers=dataset.tickers,
        weights_history=tuple(weights_hist),
        cash_weights=tuple(cash_hist),
        gross_returns=tuple(gross_rets),
        net_returns=tuple(net_rets),
        turnovers=tuple(turnovers),
        transaction_costs=tuple(tx_costs),
        cumulative_gross_returns=tuple(cum_gross),
        cumulative_net_returns=tuple(cum_net),
        chosen_assets=tuple(chosen_assets),
        risk_free_returns=oos_rf,
        is_linear_cost=is_linear_cost,
        execution_lag=0,
    )
    return result, tx_costs


def run_embargoed_walk_forward(
    dataset: AlignedStockDataset,
    candidate_results: Mapping[str, BacktestResult],
    *,
    dataset_name: str = "dataset",
    equal_weight_result: BacktestResult | None = None,
    min_train_days: int = 504,
    test_days: int = 252,
    embargo_days: int = 21,
    selection_metric: SelectionMetric = "sharpe",
    window_mode: WindowMode = "expanding",
    top_m: int = 1,
    cost_bps: float = 0.0,
    cost_model: CostModel | None = None,
    trading_days: int = 252,
) -> WalkForwardResult:
    """Execute single-pass Selection-Cutoff Embargo Walk-Forward CV over precomputed results.

    Parameters
    ----------
    dataset:
        Calendar-aligned dataset matching every candidate :class:`BacktestResult`.
    candidate_results:
        Mapping of ``strategy_name -> BacktestResult`` generated from a single causal
        forward pass over ``[0, T)``. Typically excludes ``equal_weight``.
    equal_weight_result:
        Optional precomputed Equal-Weight benchmark :class:`BacktestResult` for OOS
        paired inference and Numeraire E-Value evaluation. Synthesized directly from
        ``dataset`` if omitted.
    min_train_days, test_days, embargo_days:
        Training horizon, OOS test fold length, and selection-cutoff embargo gap (in
        trading days). Enforces ``n_periods >= min_train_days + embargo_days + 2 * test_days``.
    selection_metric:
        ``"sharpe"`` (default, annualized excess Sharpe), ``"calmar"``, or ``"return"``.
    window_mode:
        ``"expanding"`` (``[0, T_k - embargo)``) or ``"rolling"``
        (``[T_k - embargo - train, T_k - embargo)``).
    top_m:
        Number of top in-sample strategies to blend equally in each OOS fold (default ``1``).
    """
    if len(candidate_results) < 2:
        raise ValueError(
            f"Walk-forward CV requires >= 2 candidate strategies, got {len(candidate_results)}."
        )
    if selection_metric not in {"sharpe", "calmar", "return"}:
        raise ValueError(
            f"selection_metric must be 'sharpe', 'calmar', or 'return', got {selection_metric!r}."
        )
    if window_mode not in {"expanding", "rolling"}:
        raise ValueError(
            f"window_mode must be 'expanding' or 'rolling', got {window_mode!r}."
        )
    if min_train_days < 20:
        raise ValueError(f"min_train_days must be >= 20, got {min_train_days!r}.")
    if test_days < 20:
        raise ValueError(f"test_days must be >= 20, got {test_days!r}.")
    if embargo_days < 0:
        raise ValueError(f"embargo_days must be >= 0, got {embargo_days!r}.")
    if top_m < 1 or top_m > len(candidate_results):
        raise ValueError(
            f"top_m must be in [1, {len(candidate_results)}], got {top_m!r}."
        )
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps!r}.")

    active_cost = cost_model if cost_model is not None else CostModel(linear_bps=cost_bps)
    if cost_model is not None and cost_bps != 0.0 and abs(cost_model.linear_bps - cost_bps) > 1e-12:
        raise ValueError(
            f"Conflicting linear cost rates: cost_bps={cost_bps!r} vs "
            f"cost_model.linear_bps={cost_model.linear_bps!r}."
        )

    n_periods = dataset.n_periods
    min_required = min_train_days + embargo_days + 2 * test_days
    if n_periods < min_required:
        raise ValueError(
            f"Insufficient history for embargoed walk-forward CV on {dataset_name!r}: "
            f"n_periods={n_periods} < min_train_days({min_train_days}) + "
            f"embargo_days({embargo_days}) + 2*test_days({2 * test_days}) = {min_required}."
        )

    ordered_names = sorted(candidate_results.keys())
    for name in ordered_names:
        res = candidate_results[name]
        if len(res.net_returns) != n_periods or len(res.weights_history) != n_periods:
            raise ValueError(
                f"Candidate {name!r} length ({len(res.net_returns)}) does not match "
                f"dataset.n_periods ({n_periods})."
            )

    # 1. Partition OOS span [min_train_days + embargo_days, n_periods) into contiguous folds.
    oos_start = min_train_days + embargo_days
    min_tail = max(20, test_days // 4)
    fold_bounds: list[tuple[int, int]] = []
    cursor = oos_start
    while cursor < n_periods:
        nxt = min(n_periods, cursor + test_days)
        remaining = n_periods - nxt
        if 0 < remaining < min_tail:
            nxt = n_periods
        fold_bounds.append((cursor, nxt))
        cursor = nxt

    rf_series = dataset.risk_free_returns
    n_assets = dataset.n_assets

    # 2. Select top-m candidates strictly from each fold's embargoed training window.
    fold_selections: list[tuple[int, int, int, int, tuple[str, ...], float, float]] = []
    stitched_weights: list[tuple[float, ...]] = []
    naive_stitch_wealth = 1.0

    for test_start, test_end in fold_bounds:
        train_end = test_start - embargo_days
        train_start = 0 if window_mode == "expanding" else max(0, train_end - min_train_days)

        scored: list[tuple[float, str, float]] = []
        for name in ordered_names:
            c_ret, c_sr, _, c_cal = _window_stats(
                candidate_results[name].net_returns,
                rf_series,
                train_start,
                train_end,
                trading_days=trading_days,
            )
            score = _score_from_stats(selection_metric, c_ret, c_sr, c_cal)
            scored.append((score, name, c_sr))

        # Deterministic descending score, ascending name tie-breaker.
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[:top_m]
        chosen_names = tuple(item[1] for item in chosen)
        is_score = sum(item[0] for item in chosen) / float(top_m)
        is_sharpe = sum(item[2] for item in chosen) / float(top_m)
        fold_selections.append(
            (train_start, train_end, test_start, test_end, chosen_names, is_score, is_sharpe)
        )

        # Build stitched daily weights + frictionless naive-stitch wealth benchmark.
        inv_m = 1.0 / float(top_m)
        for t in range(test_start, test_end):
            is_oos_day0 = t == oos_start
            if top_m == 1:
                sel_res = candidate_results[chosen_names[0]]
                stitched_weights.append(sel_res.weights_history[t])
                naive_r = sel_res.gross_returns[t] if is_oos_day0 else sel_res.net_returns[t]
            else:
                blend_w = [0.0] * n_assets
                naive_r = 0.0
                for nm in chosen_names:
                    cand = candidate_results[nm]
                    w_cand = cand.weights_history[t]
                    for j in range(n_assets):
                        blend_w[j] += inv_m * w_cand[j]
                    naive_r += inv_m * (
                        cand.gross_returns[t] if is_oos_day0 else cand.net_returns[t]
                    )
                stitched_weights.append(tuple(blend_w))
            naive_stitch_wealth = max(_MIN_WEALTH, naive_stitch_wealth * (1.0 + naive_r))

    # 3. Reprice stitched weights across [oos_start, n_periods) with exact drifted turnover.
    stitched_name = f"walk_forward_{selection_metric}"
    stitched_res, tx_costs = _reprice_weights_over_oos(
        strategy_name=stitched_name,
        dataset=dataset,
        oos_start=oos_start,
        daily_weights=stitched_weights,
        active_cost=active_cost,
    )

    # Reprice Equal-Weight over the exact same OOS span for apples-to-apples inference.
    if equal_weight_result is not None and len(equal_weight_result.weights_history) == n_periods:
        ew_oos_weights = list(equal_weight_result.weights_history[oos_start:])
    else:
        ew_vec = tuple([1.0 / float(n_assets)] * n_assets)
        ew_oos_weights = [ew_vec] * (n_periods - oos_start)
    ew_oos_res, _ = _reprice_weights_over_oos(
        strategy_name="equal_weight",
        dataset=dataset,
        oos_start=oos_start,
        daily_weights=ew_oos_weights,
        active_cost=active_cost,
    )

    oos_dataset = _slice_dataset_oos(dataset, oos_start)
    ew_oos_metrics = compute_portfolio_metrics(
        ew_oos_res,
        dataset=oos_dataset,
        trading_days=trading_days,
    )
    oos_metrics = compute_portfolio_metrics(
        stitched_res,
        dataset=oos_dataset,
        equal_weight_result=ew_oos_res,
        trading_days=trading_days,
    )

    # 4. Assemble per-fold audit ledger, switching costs, and IS-vs-OOS degradation.
    folds: list[WalkForwardFold] = []
    winner_counter: Counter[str] = Counter()
    n_switches = 0
    total_switch_turnover = 0.0
    total_switch_cost = 0.0
    prev_selected: tuple[str, ...] | None = None

    for idx, (
        train_start,
        train_end,
        test_start,
        test_end,
        chosen_names,
        is_score,
        is_sharpe,
    ) in enumerate(fold_selections):
        for nm in chosen_names:
            winner_counter[nm] += 1

        rel_start = test_start - oos_start
        rel_end = test_end - oos_start
        f_ret, f_sr, f_dd, _ = _window_stats(
            stitched_res.net_returns,
            stitched_res.risk_free_returns,
            rel_start,
            rel_end,
            trading_days=trading_days,
        )

        switched = prev_selected is not None and chosen_names != prev_selected
        if switched:
            n_switches += 1
            b_turn = stitched_res.turnovers[rel_start]
            b_cost = tx_costs[rel_start]
            total_switch_turnover += b_turn
            total_switch_cost += b_cost
        else:
            b_turn = 0.0
            b_cost = 0.0
        prev_selected = chosen_names

        folds.append(
            WalkForwardFold(
                fold_index=idx,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_start_date=dataset.dates[train_start],
                train_end_date=dataset.dates[train_end - 1],
                test_start_date=dataset.dates[test_start],
                test_end_date=dataset.dates[test_end - 1],
                selected_strategies=chosen_names,
                is_score=is_score,
                is_sharpe=is_sharpe,
                oos_return=f_ret,
                oos_sharpe=f_sr,
                oos_max_drawdown=f_dd,
                switched_from_prev=switched,
                boundary_turnover=b_turn,
                boundary_switch_cost=b_cost,
            )
        )

    mean_is_sharpe = sum(f.is_sharpe for f in folds) / float(len(folds))
    mean_fold_oos_sharpe = sum(f.oos_sharpe for f in folds) / float(len(folds))
    degradation_ratio = (
        oos_metrics.sharpe_ratio / mean_is_sharpe if abs(mean_is_sharpe) > 1e-9 else None
    )
    naive_cum_ret = naive_stitch_wealth - 1.0
    switching_cost_drag = naive_cum_ret - oos_metrics.cumulative_return
    winner_freq = tuple(
        sorted(winner_counter.items(), key=lambda item: (-item[1], item[0]))
    )

    return WalkForwardResult(
        dataset_name=dataset_name,
        selection_metric=selection_metric,
        window_mode=window_mode,
        min_train_days=min_train_days,
        test_days=test_days,
        embargo_days=embargo_days,
        top_m=top_m,
        n_candidates=len(ordered_names),
        n_folds=len(folds),
        n_oos_periods=n_periods - oos_start,
        oos_start_date=dataset.dates[oos_start],
        oos_end_date=dataset.dates[-1],
        cost_bps=active_cost.linear_bps,
        stitched_result=stitched_res,
        oos_metrics=oos_metrics,
        ew_oos_metrics=ew_oos_metrics,
        mean_is_sharpe=mean_is_sharpe,
        mean_fold_oos_sharpe=mean_fold_oos_sharpe,
        sharpe_degradation_ratio=degradation_ratio,
        n_switches=n_switches,
        total_switch_turnover=total_switch_turnover,
        total_switch_cost_bps=total_switch_cost * 10_000.0,
        switching_cost_drag=switching_cost_drag,
        winner_frequency=winner_freq,
        folds=tuple(folds),
    )


def evaluate_strategies_walk_forward(
    dataset: AlignedStockDataset,
    strategies: Sequence[PortfolioStrategy],
    *,
    dataset_name: str = "dataset",
    min_train_days: int = 504,
    test_days: int = 252,
    embargo_days: int = 21,
    selection_metric: SelectionMetric = "sharpe",
    window_mode: WindowMode = "expanding",
    top_m: int = 1,
    cost_bps: float = 0.0,
    cost_model: CostModel | None = None,
    execution_lag: int = 0,
    trading_days: int = 252,
) -> WalkForwardResult:
    """Run each strategy once over ``dataset`` (O(KT)) and evaluate embargoed walk-forward CV."""
    candidate_results: dict[str, BacktestResult] = {}
    ew_res: BacktestResult | None = None
    eff_bps = cost_model.linear_bps if cost_model is not None else cost_bps

    for strat in strategies:
        res = run_portfolio_backtest(
            strat,
            dataset,
            cost_bps=eff_bps,
            cost_model=cost_model,
            execution_lag=execution_lag,
        )
        if strat.name == "equal_weight":
            ew_res = res
        else:
            candidate_results[strat.name] = res

    return run_embargoed_walk_forward(
        dataset,
        candidate_results,
        dataset_name=dataset_name,
        equal_weight_result=ew_res,
        min_train_days=min_train_days,
        test_days=test_days,
        embargo_days=embargo_days,
        selection_metric=selection_metric,
        window_mode=window_mode,
        top_m=top_m,
        cost_bps=eff_bps,
        cost_model=cost_model,
        trading_days=trading_days,
    )


def format_walk_forward_report(report: WalkForwardResult | Mapping[str, Any]) -> str:
    """Format a compact terminal audit table for an embargoed walk-forward CV report."""
    data = report.to_dict() if isinstance(report, WalkForwardResult) else dict(report)
    if data.get("skipped_reason"):
        ds_label = data.get("dataset", "?")
        return f"--- Embargoed Walk-Forward CV ({ds_label}): skipped ({data['skipped_reason']}) ---"

    oos = data["oos_metrics"]
    ew = data["ew_oos_metrics"]
    deg = data.get("sharpe_degradation_ratio")
    deg_str = f"{deg:.2f}x" if isinstance(deg, (int, float)) else "n/a"
    e_val = oos.get("e_value_vs_ew")
    e_str = f"{e_val:.2f}" if isinstance(e_val, (int, float)) else "n/a"
    p_hac = oos.get("newey_west_p_value_vs_ew")
    p_str = f"{p_hac:.3f}" if isinstance(p_hac, (int, float)) else "n/a"
    top_w = ", ".join(
        f"{item['strategy']} ({item['folds']})" for item in (data.get("winner_frequency") or [])[:4]
    )

    lines = [
        (
            f"--- Embargoed Walk-Forward CV ({data['dataset']} | "
            f"{data['oos_start_date']} -> {data['oos_end_date']} | {data['n_folds']} folds, "
            f"{data['n_oos_periods']} OOS days | train={data['min_train_days']}d, "
            f"test={data['test_days']}d, embargo={data['embargo_days']}d, "
            f"metric={data['selection_metric']}, K={data['n_candidates']}) ---"
        ),
        (
            f"  Stitched OOS : ret={oos['cumulative_return'] * 100:+6.2f}% | "
            f"CAGR={oos['cagr'] * 100:+5.2f}% | Sharpe={oos['sharpe_ratio']:5.2f} | "
            f"MaxDD={oos['max_drawdown'] * 100:5.2f}% | "
            f"Turn={oos['mean_daily_turnover'] * 100:4.2f}% | "
            f"pHAC={p_str} | OOS E-Val={e_str}"
        ),
        (
            f"  Equal-Weight : ret={ew['cumulative_return'] * 100:+6.2f}% | "
            f"CAGR={ew['cagr'] * 100:+5.2f}% | Sharpe={ew['sharpe_ratio']:5.2f} | "
            f"MaxDD={ew['max_drawdown'] * 100:5.2f}% | Turn={ew['mean_daily_turnover'] * 100:4.2f}%"
        ),
        (
            f"  Degradation  : mean IS Sharpe={data['mean_is_sharpe']:.2f} -> "
            f"stitched OOS Sharpe={oos['sharpe_ratio']:.2f} (ratio={deg_str}) | "
            f"switches={data['n_switches']} | switch cost={data['total_switch_cost_bps']:.1f} bps "
            f"(drag={data['switching_cost_drag'] * 100:+.2f}%)"
        ),
        f"  Top Winners  : {top_w or 'n/a'}",
    ]
    return "\n".join(lines)
