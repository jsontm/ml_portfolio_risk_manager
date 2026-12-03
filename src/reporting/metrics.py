"""Portfolio backtesting engine, risk/return metrics, and statistical significance tests.

Implements zero-dependency pure-Python numerical routines including:
- Strictly causal backtesting with drifted one-way turnover and transaction costs.
- Exact regularized incomplete beta (Lentz continued fraction) for Student-t p-values.
- Paired Student-t test against the Equal-Weight benchmark.
- Monte Carlo random-choice baseline empirical p-values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import PortfolioStrategy

_MIN_WEALTH = 1e-12


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta using Lentz's method."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute the regularized incomplete beta function ``I_x(a, b)``."""
    if not (0.0 <= x <= 1.0):
        raise ValueError(f"x must be in [0, 1], got {x!r}.")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Shape parameters a and b must be > 0, got a={a!r}, b={b!r}.")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p_value(t_stat: float, df: float) -> float:
    """Compute exact two-sided p-value ``P(|T_df| >= |t_stat|)`` via incomplete beta."""
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"df must be finite and > 0, got {df!r}.")
    if math.isnan(t_stat):
        raise ValueError("t_stat must not be NaN.")
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0

    x = df / (df + t_stat * t_stat)
    p_val = regularized_incomplete_beta(x, 0.5 * df, 0.5)
    return min(1.0, max(0.0, p_val))


def paired_t_test(
    series_a: Sequence[float],
    series_b: Sequence[float],
) -> tuple[float, float]:
    """Perform a two-sided paired Student-t test on ``series_a - series_b``.

    Returns ``(t_statistic, two_sided_p_value)``.
    """
    if len(series_a) != len(series_b):
        raise ValueError(
            f"Series must have identical length ({len(series_a)} vs {len(series_b)})."
        )
    n = len(series_a)
    if n < 2:
        raise ValueError(f"At least 2 paired observations are required, got {n}.")

    diffs = [float(a) - float(b) for a, b in zip(series_a, series_b, strict=True)]
    mean_diff = sum(diffs) / float(n)
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / float(n - 1)
    if var_diff <= 1e-30:
        if abs(mean_diff) <= 1e-15:
            return 0.0, 1.0
        return math.copysign(math.inf, mean_diff), 0.0

    se = math.sqrt(var_diff / float(n))
    t_stat = mean_diff / se
    p_val = student_t_two_sided_p_value(t_stat, float(n - 1))
    return t_stat, p_val


def simulate_random_choice_baseline(
    return_matrix: Sequence[Sequence[float]],
    *,
    n_trials: int = 500,
    cost_bps: float = 0.0,
    seed: int = 42,
) -> list[float]:
    """Simulate ``n_trials`` of daily uniform random single-stock selection.

    Accounts for switching transaction costs (``cost_bps``) whenever a new asset is
    selected on consecutive days so empirical p-values are apples-to-apples with
    cost-adjusted strategy net returns.
    """
    if not return_matrix:
        raise ValueError("return_matrix must be non-empty.")
    n_assets = len(return_matrix[0])
    if n_assets < 1:
        raise ValueError("return_matrix rows must contain at least 1 asset.")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}.")
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps!r}.")

    rng = random.Random(seed)
    cost_rate = cost_bps / 10_000.0
    cum_returns: list[float] = []

    for _ in range(n_trials):
        wealth = 1.0
        prev_arm = -1
        for row in return_matrix:
            arm = rng.randrange(n_assets)
            gross = float(row[arm])
            cost = cost_rate if (prev_arm >= 0 and arm != prev_arm) else 0.0
            wealth *= max(_MIN_WEALTH, (1.0 + gross) * (1.0 - cost))
            prev_arm = arm
        cum_returns.append(wealth - 1.0)

    return cum_returns


@dataclass(frozen=True)
class BacktestResult:
    """Complete daily record of a strictly causal portfolio backtest."""

    strategy_name: str
    dates: tuple[str, ...]
    tickers: tuple[str, ...]
    weights_history: tuple[tuple[float, ...], ...]
    cash_weights: tuple[float, ...]
    gross_returns: tuple[float, ...]
    net_returns: tuple[float, ...]
    turnovers: tuple[float, ...]
    transaction_costs: tuple[float, ...]
    cumulative_gross_returns: tuple[float, ...]
    cumulative_net_returns: tuple[float, ...]
    chosen_assets: tuple[int, ...]
    risk_free_returns: tuple[float, ...] | None = None


def run_portfolio_backtest(
    strategy: PortfolioStrategy,
    dataset: AlignedStockDataset,
    *,
    cost_bps: float = 0.0,
    cash_daily_return: float | None = None,
) -> BacktestResult:
    """Execute a strictly causal portfolio backtest with drifted one-way turnover accounting.

    One-way turnover on rebalance day ``t >= 1`` is:
        ``0.5 * (sum_i |w_{t, i} - w_drifted_{t-1, i}| + |c_t - c_drifted_{t-1}|)``
    bounded in ``[0, 1]``, with proportional transaction cost ``turnover * cost_bps / 10_000``.

    Cash sleeve yield on day ``t`` uses explicit ``cash_daily_return`` if provided,
    otherwise ``dataset.risk_free_returns[t]`` when present, else ``0.0``.
    """
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps!r}.")
    if cash_daily_return is not None and not math.isfinite(cash_daily_return):
        raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")

    n_assets = dataset.n_assets
    cost_rate = cost_bps / 10_000.0
    strategy.reset(n_assets)

    rf_series = dataset.risk_free_returns
    weights_history: list[tuple[float, ...]] = []
    cash_weights: list[float] = []
    gross_returns: list[float] = []
    net_returns: list[float] = []
    turnovers: list[float] = []
    transaction_costs: list[float] = []
    cum_gross: list[float] = []
    cum_net: list[float] = []
    chosen_assets: list[int] = []

    gross_wealth = 1.0
    net_wealth = 1.0
    drifted_w: list[float] | None = None
    drifted_cash = 1.0

    for step_idx, row in enumerate(dataset.return_matrix):
        day_cash_ret = (
            float(cash_daily_return)
            if cash_daily_return is not None
            else (rf_series[step_idx] if rf_series is not None else 0.0)
        )

        # 1. Decision strictly before observing day t returns.
        raw_weights = strategy.select_weights()
        if len(raw_weights) != n_assets:
            raise ValueError(
                f"Strategy {strategy.name!r} returned {len(raw_weights)} weights, "
                f"expected {n_assets}."
            )
        weights = [float(w) for w in raw_weights]
        if any(not math.isfinite(w) or w < -1e-9 for w in weights):
            raise ValueError(f"Strategy {strategy.name!r} produced invalid weights: {weights!r}")
        weights = [max(0.0, w) for w in weights]
        total_w = sum(weights)
        if total_w > 1.0 + 1e-6:
            raise ValueError(
                f"Strategy {strategy.name!r} weights sum to {total_w:.6f} > 1.0 "
                "(unlevered required)."
            )
        if total_w > 1.0:
            weights = [w / total_w for w in weights]
            total_w = 1.0
        cash_w = max(0.0, 1.0 - total_w)

        # 2. One-way turnover against drifted pre-rebalance weights.
        if drifted_w is None:
            turnover = 0.0
        else:
            asset_diff = sum(
                abs(w - dw) for w, dw in zip(weights, drifted_w, strict=True)
            )
            turnover = 0.5 * (asset_diff + abs(cash_w - drifted_cash))
        tx_cost = turnover * cost_rate

        # 3. Realized gross and net portfolio return.
        gross_ret = (
            sum(w * r for w, r in zip(weights, row, strict=True))
            + cash_w * day_cash_ret
        )
        net_ret = (1.0 + gross_ret) * (1.0 - tx_cost) - 1.0

        gross_wealth = max(_MIN_WEALTH, gross_wealth * (1.0 + gross_ret))
        net_wealth = max(_MIN_WEALTH, net_wealth * (1.0 + net_ret))

        # 4. Update drifted weights entering day t + 1.
        denom = 1.0 + gross_ret
        if denom > _MIN_WEALTH:
            drifted_w = [w * (1.0 + r) / denom for w, r in zip(weights, row, strict=True)]
            drifted_cash = cash_w * (1.0 + day_cash_ret) / denom
        else:
            drifted_w = [0.0] * n_assets
            drifted_cash = 1.0

        best_idx = max(range(n_assets), key=weights.__getitem__)
        weights_history.append(tuple(weights))
        cash_weights.append(cash_w)
        gross_returns.append(gross_ret)
        net_returns.append(net_ret)
        turnovers.append(turnover)
        transaction_costs.append(tx_cost)
        cum_gross.append(gross_wealth - 1.0)
        cum_net.append(net_wealth - 1.0)
        chosen_assets.append(best_idx)

        # 5. Online update strictly AFTER day t return realization.
        strategy.update(row)

    return BacktestResult(
        strategy_name=strategy.name,
        dates=dataset.dates,
        tickers=dataset.tickers,
        weights_history=tuple(weights_history),
        cash_weights=tuple(cash_weights),
        gross_returns=tuple(gross_returns),
        net_returns=tuple(net_returns),
        turnovers=tuple(turnovers),
        transaction_costs=tuple(transaction_costs),
        cumulative_gross_returns=tuple(cum_gross),
        cumulative_net_returns=tuple(cum_net),
        chosen_assets=tuple(chosen_assets),
        risk_free_returns=rf_series,
    )


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * float(n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - float(lo)
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


@dataclass(frozen=True)
class PortfolioMetrics:
    """Comprehensive performance, risk, cost, and statistical significance metrics."""

    strategy_name: str
    n_periods: int
    cumulative_return: float
    cumulative_gross_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    var_95: float
    cvar_95: float
    mean_daily_turnover: float
    annualized_turnover: float
    total_cost_drag: float
    best_stock_return: float | None
    regret_vs_best_stock: float | None
    equal_weight_return: float | None
    excess_return_vs_ew: float | None
    paired_t_stat_vs_ew: float | None
    paired_p_value_vs_ew: float | None
    mc_random_p_value: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


def compute_portfolio_metrics(
    result: BacktestResult,
    *,
    dataset: AlignedStockDataset | None = None,
    equal_weight_result: BacktestResult | None = None,
    mc_random_cum_returns: Sequence[float] | None = None,
    trading_days: int = 252,
    risk_free_annual: float = 0.0,
    risk_free_returns: Sequence[float] | None = None,
) -> PortfolioMetrics:
    """Compute risk-adjusted performance, tail risk, turnover, regret, and p-values.

    Notes on sign conventions:
      - ``max_drawdown`` is reported as a non-negative fraction in ``[0, 1]``.
      - ``var_95`` and ``cvar_95`` are reported as daily loss magnitudes (``-return``)
        at the 5th percentile of net daily returns so ``cvar_95 >= var_95``.
    """
    net_rets = result.net_returns
    n = len(net_rets)
    if n == 0:
        raise ValueError("BacktestResult has zero periods.")
    if trading_days < 1:
        raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

    cum_net = result.cumulative_net_returns[-1]
    cum_gross = result.cumulative_gross_returns[-1]
    final_wealth = 1.0 + cum_net
    cagr = (final_wealth ** (float(trading_days) / float(n)) - 1.0) if final_wealth > 0.0 else -1.0

    resolved_rf: Sequence[float] | None = risk_free_returns
    if resolved_rf is None and dataset is not None and dataset.risk_free_returns is not None:
        resolved_rf = dataset.risk_free_returns
    if resolved_rf is None and result.risk_free_returns is not None:
        resolved_rf = result.risk_free_returns

    if resolved_rf is not None:
        if len(resolved_rf) != n:
            raise ValueError(
                f"risk_free_returns length ({len(resolved_rf)}) must match n_periods ({n})."
            )
        excess_daily = [r - float(rf) for r, rf in zip(net_rets, resolved_rf, strict=True)]
    else:
        rf_daily = risk_free_annual / float(trading_days)
        excess_daily = [r - rf_daily for r in net_rets]

    mean_daily = sum(net_rets) / float(n)
    mean_excess = sum(excess_daily) / float(n)

    if n >= 2:
        var_daily = sum((r - mean_daily) ** 2 for r in net_rets) / float(n - 1)
        std_daily = math.sqrt(max(0.0, var_daily))
        var_excess = sum((ex - mean_excess) ** 2 for ex in excess_daily) / float(n - 1)
        std_excess = math.sqrt(max(0.0, var_excess))
    else:
        std_daily = 0.0
        std_excess = 0.0
    ann_vol = std_daily * math.sqrt(float(trading_days))
    ann_excess_vol = std_excess * math.sqrt(float(trading_days))
    sharpe = (mean_excess * float(trading_days)) / ann_excess_vol if ann_excess_vol > 1e-12 else 0.0

    downside_sq = [min(0.0, ex) ** 2 for ex in excess_daily]
    downside_dev = math.sqrt(sum(downside_sq) / float(n)) * math.sqrt(float(trading_days))
    sortino = (mean_excess * float(trading_days)) / downside_dev if downside_dev > 1e-12 else 0.0

    # Max drawdown including initial wealth = 1.0
    peak = 1.0
    max_dd = 0.0
    for cum_r in result.cumulative_net_returns:
        wealth = 1.0 + cum_r
        peak = max(peak, wealth)
        if peak > 0.0:
            dd = 1.0 - wealth / peak
            max_dd = max(max_dd, dd)

    calmar = cagr / max_dd if max_dd > 1e-12 else 0.0

    sorted_rets = sorted(net_rets)
    q05 = _quantile(sorted_rets, 0.05)
    var_95 = -q05
    tail = [r for r in sorted_rets if r <= q05]
    cvar_95 = -(sum(tail) / float(len(tail))) if tail else var_95

    mean_turnover = sum(result.turnovers) / float(n)
    ann_turnover = mean_turnover * float(trading_days)
    cost_drag = cum_gross - cum_net

    best_stock_return: float | None = None
    regret_vs_best: float | None = None
    if dataset is not None:
        stock_cum_returns: list[float] = []
        for ticker in dataset.tickers:
            w = 1.0
            for r in dataset.returns[ticker]:
                w *= max(_MIN_WEALTH, 1.0 + r)
            stock_cum_returns.append(w - 1.0)
        best_stock_return = max(stock_cum_returns)
        regret_vs_best = best_stock_return - cum_net

    ew_return: float | None = None
    excess_vs_ew: float | None = None
    paired_t: float | None = None
    paired_p: float | None = None
    if equal_weight_result is not None and n >= 2:
        ew_return = equal_weight_result.cumulative_net_returns[-1]
        excess_vs_ew = cum_net - ew_return
        paired_t, paired_p = paired_t_test(net_rets, equal_weight_result.net_returns)

    mc_p_val: float | None = None
    if mc_random_cum_returns is not None and len(mc_random_cum_returns) > 0:
        exceedances = sum(1 for mc_r in mc_random_cum_returns if mc_r >= cum_net)
        mc_p_val = float(exceedances + 1) / float(len(mc_random_cum_returns) + 1)

    return PortfolioMetrics(
        strategy_name=result.strategy_name,
        n_periods=n,
        cumulative_return=cum_net,
        cumulative_gross_return=cum_gross,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        var_95=var_95,
        cvar_95=cvar_95,
        mean_daily_turnover=mean_turnover,
        annualized_turnover=ann_turnover,
        total_cost_drag=cost_drag,
        best_stock_return=best_stock_return,
        regret_vs_best_stock=regret_vs_best,
        equal_weight_return=ew_return,
        excess_return_vs_ew=excess_vs_ew,
        paired_t_stat_vs_ew=paired_t,
        paired_p_value_vs_ew=paired_p,
        mc_random_p_value=mc_p_val,
    )
