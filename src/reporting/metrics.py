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
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import PortfolioStrategy
from src.reporting.evalues import adjust_e_values_ebh, numeraire_betting_e_process

_MIN_WEALTH = 1e-12
_MIN_GROSS_RET = -1.0 + 1e-6
_EULER_MASCHERONI = 0.5772156649015329
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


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


def standard_normal_cdf(z: float) -> float:
    """Compute the standard normal CDF ``Phi(z)`` accurately across both tails."""
    if math.isnan(z):
        raise ValueError("z must not be NaN.")
    if math.isinf(z):
        return 1.0 if z > 0.0 else 0.0
    return 0.5 * math.erfc(-z * _INV_SQRT_2)


def standard_normal_ppf(p: float) -> float:
    """Compute the inverse standard normal CDF ``Phi^{-1}(p)`` to ~1e-15 accuracy.

    Uses Peter J. Acklam's minimax rational approximation followed by one Halley
    refinement step.
    """
    if not math.isfinite(p) or not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly inside (0, 1), got {p!r}.")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Single Halley polish for machine precision.
    err = standard_normal_cdf(x) - p
    pdf = _INV_SQRT_2PI * math.exp(-0.5 * x * x)
    if pdf > 1e-300:
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def newey_west_paired_t_test(
    series_a: Sequence[float],
    series_b: Sequence[float],
    *,
    max_lag: int | None = None,
) -> tuple[float, float]:
    """Two-sided paired t-test with Newey-West (1987/1994) Bartlett HAC standard errors.

    When ``max_lag=0`` this reduces identically to :func:`paired_t_test`.
    """
    if len(series_a) != len(series_b):
        raise ValueError(
            f"Series must have identical length ({len(series_a)} vs {len(series_b)})."
        )
    n = len(series_a)
    if n < 2:
        raise ValueError(f"At least 2 paired observations are required, got {n}.")
    if max_lag is not None and max_lag < 0:
        raise ValueError(f"max_lag must be >= 0 when specified, got {max_lag!r}.")

    diffs = [float(a) - float(b) for a, b in zip(series_a, series_b, strict=True)]
    mean_diff = sum(diffs) / float(n)
    centered = [d - mean_diff for d in diffs]

    lag = (
        min(n - 1, max(1, math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0)))))
        if max_lag is None and n > 2
        else (0 if max_lag is None else min(n - 1, max_lag))
    )

    gamma0 = sum(u * u for u in centered) / float(n)
    long_run_var = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - float(k) / float(lag + 1)
        gamma_k = sum(centered[t] * centered[t - k] for t in range(k, n)) / float(n)
        long_run_var += 2.0 * weight * gamma_k

    # Finite-sample DOF correction so lag=0 matches exact sample variance.
    long_run_var *= float(n) / float(n - 1)

    if long_run_var <= 1e-30:
        if abs(mean_diff) <= 1e-15:
            return 0.0, 1.0
        return math.copysign(math.inf, mean_diff), 0.0

    se = math.sqrt(long_run_var / float(n))
    t_stat = mean_diff / se
    p_val = student_t_two_sided_p_value(t_stat, float(n - 1))
    return t_stat, p_val


def _daily_excess_returns(
    returns: Sequence[float],
    *,
    risk_free_returns: Sequence[float] | None = None,
    risk_free_annual: float = 0.0,
    trading_days: int = 252,
) -> list[float]:
    n = len(returns)
    if risk_free_returns is not None:
        if len(risk_free_returns) != n:
            raise ValueError(
                f"risk_free_returns length ({len(risk_free_returns)}) must match returns ({n})."
            )
        return [float(r) - float(rf) for r, rf in zip(returns, risk_free_returns, strict=True)]
    rf_daily = risk_free_annual / float(trading_days)
    return [float(r) - rf_daily for r in returns]


def probabilistic_sharpe_ratio(
    returns: Sequence[float],
    *,
    sr_benchmark_daily: float = 0.0,
    risk_free_returns: Sequence[float] | None = None,
    risk_free_annual: float = 0.0,
    trading_days: int = 252,
    adjust_autocorrelation: bool = True,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012/2014).

    Operates on **non-annualized daily** Sharpe ratios and **raw Pearson kurtosis**
    (3.0 for Normal), with optional Lo (2002) AR(1) variance adjustment for serial
    correlation.
    """
    n = len(returns)
    if n < 3:
        return 0.5
    if not math.isfinite(sr_benchmark_daily):
        raise ValueError(f"sr_benchmark_daily must be finite, got {sr_benchmark_daily!r}.")

    excess = _daily_excess_returns(
        returns,
        risk_free_returns=risk_free_returns,
        risk_free_annual=risk_free_annual,
        trading_days=trading_days,
    )
    mean_ex = sum(excess) / float(n)
    centered = [x - mean_ex for x in excess]
    m2_pop = sum(u * u for u in centered) / float(n)
    if m2_pop <= 1e-30:
        if mean_ex > sr_benchmark_daily + 1e-15:
            return 1.0
        if mean_ex < sr_benchmark_daily - 1e-15:
            return 0.0
        return 0.5

    std_sample = math.sqrt(m2_pop * float(n) / float(n - 1))
    sr_daily = mean_ex / std_sample

    std_pop = math.sqrt(m2_pop)
    m3_pop = sum(u * u * u for u in centered) / float(n)
    m4_pop = sum((u * u) * (u * u) for u in centered) / float(n)
    skew = m3_pop / (std_pop ** 3)
    kurtosis_raw = m4_pop / (m2_pop * m2_pop)

    var_term = 1.0 - skew * sr_daily + 0.25 * (kurtosis_raw - 1.0) * (sr_daily * sr_daily)
    var_term = max(var_term, 1e-12)

    if adjust_autocorrelation and n >= 10:
        denom_ac = sum(u * u for u in centered)
        if denom_ac > 1e-30:
            rho1 = sum(centered[t] * centered[t - 1] for t in range(1, n)) / denom_ac
            rho1 = max(-0.95, min(0.95, rho1))
            var_term *= (1.0 + rho1) / (1.0 - rho1)

    se_sr = math.sqrt(var_term / float(n - 1))
    z_stat = (sr_daily - sr_benchmark_daily) / se_sr
    return standard_normal_cdf(z_stat)


def effective_independent_trials(return_series_list: Sequence[Sequence[float]]) -> float:
    """Compute effective independent trials ``N_eff = K^2 / sum_{i,j} rho_{ij}^2``.

    Equals the Frobenius / eigenvalue participation ratio ``(sum lambda_i)^2 / sum lambda_i^2``
    of the cross-strategy correlation matrix: 1.0 for identical strategies and ``K`` for
    mutually orthogonal strategies.
    """
    k = len(return_series_list)
    if k == 0:
        raise ValueError("return_series_list must be non-empty.")
    if k == 1:
        return 1.0

    n = len(return_series_list[0])
    if n < 2:
        return 1.0
    if any(len(s) != n for s in return_series_list):
        raise ValueError("All return series must have identical length.")

    normalized: list[list[float] | None] = []
    for series in return_series_list:
        vals = [float(x) for x in series]
        mean = sum(vals) / float(n)
        centered = [v - mean for v in vals]
        norm = math.sqrt(sum(u * u for u in centered))
        if norm <= 1e-15:
            normalized.append(None)
        else:
            normalized.append([u / norm for u in centered])

    frob_sq = float(k)  # Diagonal entries rho_{ii}^2 == 1
    for i in range(k):
        vec_i = normalized[i]
        if vec_i is None:
            continue
        for j in range(i + 1, k):
            vec_j = normalized[j]
            if vec_j is None:
                continue
            rho = sum(a * b for a, b in zip(vec_i, vec_j, strict=True))
            rho = max(-1.0, min(1.0, rho))
            frob_sq += 2.0 * rho * rho

    n_eff = float(k * k) / frob_sq
    return max(1.0, min(float(k), n_eff))


def deflated_sharpe_ratio(
    returns: Sequence[float],
    *,
    sr_variance_daily: float,
    n_trials_eff: float,
    risk_free_returns: Sequence[float] | None = None,
    risk_free_annual: float = 0.0,
    trading_days: int = 252,
    adjust_autocorrelation: bool = True,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) using effective trials ``N_eff``."""
    if not math.isfinite(sr_variance_daily) or sr_variance_daily < 0.0:
        raise ValueError(
            f"sr_variance_daily must be finite and >= 0, got {sr_variance_daily!r}."
        )
    if not math.isfinite(n_trials_eff) or n_trials_eff < 1.0:
        raise ValueError(f"n_trials_eff must be finite and >= 1.0, got {n_trials_eff!r}.")

    if n_trials_eff <= 1.0 + 1e-12 or sr_variance_daily <= 1e-30:
        sr_star_daily = 0.0
    else:
        p1 = min(1.0 - 1e-15, max(1e-15, 1.0 - 1.0 / n_trials_eff))
        p2 = min(1.0 - 1e-15, max(1e-15, 1.0 - 1.0 / (math.e * n_trials_eff)))
        z_max = (1.0 - _EULER_MASCHERONI) * standard_normal_ppf(
            p1
        ) + _EULER_MASCHERONI * standard_normal_ppf(p2)
        sr_star_daily = math.sqrt(sr_variance_daily) * max(0.0, z_max)

    return probabilistic_sharpe_ratio(
        returns,
        sr_benchmark_daily=sr_star_daily,
        risk_free_returns=risk_free_returns,
        risk_free_annual=risk_free_annual,
        trading_days=trading_days,
        adjust_autocorrelation=adjust_autocorrelation,
    )


def adjust_p_values_fdr(
    p_values: Sequence[float],
    *,
    method: Literal["bh", "by"] = "bh",
) -> list[float]:
    """Compute Benjamini-Hochberg (``'bh'``) or Benjamini-Yekutieli (``'by'``) FDR q-values."""
    if method not in {"bh", "by"}:
        raise ValueError(f"method must be 'bh' or 'by', got {method!r}.")
    m = len(p_values)
    if m == 0:
        return []

    clean_p: list[float] = []
    for p in p_values:
        val = float(p)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"All p-values must be finite in [0, 1], got {p!r}.")
        clean_p.append(val)

    c_m = 1.0 if method == "bh" else sum(1.0 / float(k) for k in range(1, m + 1))
    order = sorted(range(m), key=clean_p.__getitem__)
    q_ordered = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx = order[rank_rev - 1]
        raw_q = (float(m) * c_m / float(rank_rev)) * clean_p[orig_idx]
        running_min = min(running_min, raw_q)
        q_ordered[orig_idx] = min(1.0, max(0.0, running_min))
    return q_ordered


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


def simulate_random_choice_baseline_multi_bps(
    return_matrix: Sequence[Sequence[float]],
    *,
    n_trials: int = 500,
    bps_presets: Sequence[float] = (0.0, 10.0, 25.0, 50.0),
    seed: int = 42,
) -> dict[float, list[float]]:
    """Simulate ``n_trials`` of daily uniform random single-stock selection across multiple bps.

    Draws the exact same ``random.Random(seed)`` arm trajectory once and accumulates wealth
    for every requested ``cost_bps`` preset simultaneously, achieving exact parity with
    independent calls to :func:`simulate_random_choice_baseline` at ``len(bps_presets)``x
    lower RNG overhead.
    """
    if not return_matrix:
        raise ValueError("return_matrix must be non-empty.")
    n_assets = len(return_matrix[0])
    if n_assets < 1:
        raise ValueError("return_matrix rows must contain at least 1 asset.")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}.")
    clean_bps = tuple(float(b) for b in bps_presets)
    if not clean_bps:
        raise ValueError("bps_presets must contain at least one cost value.")
    for bps in clean_bps:
        if not math.isfinite(bps) or bps < 0.0:
            raise ValueError(f"cost_bps must be finite and >= 0, got {bps!r}.")

    unique_bps = tuple(dict.fromkeys(clean_bps))
    n_bps = len(unique_bps)
    one_minus_costs = tuple(1.0 - (b / 10_000.0) for b in unique_bps)
    results: dict[float, list[float]] = {b: [] for b in unique_bps}
    result_lists = tuple(results[b] for b in unique_bps)

    rng = random.Random(seed)
    randrange = rng.randrange
    min_wealth = _MIN_WEALTH

    for _ in range(n_trials):
        wealths = [1.0] * n_bps
        prev_arm = -1
        for row in return_matrix:
            arm = randrange(n_assets)
            one_plus_gross = 1.0 + float(row[arm])
            if prev_arm >= 0 and arm != prev_arm:
                for k in range(n_bps):
                    step = one_plus_gross * one_minus_costs[k]
                    wealths[k] *= step if step > min_wealth else min_wealth
            else:
                step = one_plus_gross if one_plus_gross > min_wealth else min_wealth
                for k in range(n_bps):
                    wealths[k] *= step
            prev_arm = arm
        for k in range(n_bps):
            result_lists[k].append(wealths[k] - 1.0)

    return results


@dataclass(frozen=True)
class CostModel:
    """Institutional microstructure transaction-cost and short-financing model.

    Per-rebalance cost fraction on day ``t >= 1`` combines:
      - Proportional one-way fee: ``turnover_t * linear_bps / 10_000``
      - Volatility-scaled half-spread:
        ``sum_i half_spread_vol_mult * sigma_{t,i} * |w_{t,i} - w_{t,i}^{drift}|``
      - Square-root market impact:
        ``sum_i impact_vol_mult * sigma_{t,i} * sqrt(rho_i) * |w_{t,i} - w_{t,i}^{drift}|^{3/2}``

    where ``sigma_{t,i}`` is strictly causal EWMA daily asset volatility computed from
    ``returns[0..t-1]`` only, and ``rho_i = AUM / ADV_i`` is the asset's participation
    ratio (``adv_ratios_by_ticker[ticker]`` when provided, else ``aum_to_adv``).
    For opt-in long-short strategies (``allow_short=True``), daily short borrow carry is
    deducted from gross return as ``(sum_i max(0, -w_{t,i})) * short_borrow_bps / (10_000 * 252)``.
    Day 0 incurs zero transaction cost, and total daily trading cost is capped below ``0.99``.
    """

    linear_bps: float = 0.0
    half_spread_vol_mult: float = 0.0
    impact_vol_mult: float = 0.0
    aum_to_adv: float = 0.01
    adv_ratios_by_ticker: Mapping[str, float] | None = None
    vol_span: int = 20
    short_borrow_bps: float = 50.0

    def __post_init__(self) -> None:
        for field_name in (
            "linear_bps",
            "half_spread_vol_mult",
            "impact_vol_mult",
            "aum_to_adv",
            "short_borrow_bps",
        ):
            val = getattr(self, field_name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0, got {val!r}.")
        if self.vol_span < 2:
            raise ValueError(f"vol_span must be >= 2, got {self.vol_span!r}.")
        if self.adv_ratios_by_ticker is not None:
            for ticker, ratio in self.adv_ratios_by_ticker.items():
                if not math.isfinite(ratio) or ratio < 0.0:
                    raise ValueError(
                        f"adv_ratios_by_ticker[{ticker!r}] must be finite and >= 0, got {ratio!r}."
                    )

    @property
    def is_linear_only(self) -> bool:
        """Return True iff only the proportional linear_bps trading-cost term is active."""
        return self.half_spread_vol_mult == 0.0 and self.impact_vol_mult == 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize cost model parameters to a JSON-compatible dictionary."""
        return {
            "linear_bps": self.linear_bps,
            "half_spread_vol_mult": self.half_spread_vol_mult,
            "impact_vol_mult": self.impact_vol_mult,
            "aum_to_adv": self.aum_to_adv,
            "adv_ratios_by_ticker": (
                dict(self.adv_ratios_by_ticker)
                if self.adv_ratios_by_ticker is not None
                else None
            ),
            "vol_span": self.vol_span,
            "short_borrow_bps": self.short_borrow_bps,
        }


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
    is_linear_cost: bool = True
    execution_lag: int = 0
    borrow_costs: tuple[float, ...] = ()
    allow_short: bool = False


def _sanitize_weights(
    raw_weights: Sequence[float],
    n_assets: int,
    strategy_name: str,
    *,
    allow_short: bool = False,
    max_gross_leverage: float = 1.0,
) -> list[float]:
    if len(raw_weights) != n_assets:
        raise ValueError(
            f"Strategy {strategy_name!r} returned {len(raw_weights)} weights, "
            f"expected {n_assets}."
        )
    weights = [float(w) for w in raw_weights]
    if not allow_short:
        if any(not math.isfinite(w) or w < -1e-9 for w in weights):
            raise ValueError(f"Strategy {strategy_name!r} produced invalid weights: {weights!r}")
        weights = [max(0.0, w) for w in weights]
        total_w = sum(weights)
        if total_w > 1.0 + 1e-6:
            raise ValueError(
                f"Strategy {strategy_name!r} weights sum to {total_w:.6f} > 1.0 "
                "(unlevered required)."
            )
        if total_w > 1.0:
            weights = [w / total_w for w in weights]
        return weights

    if any(not math.isfinite(w) for w in weights):
        raise ValueError(f"Strategy {strategy_name!r} produced non-finite weights: {weights!r}")
    gross_w = sum(abs(w) for w in weights)
    if gross_w > max_gross_leverage + 1e-6:
        raise ValueError(
            f"Strategy {strategy_name!r} gross leverage {gross_w:.6f} exceeds "
            f"max_gross_leverage={max_gross_leverage:.6f}."
        )
    if gross_w > max_gross_leverage and gross_w > 0.0:
        scale = max_gross_leverage / gross_w
        weights = [w * scale for w in weights]
    return weights


def _advance_portfolio_step(
    *,
    weights: Sequence[float],
    row: Sequence[float],
    day_cash_ret: float,
    drifted_w: Sequence[float] | None,
    drifted_cash: float,
    active_cost: CostModel,
    cost_rate: float,
    is_linear_cost: bool,
    ewma_asset_var: Sequence[float] | None,
    sqrt_adv_ratios: Sequence[float],
    allow_short: bool = False,
    trading_days: int = 252,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    list[float],
    float,
    int,
]:
    """Advance one strictly causal self-financing portfolio step (shared by backtest & WF).

    Returns ``(cash_w, turnover, tx_cost, borrow_cost, gross_ret, net_ret,
    next_drifted_w, next_drifted_cash, best_idx)``.

    For ``allow_short=False``, all floating-point operations preserve exact long-only
    v6 parity. For ``allow_short=True``, implements cash-collateralized self-financing
    accounting with cash balance ``c_t = 1 - sum_i w_{t,i}`` (free cash plus short-sale
    collateral proceeds), daily short-borrow carry ``b_t = (sum_i max(0, -w_{t,i})) *
    short_borrow_bps / (10_000 * trading_days)``, exact drifted conservation
    ``sum_i w_drift_i + c_drift == 1.0``, and a wealth liquidation absorber
    (``gross_ret, net_ret >= -1.0 + 1e-6``) so downstream e-processes remain well-defined.
    """
    n_assets = len(weights)
    cash_w = (1.0 - sum(weights)) if allow_short else max(0.0, 1.0 - sum(weights))

    # 1. One-way turnover and microstructure transaction cost against drifted weights.
    if drifted_w is None:
        turnover = 0.0
        tx_cost = 0.0
    else:
        asset_diff = sum(abs(w - dw) for w, dw in zip(weights, drifted_w, strict=True))
        turnover = 0.5 * (asset_diff + abs(cash_w - drifted_cash))
        linear_cost = turnover * cost_rate
        if is_linear_cost or ewma_asset_var is None:
            tx_cost = linear_cost
        else:
            spread_cost = 0.0
            impact_cost = 0.0
            for idx, (w_i, dw_i) in enumerate(zip(weights, drifted_w, strict=True)):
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

    # 2. Realized gross return (including self-financing cash rebate and short borrow) & net.
    if allow_short:
        short_gross = sum(-w for w in weights if w < 0.0)
        borrow_cost = (
            short_gross * active_cost.short_borrow_bps / (10_000.0 * float(trading_days))
        )
        raw_gross_ret = (
            sum(w * r for w, r in zip(weights, row, strict=True))
            + cash_w * day_cash_ret
            - borrow_cost
        )
    else:
        borrow_cost = 0.0
        raw_gross_ret = (
            sum(w * r for w, r in zip(weights, row, strict=True))
            + cash_w * day_cash_ret
        )

    gross_ret = raw_gross_ret if raw_gross_ret >= _MIN_GROSS_RET else _MIN_GROSS_RET
    raw_net_ret = (1.0 + gross_ret) * (1.0 - tx_cost) - 1.0
    net_ret = raw_net_ret if raw_net_ret >= _MIN_GROSS_RET else _MIN_GROSS_RET

    # 3. Self-financing drifted weights & cash entering day t + 1 (sum_i w_d + c_d == 1.0).
    denom = 1.0 + gross_ret
    if denom > _MIN_WEALTH and raw_gross_ret >= _MIN_GROSS_RET:
        next_drifted_w = [w * (1.0 + r) / denom for w, r in zip(weights, row, strict=True)]
        next_drifted_cash = (
            (cash_w * (1.0 + day_cash_ret) - borrow_cost) / denom
            if allow_short
            else (cash_w * (1.0 + day_cash_ret) / denom)
        )
    else:
        next_drifted_w = [0.0] * n_assets
        next_drifted_cash = 1.0

    best_idx = (
        max(range(n_assets), key=lambda i: abs(weights[i]))
        if allow_short
        else max(range(n_assets), key=weights.__getitem__)
    )
    return (
        cash_w,
        turnover,
        tx_cost,
        borrow_cost,
        gross_ret,
        net_ret,
        next_drifted_w,
        next_drifted_cash,
        best_idx,
    )


def run_portfolio_backtest(
    strategy: PortfolioStrategy,
    dataset: AlignedStockDataset,
    *,
    cost_bps: float = 0.0,
    cost_model: CostModel | None = None,
    execution_lag: int = 0,
    cash_daily_return: float | None = None,
) -> BacktestResult:
    """Execute a strictly causal portfolio backtest with drifted one-way turnover accounting.

    One-way turnover on rebalance day ``t >= 1`` is:
        ``0.5 * (sum_i |w_{t, i} - w_drifted_{t-1, i}| + |c_t - c_drifted_{t-1}|)``
    which identically equals ``max(Buys, Sells)`` for both long-only and cash-collateralized
    long-short portfolios. By default, proportional transaction cost is
    ``turnover * cost_bps / 10_000``; pass a :class:`CostModel` to include causal
    volatility-scaled half-spread, square-root market impact, and custom short borrow rate.

    Strategies opting into shorting expose ``supports_short = True`` and
    ``max_gross_leverage`` (default ``1.0``, 100% cash-collateralized). Long-only strategies
    (``supports_short = False``) execute with exact v6 floating-point invariance.

    When ``execution_lag > 0``, the strategy still selects weights strictly before day ``t``
    returns, but trade execution is delayed by ``execution_lag`` trading days while holding
    the deterministic Day-0 prior ``target_w[0]`` during ``t = 0..execution_lag`` (no
    artificial Day-1 entry cost, preserving ``n_periods`` alignment).

    Cash sleeve yield on day ``t`` uses explicit ``cash_daily_return`` if provided,
    otherwise ``dataset.risk_free_returns[t]`` when present, else ``0.0``. When an explicit
    or dataset risk-free series is active, cash-aware wrappers implementing
    ``set_cash_daily_return(rf_t)`` receive day ``t``'s realized cash yield strictly
    **after** ``select_weights()`` and immediately before ``strategy.update(row)``.
    """
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps!r}.")
    if execution_lag < 0:
        raise ValueError(f"execution_lag must be >= 0, got {execution_lag!r}.")
    if cash_daily_return is not None and not math.isfinite(cash_daily_return):
        raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")

    if cost_model is not None:
        if cost_bps != 0.0 and abs(cost_model.linear_bps - cost_bps) > 1e-12:
            raise ValueError(
                f"Conflicting linear cost rates: cost_bps={cost_bps!r} vs "
                f"cost_model.linear_bps={cost_model.linear_bps!r}."
            )
        active_cost = cost_model
    else:
        active_cost = CostModel(linear_bps=cost_bps)

    allow_short = bool(getattr(strategy, "supports_short", False))
    max_gross_leverage = float(getattr(strategy, "max_gross_leverage", 1.0))
    if not math.isfinite(max_gross_leverage) or max_gross_leverage <= 0.0:
        raise ValueError(
            f"Strategy {strategy.name!r} has invalid max_gross_leverage={max_gross_leverage!r}."
        )

    n_assets = dataset.n_assets
    cost_rate = active_cost.linear_bps / 10_000.0
    is_linear_cost = active_cost.is_linear_only
    strategy.reset(n_assets)

    rf_series = dataset.risk_free_returns
    has_explicit_rf = cash_daily_return is not None or rf_series is not None

    # Precompute per-asset sqrt(AUM / ADV_i) ratios and causal EWMA volatility state.
    adv_lookup = (
        {k.strip().upper(): float(v) for k, v in active_cost.adv_ratios_by_ticker.items()}
        if active_cost.adv_ratios_by_ticker is not None
        else {}
    )
    sqrt_adv_ratios = [
        math.sqrt(adv_lookup.get(ticker.upper(), active_cost.aum_to_adv))
        for ticker in dataset.tickers
    ]
    ewma_alpha = 2.0 / float(active_cost.vol_span + 1)
    ewma_asset_var: list[float] | None = None

    pending_targets: deque[list[float]] = deque()
    weights_history: list[tuple[float, ...]] = []
    cash_weights: list[float] = []
    gross_returns: list[float] = []
    net_returns: list[float] = []
    turnovers: list[float] = []
    transaction_costs: list[float] = []
    borrow_costs: list[float] = []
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

        # 1. Decision strictly before observing day t returns (and rf_t).
        target_weights = _sanitize_weights(
            strategy.select_weights(),
            n_assets,
            strategy.name,
            allow_short=allow_short,
            max_gross_leverage=max_gross_leverage,
        )
        if execution_lag == 0:
            weights = target_weights
        else:
            pending_targets.append(target_weights)
            weights = (
                pending_targets.popleft()
                if len(pending_targets) > execution_lag
                else pending_targets[0]
            )

        # 2-4. Shared self-financing accounting step (turnover, tx, borrow, return, drift).
        (
            cash_w,
            turnover,
            tx_cost,
            borrow_cost,
            gross_ret,
            net_ret,
            drifted_w,
            drifted_cash,
            best_idx,
        ) = _advance_portfolio_step(
            weights=weights,
            row=row,
            day_cash_ret=day_cash_ret,
            drifted_w=drifted_w,
            drifted_cash=drifted_cash,
            active_cost=active_cost,
            cost_rate=cost_rate,
            is_linear_cost=is_linear_cost,
            ewma_asset_var=ewma_asset_var,
            sqrt_adv_ratios=sqrt_adv_ratios,
            allow_short=allow_short,
        )

        gross_wealth = max(_MIN_WEALTH, gross_wealth * (1.0 + gross_ret))
        net_wealth = max(_MIN_WEALTH, net_wealth * (1.0 + net_ret))

        if not is_linear_cost:
            if ewma_asset_var is None:
                ewma_asset_var = [float(r) * float(r) for r in row]
            else:
                one_minus = 1.0 - ewma_alpha
                ewma_asset_var = [
                    one_minus * v + ewma_alpha * (float(r) * float(r))
                    for v, r in zip(ewma_asset_var, row, strict=True)
                ]

        weights_history.append(tuple(weights))
        cash_weights.append(cash_w)
        gross_returns.append(gross_ret)
        net_returns.append(net_ret)
        turnovers.append(turnover)
        transaction_costs.append(tx_cost)
        borrow_costs.append(borrow_cost)
        cum_gross.append(gross_wealth - 1.0)
        cum_net.append(net_wealth - 1.0)
        chosen_assets.append(best_idx)

        # 5. Online update strictly AFTER day t return and risk-free yield realization.
        if has_explicit_rf:
            set_cash_fn = getattr(strategy, "set_cash_daily_return", None)
            if callable(set_cash_fn):
                set_cash_fn(day_cash_ret)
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
        is_linear_cost=is_linear_cost,
        execution_lag=execution_lag,
        borrow_costs=tuple(borrow_costs),
        allow_short=allow_short,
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
    newey_west_t_stat_vs_ew: float | None = None
    newey_west_p_value_vs_ew: float | None = None
    bh_q_value_vs_ew: float | None = None
    by_q_value_vs_ew: float | None = None
    probabilistic_sharpe_ratio: float | None = None
    deflated_sharpe_ratio: float | None = None
    effective_trials: float | None = None
    e_value_vs_ew: float | None = None
    max_e_value_vs_ew: float | None = None
    ebh_q_value_vs_ew: float | None = None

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
    nw_t: float | None = None
    nw_p: float | None = None
    e_val_vs_ew: float | None = None
    max_e_val_vs_ew: float | None = None
    if equal_weight_result is not None:
        e_res = numeraire_betting_e_process(
            net_rets,
            equal_weight_result.net_returns,
            mode="ratio",
        )
        e_val_vs_ew = e_res.e_value
        max_e_val_vs_ew = e_res.max_e_value
        if n >= 2:
            ew_return = equal_weight_result.cumulative_net_returns[-1]
            excess_vs_ew = cum_net - ew_return
            paired_t, paired_p = paired_t_test(net_rets, equal_weight_result.net_returns)
            nw_t, nw_p = newey_west_paired_t_test(net_rets, equal_weight_result.net_returns)

    psr_val = probabilistic_sharpe_ratio(
        net_rets,
        sr_benchmark_daily=0.0,
        risk_free_returns=resolved_rf,
        risk_free_annual=risk_free_annual,
        trading_days=trading_days,
        adjust_autocorrelation=True,
    )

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
        newey_west_t_stat_vs_ew=nw_t,
        newey_west_p_value_vs_ew=nw_p,
        probabilistic_sharpe_ratio=psr_val,
        e_value_vs_ew=e_val_vs_ew,
        max_e_value_vs_ew=max_e_val_vs_ew,
    )


def apply_multiple_testing_adjustments(
    results: Sequence[BacktestResult],
    metrics_list: Sequence[PortfolioMetrics],
    *,
    benchmark_name: str = "equal_weight",
    trading_days: int = 252,
    risk_free_annual: float = 0.0,
) -> list[PortfolioMetrics]:
    """Populate family-level DSR (using ``N_eff``), BH/BY FDR q-values, and e-BH q-values.

    Excludes ``benchmark_name`` from the tested hypothesis set (``m = K - 1``) so
    the passive reference strategy never inflates false-discovery adjustments.
    """
    if len(results) != len(metrics_list):
        raise ValueError(
            f"results ({len(results)}) and metrics_list ({len(metrics_list)}) must match."
        )
    if not results:
        return []

    tested_indices = [
        idx
        for idx, m in enumerate(metrics_list)
        if m.strategy_name != benchmark_name
    ]
    if not tested_indices:
        return list(metrics_list)

    tested_returns = [results[idx].net_returns for idx in tested_indices]
    n_eff = effective_independent_trials(tested_returns)

    # Compute cross-sectional variance of daily Sharpe ratios across tested strategies.
    daily_srs: list[float] = []
    sqrt_td = math.sqrt(float(trading_days))
    for idx in tested_indices:
        daily_srs.append(metrics_list[idx].sharpe_ratio / sqrt_td)

    if len(daily_srs) >= 2:
        mean_sr = sum(daily_srs) / float(len(daily_srs))
        sr_var_daily = sum((s - mean_sr) ** 2 for s in daily_srs) / float(len(daily_srs) - 1)
    else:
        sr_var_daily = 0.0

    # Collect Newey-West HAC p-values (fallback to IID paired p-value) for non-benchmark tests.
    fdr_indices: list[int] = []
    raw_p_vals: list[float] = []
    for idx in tested_indices:
        m = metrics_list[idx]
        p_val = (
            m.newey_west_p_value_vs_ew
            if m.newey_west_p_value_vs_ew is not None
            else m.paired_p_value_vs_ew
        )
        if p_val is not None:
            fdr_indices.append(idx)
            raw_p_vals.append(p_val)

    bh_map: dict[int, float] = {}
    by_map: dict[int, float] = {}
    if raw_p_vals:
        bh_vals = adjust_p_values_fdr(raw_p_vals, method="bh")
        by_vals = adjust_p_values_fdr(raw_p_vals, method="by")
        for idx, q_bh, q_by in zip(fdr_indices, bh_vals, by_vals, strict=True):
            bh_map[idx] = q_bh
            by_map[idx] = q_by

    # Collect one-sided Numeraire e-values for non-benchmark hypotheses -> Wang-Ramdas e-BH.
    ebh_indices: list[int] = []
    raw_e_vals: list[float] = []
    for idx in tested_indices:
        e_val = metrics_list[idx].e_value_vs_ew
        if e_val is not None:
            ebh_indices.append(idx)
            raw_e_vals.append(e_val)

    ebh_map: dict[int, float] = {}
    if raw_e_vals:
        ebh_vals = adjust_e_values_ebh(raw_e_vals)
        for idx, q_ebh in zip(ebh_indices, ebh_vals, strict=True):
            ebh_map[idx] = q_ebh

    updated: list[PortfolioMetrics] = []
    for idx, m in enumerate(metrics_list):
        if m.strategy_name == benchmark_name:
            updated.append(
                replace(
                    m,
                    effective_trials=n_eff,
                    deflated_sharpe_ratio=m.probabilistic_sharpe_ratio,
                )
            )
            continue

        res = results[idx]
        dsr_val = deflated_sharpe_ratio(
            res.net_returns,
            sr_variance_daily=sr_var_daily,
            n_trials_eff=n_eff,
            risk_free_returns=res.risk_free_returns,
            risk_free_annual=risk_free_annual,
            trading_days=trading_days,
            adjust_autocorrelation=True,
        )
        updated.append(
            replace(
                m,
                bh_q_value_vs_ew=bh_map.get(idx),
                by_q_value_vs_ew=by_map.get(idx),
                ebh_q_value_vs_ew=ebh_map.get(idx),
                deflated_sharpe_ratio=dsr_val,
                effective_trials=n_eff,
            )
        )
    return updated
