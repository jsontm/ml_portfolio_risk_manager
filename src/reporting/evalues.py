"""Anytime-valid sequential inference: Numeraire betting e-processes, e-BH, and e-detectors.

All routines use Python 3.10+ standard library only (zero external runtime dependencies):
  - :func:`numeraire_betting_e_process`: exact nonnegative test supermartingale on
    relative excess returns ``Y_s = (1 + r_s^strat) / (1 + r_s^bench) - 1 > -1`` under
    the financial numeraire / growth-optimality null
    ``H_0^num: E[(1 + r_s^strat) / (1 + r_s^bench) | F_{s-1}] <= 1``.
    Requires zero symmetry, boundedness, or clipping assumptions, remaining strictly
    valid under heavy-tailed, negatively skewed equity returns.
  - :func:`block_symmetric_e_process`: secondary diagnostic applying a predictable
    self-normalized de la Pena e-process to non-overlapping multi-day excess return
    blocks; explicitly restricted to the conditional-symmetry null ``H_0^sym`` and
    reporting block sample skewness so skewness violations are surfaced transparently.
  - :func:`adjust_e_values_ebh`: exact Wang & Ramdas (JRSS-B 2022) one-sided ``e-BH``
    false-discovery-rate q-values valid under arbitrary dependence among hypotheses.
  - :func:`e_cusum_detector`, :func:`e_sr_detector`, and bounded/numeraire builders:
    exact O(1)-per-step nonparametric sequential changepoint e-detectors
    (Shin, Ramdas & Rinaldo, 2024) with valid uniform convex mixture averaging
    guaranteeing finite-sample ``E_P[N] >= threshold`` (ARL >= 1/alpha) under
    arbitrary serial dependence and GARCH volatility clustering.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

_MIN_WEALTH_REL = 1e-12


@dataclass(frozen=True)
class EProcessResult:
    """Summary of an anytime-valid sequential e-process test."""

    e_value: float
    max_e_value: float
    anytime_p_value: float
    n_steps: int
    null_hypothesis: str
    sample_skewness: float | None = None
    log10_trace: tuple[float, ...] | None = None


@dataclass(frozen=True)
class EDetectorResult:
    """Summary of a nonparametric sequential changepoint e-detector (e-CUSUM or e-SR)."""

    detector_type: Literal["e_cusum", "e_sr"]
    threshold: float
    max_value: float
    final_value: float
    first_alarm_index: int | None
    first_alarm_date: str | None
    alarm_count: int
    n_steps: int
    null_hypothesis: str
    log10_trace: tuple[float, ...] | None = None


def _logsumexp(values: Sequence[float]) -> float:
    max_v = max(values)
    if math.isinf(max_v):
        return max_v
    total = sum(math.exp(v - max_v) for v in values)
    return max_v + math.log(total)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def numeraire_betting_e_process(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    mode: Literal["ratio", "mixture"] = "ratio",
    bet_grid: Sequence[float] = (0.25, 0.50, 0.75, 1.0),
    return_trace: bool = False,
) -> EProcessResult:
    """Compute an exact anytime-valid Numeraire Betting E-Process vs ``benchmark_returns``.

    For each period ``s = 1..T``, forms the relative excess return:
        ``Y_s = (1 + r_s^strat) / (1 + r_s^bench) - 1`` in ``(-1, +inf)``.

    Under ``H_0^num: E[Y_s | F_{s-1}] <= 0``, for every fixed bet ``lam in [0, 1]`` the
    wealth factor ``1 + lam * Y_s = (1 - lam) + lam * (1 + r_s^strat)/(1 + r_s^bench)``
    is strictly positive almost surely with conditional expectation ``<= 1``. Hence both:
      - ``mode="ratio"`` (``lam = 1.0``): exact telescoping wealth ratio
        ``E_t = W_t^strat / W_t^bench``, and
      - ``mode="mixture"``: uniform convex mixture over ``lam in bet_grid subset [0, 1]``
    are exact nonnegative test supermartingales satisfying Ville's inequality
    ``P(sup_t E_t >= 1 / alpha) <= alpha`` for all skewed, heavy-tailed distributions
    without clipping or variance assumptions.
    """
    n = len(strategy_returns)
    if n == 0 or len(benchmark_returns) != n:
        raise ValueError(
            "strategy_returns and benchmark_returns must be non-empty and equal length."
        )
    if mode not in {"ratio", "mixture"}:
        raise ValueError(f"mode must be 'ratio' or 'mixture', got {mode!r}.")

    if mode == "ratio":
        lambdas: tuple[float, ...] = (1.0,)
    else:
        lambdas = tuple(float(lam) for lam in bet_grid)
        if not lambdas or any(not math.isfinite(lam) or not (0.0 <= lam <= 1.0) for lam in lambdas):
            raise ValueError(
                f"bet_grid must be non-empty finite values in [0, 1], got {bet_grid!r}."
            )

    k = len(lambdas)
    log_k = math.log(float(k))
    log_wealth = [0.0] * k
    max_log_e = 0.0
    trace: list[float] | None = [] if return_trace else None
    inv_ln10 = 1.0 / math.log(10.0)

    for r_s, r_b in zip(strategy_returns, benchmark_returns, strict=True):
        rs = float(r_s)
        rb = float(r_b)
        if not (math.isfinite(rs) and math.isfinite(rb)):
            raise ValueError(f"Returns must be finite, got strategy={r_s!r}, benchmark={r_b!r}.")
        if rs <= -1.0 or rb <= -1.0:
            raise ValueError(
                f"Simple returns must be strictly > -1.0, got strategy={rs!r}, benchmark={rb!r}."
            )

        y_s = (1.0 + rs) / (1.0 + rb) - 1.0
        for idx, lam in enumerate(lambdas):
            factor = max(_MIN_WEALTH_REL, 1.0 + lam * y_s)
            log_wealth[idx] += math.log(factor)

        log_e = log_wealth[0] if k == 1 else (_logsumexp(log_wealth) - log_k)
        if log_e > max_log_e:
            max_log_e = log_e
        if trace is not None:
            trace.append(log_e * inv_ln10)

    final_log_e = log_wealth[0] if k == 1 else (_logsumexp(log_wealth) - log_k)
    e_val = math.exp(min(700.0, final_log_e))
    max_e = math.exp(min(700.0, max_log_e))
    anytime_p = min(1.0, 1.0 / max(1.0, max_e))

    return EProcessResult(
        e_value=e_val,
        max_e_value=max_e,
        anytime_p_value=anytime_p,
        n_steps=n,
        null_hypothesis="numeraire_growth_optimality",
        sample_skewness=None,
        log10_trace=tuple(trace) if trace is not None else None,
    )


def _sample_skewness(values: Sequence[float]) -> float | None:
    n = len(values)
    if n < 3:
        return None
    mean = sum(values) / float(n)
    m2 = sum((v - mean) ** 2 for v in values) / float(n)
    if m2 <= 1e-24:
        return 0.0
    m3 = sum((v - mean) ** 3 for v in values) / float(n)
    return float(m3 / (m2 ** 1.5))


def block_symmetric_e_process(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    block_size: int = 5,
    max_bet_sigma: float = 0.5,
    return_trace: bool = False,
) -> EProcessResult:
    """Secondary diagnostic: self-normalized de la Pena e-process on multi-day return blocks.

    .. warning::
       This e-process tests the **conditional symmetry null**
       ``H_0^sym: B_k =^d -B_k | F_{k-1}`` (or symmetric around ``<= 0``), **NOT** the
       general mean null ``E[B_k | F_{k-1}] <= 0``. Negatively skewed zero-mean excess
       returns violate ``E[exp(lam * B - 0.5 * lam^2 * B^2)] <= 1``; always inspect
       ``sample_skewness`` and prefer :func:`numeraire_betting_e_process` for general
       anytime-valid alpha testing and ``e-BH`` FDR control.
    """
    n = len(strategy_returns)
    if n == 0 or len(benchmark_returns) != n:
        raise ValueError(
            "strategy_returns and benchmark_returns must be non-empty and equal length."
        )
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size!r}.")
    if not math.isfinite(max_bet_sigma) or max_bet_sigma <= 0.0:
        raise ValueError(f"max_bet_sigma must be finite and > 0, got {max_bet_sigma!r}.")

    diffs: list[float] = []
    for r_s, r_b in zip(strategy_returns, benchmark_returns, strict=True):
        rs = float(r_s)
        rb = float(r_b)
        if not (math.isfinite(rs) and math.isfinite(rb)):
            raise ValueError(f"Returns must be finite, got strategy={r_s!r}, benchmark={r_b!r}.")
        diffs.append(rs - rb)

    n_blocks = n // block_size
    if n_blocks == 0:
        return EProcessResult(
            e_value=1.0,
            max_e_value=1.0,
            anytime_p_value=1.0,
            n_steps=0,
            null_hypothesis="conditional_symmetry_blocks",
            sample_skewness=None,
            log10_trace=() if return_trace else None,
        )

    blocks = [
        sum(diffs[idx * block_size : (idx + 1) * block_size]) for idx in range(n_blocks)
    ]
    skew = _sample_skewness(blocks)

    # Strictly predictable empirical-Kelly/ONS bet lambda_k computed from blocks 0..k-1 only.
    sum_b = 0.0
    sum_b2 = 0.0
    log_e = 0.0
    max_log_e = 0.0
    trace: list[float] | None = [] if return_trace else None
    inv_ln10 = 1.0 / math.log(10.0)

    for step_idx, b_k in enumerate(blocks):
        if step_idx < 2 or sum_b2 <= 1e-24:
            lam_k = 0.0
        else:
            rms = math.sqrt(sum_b2 / float(step_idx))
            lam_cap = max_bet_sigma / max(1e-12, rms)
            raw_lam = max(0.0, sum_b / sum_b2)
            lam_k = min(lam_cap, raw_lam)

        log_e += lam_k * b_k - 0.5 * (lam_k * b_k) ** 2
        if log_e > max_log_e:
            max_log_e = log_e
        if trace is not None:
            trace.append(log_e * inv_ln10)

        sum_b += b_k
        sum_b2 += b_k * b_k

    e_val = math.exp(min(700.0, max(-700.0, log_e)))
    max_e = math.exp(min(700.0, max_log_e))
    anytime_p = min(1.0, 1.0 / max(1.0, max_e))

    return EProcessResult(
        e_value=e_val,
        max_e_value=max_e,
        anytime_p_value=anytime_p,
        n_steps=n_blocks,
        null_hypothesis="conditional_symmetry_blocks",
        sample_skewness=skew,
        log10_trace=tuple(trace) if trace is not None else None,
    )


def adjust_e_values_ebh(e_values: Sequence[float]) -> list[float]:
    """Compute Wang & Ramdas (JRSS-B 2022) ``e-BH`` FDR-adjusted q-values.

    Controls the False Discovery Rate at level ``alpha`` under **arbitrary dependence**
    across all ``m`` tested hypotheses (no Benjamini-Yekutieli harmonic penalty required).
    Given e-values sorted descending ``e_(1) >= ... >= e_(m)``, the ``e-BH`` q-value at
    rank ``k`` (1-indexed) is the smallest FDR level ``alpha`` at which hypothesis ``(k)``
    is rejected:
        ``q_(k)^{e-BH} = min(1.0, min_{j >= k} m / (j * e_(j)))``.
    """
    m = len(e_values)
    if m == 0:
        return []

    clean: list[float] = []
    for val in e_values:
        fv = float(val)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"All e-values must be finite and >= 0, got {val!r}.")
        clean.append(fv)

    order = sorted(range(m), key=clean.__getitem__, reverse=True)
    adjusted = [1.0] * m
    running_min = 1.0
    m_f = float(m)

    for rank in range(m, 0, -1):
        orig_idx = order[rank - 1]
        e_val = clean[orig_idx]
        raw_q = (m_f / (float(rank) * e_val)) if e_val > 0.0 else 1.0
        running_min = min(running_min, raw_q)
        adjusted[orig_idx] = min(1.0, max(0.0, running_min))

    return adjusted


def _normalize_e_factor_rows(
    e_factors: Sequence[float] | Sequence[Sequence[float]],
) -> list[tuple[float, ...]]:
    """Coerce 1D scalar or 2D grid e-factors into validated nonnegative rows of uniform width."""
    if not e_factors:
        raise ValueError("e_factors must be non-empty.")
    first = e_factors[0]
    rows: list[tuple[float, ...]] = []
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
        width = len(first)
        if width == 0:
            raise ValueError("Each e-factor grid row must be non-empty.")
        for raw_row in e_factors:
            if not isinstance(raw_row, Sequence) or isinstance(raw_row, (str, bytes)):
                raise TypeError("Cannot mix scalar and sequence rows in e_factors.")
            if len(raw_row) != width:
                raise ValueError(
                    f"All e_factor grid rows must have equal length {width}, got {len(raw_row)}."
                )
            clean_row: list[float] = []
            for val in raw_row:
                fv = float(val)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"All e-factors must be finite and >= 0, got {val!r}.")
                clean_row.append(fv)
            rows.append(tuple(clean_row))
    else:
        for scalar_item in e_factors:
            if isinstance(scalar_item, Sequence):
                raise TypeError("Cannot mix scalar and sequence rows in e_factors.")
            fv = float(scalar_item)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"All e-factors must be finite and >= 0, got {scalar_item!r}.")
            rows.append((fv,))
    return rows


def _run_e_detector_rows(
    rows: Sequence[tuple[float, ...]],
    *,
    detector_type: Literal["e_cusum", "e_sr"],
    threshold: float,
    dates: Sequence[str] | None,
    null_hypothesis: str,
    return_trace: bool,
) -> EDetectorResult:
    """Run exact log-space convex-averaged e-CUSUM or e-SR over validated e-factor rows.

    Each column ``k = 1..K`` evolves its own Shiryaev-Roberts / CUSUM e-detector:
      - ``e_sr``: ``R_{t,k} = (R_{t-1,k} + 1) * Lambda_{t,k}``, ``R_{0,k} = 0``
      - ``e_cusum``: ``C_{t,k} = max(C_{t-1,k}, 1) * Lambda_{t,k}``, ``C_{0,k} = 0``

    Combining grid members by **uniform convex averaging** ``M_t = (1/K) * sum_k M_{t,k}``
    (never ``max_k``) preserves the supermartingale property of ``R_t - t`` and guarantees
    the exact finite-sample average-run-length bound ``E_P[N] >= threshold`` (ARL >= 1/alpha)
    under arbitrary serial dependence, heteroskedasticity, and non-Gaussian tails
    (Shin, Ramdas & Rinaldo, 2024).
    """
    n = len(rows)
    if n == 0:
        raise ValueError("e_factors must be non-empty.")
    if detector_type not in {"e_cusum", "e_sr"}:
        raise ValueError(f"detector_type must be 'e_cusum' or 'e_sr', got {detector_type!r}.")
    if not math.isfinite(threshold) or threshold <= 1.0:
        raise ValueError(f"threshold must be finite and > 1.0, got {threshold!r}.")
    if dates is not None and len(dates) != n:
        raise ValueError(f"dates length ({len(dates)}) must match e_factors length ({n}).")

    k = len(rows[0])
    log_k = math.log(float(k))
    log_threshold = math.log(threshold)
    inv_ln10 = 1.0 / math.log(10.0)

    # Initial states: C_0 = 0 (max(C_0, 1) = 1 -> log 0.0), R_0 = 0 (log -inf).
    log_states = [0.0] * k if detector_type == "e_cusum" else [-math.inf] * k

    max_log_m = -math.inf
    final_log_m = -math.inf
    first_alarm_idx: int | None = None
    alarm_count = 0
    trace: list[float] | None = [] if return_trace else None

    for idx, row in enumerate(rows):
        for j, factor in enumerate(row):
            if factor <= 0.0:
                log_states[j] = -math.inf
            else:
                log_f = math.log(factor)
                if detector_type == "e_cusum":
                    prev = log_states[j]
                    log_states[j] = (prev if prev > 0.0 else 0.0) + log_f
                else:
                    log_states[j] = _logaddexp(log_states[j], 0.0) + log_f

        log_mix = log_states[0] if k == 1 else (_logsumexp(log_states) - log_k)
        final_log_m = log_mix
        if log_mix > max_log_m:
            max_log_m = log_mix
        if log_mix >= log_threshold:
            alarm_count += 1
            if first_alarm_idx is None:
                first_alarm_idx = idx
        if trace is not None:
            if math.isinf(log_mix) and log_mix < 0.0:
                trace.append(-12.0)
            else:
                trace.append(max(-12.0, min(300.0, log_mix * inv_ln10)))

    def _safe_exp(log_val: float) -> float:
        if math.isinf(log_val) and log_val < 0.0:
            return 0.0
        return math.exp(min(700.0, log_val))

    first_date = (
        str(dates[first_alarm_idx])
        if (first_alarm_idx is not None and dates is not None)
        else None
    )
    return EDetectorResult(
        detector_type=detector_type,
        threshold=float(threshold),
        max_value=_safe_exp(max_log_m),
        final_value=_safe_exp(final_log_m),
        first_alarm_index=first_alarm_idx,
        first_alarm_date=first_date,
        alarm_count=alarm_count,
        n_steps=n,
        null_hypothesis=null_hypothesis,
        log10_trace=tuple(trace) if trace is not None else None,
    )


def e_cusum_detector(
    e_factors: Sequence[float] | Sequence[Sequence[float]],
    *,
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    null_hypothesis: str = "generic_e_factor_null",
    return_trace: bool = False,
) -> EDetectorResult:
    """Compute a nonparametric sequential ``e-CUSUM`` changepoint detector.

    Supports both scalar sequences ``Lambda_t`` and 2D grids ``Lambda_{t,1..K}``,
    combining grid members via valid uniform convex averaging ``(1/K) * sum_k C_{t,k}``
    so ``E_P[N] >= threshold`` holds without parametric or independence assumptions.
    """
    rows = _normalize_e_factor_rows(e_factors)
    return _run_e_detector_rows(
        rows,
        detector_type="e_cusum",
        threshold=threshold,
        dates=dates,
        null_hypothesis=null_hypothesis,
        return_trace=return_trace,
    )


def e_sr_detector(
    e_factors: Sequence[float] | Sequence[Sequence[float]],
    *,
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    null_hypothesis: str = "generic_e_factor_null",
    return_trace: bool = False,
) -> EDetectorResult:
    """Compute a nonparametric sequential Shiryaev-Roberts (``e-SR``) changepoint detector.

    Uses the exact recursion ``R_{t,k} = (R_{t-1,k} + 1) * Lambda_{t,k}`` with uniform
    convex averaging across grid members ``R_t = (1/K) * sum_k R_{t,k}``, guaranteeing
    ``E_P[N] >= threshold`` (ARL >= 1/alpha) under arbitrary dependence / GARCH dynamics.
    """
    rows = _normalize_e_factor_rows(e_factors)
    return _run_e_detector_rows(
        rows,
        detector_type="e_sr",
        threshold=threshold,
        dates=dates,
        null_hypothesis=null_hypothesis,
        return_trace=return_trace,
    )


def bounded_mean_e_detector(
    observations: Sequence[float],
    *,
    null_mean: float,
    detector: Literal["e_cusum", "e_sr"] = "e_sr",
    threshold: float = 500.0,
    bet_fractions: Sequence[float] = (0.05, 0.15, 0.30, 0.50, 0.75),
    dates: Sequence[str] | None = None,
    null_hypothesis: str = "bounded_mean_upper_null",
    return_trace: bool = False,
) -> EDetectorResult:
    """Test ``H_0: E[X_t | F_{t-1}] <= null_mean`` vs ``> null_mean`` for ``X_t in [0, 1]``.

    Constructs Waudby-Smith & Ramdas linear betting e-factors
    ``Lambda_{t,k} = 1 + lam_k * (X_t - null_mean)`` where
    ``lam_k = frac_k / null_mean in (0, 1 / null_mean)``. Every factor is strictly
    positive with ``E_P[Lambda_{t,k} | F_{t-1}] <= 1`` under ``H_0``, yielding fast
    changepoint detection (~25-60 steps) with exact finite-sample ARL control.
    """
    if not observations:
        raise ValueError("observations must be non-empty.")
    mu0 = float(null_mean)
    if not math.isfinite(mu0) or not (0.0 < mu0 < 1.0):
        raise ValueError(f"null_mean must be finite and in (0, 1), got {null_mean!r}.")
    fracs = tuple(float(f) for f in bet_fractions)
    if not fracs or any(not math.isfinite(f) or not (0.0 < f < 1.0) for f in fracs):
        raise ValueError(
            f"bet_fractions must be non-empty finite values in (0, 1), got {bet_fractions!r}."
        )

    lambdas = tuple(f / mu0 for f in fracs)
    rows: list[tuple[float, ...]] = []
    for raw_x in observations:
        x = float(raw_x)
        if not math.isfinite(x) or not (0.0 <= x <= 1.0):
            raise ValueError(f"All observations must be finite in [0, 1], got {raw_x!r}.")
        diff = x - mu0
        rows.append(tuple(max(0.0, 1.0 + lam * diff) for lam in lambdas))

    return _run_e_detector_rows(
        rows,
        detector_type=detector,
        threshold=threshold,
        dates=dates,
        null_hypothesis=null_hypothesis,
        return_trace=return_trace,
    )


def var_calibration_break_detector(
    losses: Sequence[float],
    predicted_vars: Sequence[float],
    *,
    alpha: float = 0.05,
    detector: Literal["e_cusum", "e_sr"] = "e_sr",
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    return_trace: bool = False,
) -> EDetectorResult:
    """Detect tail-risk VaR miscalibration when ``P(loss_t > VaR_t | F_{t-1}) > alpha``."""
    n = len(losses)
    if n == 0 or len(predicted_vars) != n:
        raise ValueError("losses and predicted_vars must be non-empty and equal length.")
    indicators: list[float] = []
    for loss_val, var_val in zip(losses, predicted_vars, strict=True):
        lv = float(loss_val)
        vv = float(var_val)
        if not math.isfinite(lv):
            raise ValueError(f"losses must be finite, got {loss_val!r}.")
        if math.isnan(vv):
            raise ValueError("predicted_vars cannot contain NaN.")
        indicators.append(1.0 if lv > vv else 0.0)

    return bounded_mean_e_detector(
        indicators,
        null_mean=alpha,
        detector=detector,
        threshold=threshold,
        dates=dates,
        null_hypothesis=f"var_exceedance_rate_le_{alpha:g}",
        return_trace=return_trace,
    )


def sign_alpha_decay_detector(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    detector: Literal["e_cusum", "e_sr"] = "e_sr",
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    return_trace: bool = False,
) -> EDetectorResult:
    """Detect strategy alpha decay via bounded sign underperformance ``I{r_strat < r_bench}``."""
    n = len(strategy_returns)
    if n == 0 or len(benchmark_returns) != n:
        raise ValueError(
            "strategy_returns and benchmark_returns must be non-empty and equal length."
        )
    indicators: list[float] = []
    for r_s, r_b in zip(strategy_returns, benchmark_returns, strict=True):
        rs = float(r_s)
        rb = float(r_b)
        if not (math.isfinite(rs) and math.isfinite(rb)):
            raise ValueError(
                f"Returns must be finite, got strategy={r_s!r}, benchmark={r_b!r}."
            )
        if rs < rb:
            indicators.append(1.0)
        elif rs > rb:
            indicators.append(0.0)
        else:
            indicators.append(0.5)

    return bounded_mean_e_detector(
        indicators,
        null_mean=0.50,
        detector=detector,
        threshold=threshold,
        dates=dates,
        null_hypothesis="sign_underperformance_le_0.5",
        return_trace=return_trace,
    )


def correlation_flip_e_detector(
    series_a: Sequence[float],
    series_b: Sequence[float],
    *,
    vol_half_life: float = 63.0,
    warmup: int = 21,
    vol_floor: float = 1e-4,
    null_mean: float = 0.50,
    detector: Literal["e_cusum", "e_sr"] = "e_sr",
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    return_trace: bool = False,
) -> EDetectorResult:
    """Detect positive co-movement regime flips (e.g. stock-bond correlation turning positive).

    At each day ``t``, standardizes returns strictly causally using prior EWMA volatility
    ``sigma_{a,t}, sigma_{b,t}`` estimated from days ``0..t-1``, forms the bounded
    co-movement observable:
        ``X_t = 0.5 * (1 + (z_{a,t} * z_{b,t}) / (1 + |z_{a,t} * z_{b,t}|)) in (0, 1)``
    and tests ``H_0: E[X_t | F_{t-1}] <= null_mean`` (default ``0.50``, non-positive
    co-movement) via :func:`bounded_mean_e_detector`.
    """
    n = len(series_a)
    if n == 0 or len(series_b) != n:
        raise ValueError("series_a and series_b must be non-empty and equal length.")
    if not math.isfinite(vol_half_life) or vol_half_life <= 0.0:
        raise ValueError(f"vol_half_life must be finite and > 0, got {vol_half_life!r}.")
    if warmup < 1:
        raise ValueError(f"warmup must be >= 1, got {warmup!r}.")
    if not math.isfinite(vol_floor) or vol_floor <= 0.0:
        raise ValueError(f"vol_floor must be finite and > 0, got {vol_floor!r}.")

    lam = 0.5 ** (1.0 / float(vol_half_life))
    one_minus_lam = 1.0 - lam
    var_a = 0.0
    var_b = 0.0
    obs: list[float] = []

    for idx, (raw_a, raw_b) in enumerate(zip(series_a, series_b, strict=True)):
        ra = float(raw_a)
        rb = float(raw_b)
        if not (math.isfinite(ra) and math.isfinite(rb)):
            raise ValueError(f"Inputs must be finite, got a={raw_a!r}, b={raw_b!r}.")

        if idx < warmup:
            obs.append(null_mean)
        else:
            sig_a = max(vol_floor, math.sqrt(max(0.0, var_a)))
            sig_b = max(vol_floor, math.sqrt(max(0.0, var_b)))
            prod = (ra / sig_a) * (rb / sig_b)
            bounded = 0.5 * (1.0 + prod / (1.0 + abs(prod)))
            obs.append(max(0.0, min(1.0, bounded)))

        # Strictly causal volatility update AFTER scoring day idx.
        if idx == 0:
            var_a = ra * ra
            var_b = rb * rb
        else:
            var_a = lam * var_a + one_minus_lam * (ra * ra)
            var_b = lam * var_b + one_minus_lam * (rb * rb)

    return bounded_mean_e_detector(
        obs,
        null_mean=null_mean,
        detector=detector,
        threshold=threshold,
        dates=dates,
        null_hypothesis="nonpositive_comovement_null",
        return_trace=return_trace,
    )


def reverse_numeraire_decay_detector(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    bet_grid: Sequence[float] = (0.25, 0.50, 0.75, 1.0),
    detector: Literal["e_cusum", "e_sr"] = "e_sr",
    threshold: float = 500.0,
    dates: Sequence[str] | None = None,
    return_trace: bool = False,
) -> EDetectorResult:
    """Detect growth-rate decay via exact reverse-numeraire e-factors without boundedness.

    Uses ``Y_tilde_t = (1 + r_bench) / (1 + r_strat) - 1 > -1`` with linear betting grid
    ``Lambda_{t,k} = 1 + lam_k * Y_tilde_t`` for ``lam_k in [0, 1]``. Exact under
    heavy-tailed returns; note that single-day wealth ratios have smaller per-step
    signal-to-noise than :func:`sign_alpha_decay_detector`, making this detector
    intentionally conservative against short drawdowns.
    """
    n = len(strategy_returns)
    if n == 0 or len(benchmark_returns) != n:
        raise ValueError(
            "strategy_returns and benchmark_returns must be non-empty and equal length."
        )
    lambdas = tuple(float(lam) for lam in bet_grid)
    if not lambdas or any(not math.isfinite(lam) or not (0.0 <= lam <= 1.0) for lam in lambdas):
        raise ValueError(
            f"bet_grid must be non-empty finite values in [0, 1], got {bet_grid!r}."
        )

    rows: list[tuple[float, ...]] = []
    for r_s, r_b in zip(strategy_returns, benchmark_returns, strict=True):
        rs = float(r_s)
        rb = float(r_b)
        if not (math.isfinite(rs) and math.isfinite(rb)):
            raise ValueError(
                f"Returns must be finite, got strategy={r_s!r}, benchmark={r_b!r}."
            )
        if rs <= -1.0 or rb <= -1.0:
            raise ValueError(
                f"Simple returns must be strictly > -1.0, got strategy={rs!r}, benchmark={rb!r}."
            )
        y_rev = (1.0 + rb) / (1.0 + rs) - 1.0
        rows.append(tuple(max(_MIN_WEALTH_REL, 1.0 + lam * y_rev) for lam in lambdas))

    return _run_e_detector_rows(
        rows,
        detector_type=detector,
        threshold=threshold,
        dates=dates,
        null_hypothesis="reverse_numeraire_growth_decay",
        return_trace=return_trace,
    )
