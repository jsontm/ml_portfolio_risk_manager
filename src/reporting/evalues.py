"""Anytime-valid sequential inference: Numeraire betting e-processes and e-BH FDR control.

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


def _logsumexp(values: Sequence[float]) -> float:
    max_v = max(values)
    if math.isinf(max_v):
        return max_v
    total = sum(math.exp(v - max_v) for v in values)
    return max_v + math.log(total)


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
