"""Backtest overfitting diagnostics: exact CSCV PBO and guarded MinBTL.

Implements zero-dependency Python 3.10+ stdlib routines:
  - :func:`compute_cscv_pbo`: Combinatorially Symmetric Cross-Validation (Bailey, Borwein,
    Lopez de Prado & Zhu, 2017) using exact concatenated block excess-return Sharpe ratios
    via mean-shifted sufficient statistics ``(A_{s,k}, Q_{s,k})``, tie-averaged IS winner
    selection, symmetric ``(K + 1)`` mid-rank logits, and half-weighted ``lambda_c == 0``.
  - :func:`compute_min_btl`: Minimum Backtest Length (Bailey et al., 2014) scaled by the
    non-normal skewness/kurtosis + Lo (2002) AR(1) Sharpe variance inflation factor, with
    explicit guards for ``observed_sharpe <= 0`` and ``effective_trials < 2``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.reporting.metrics import standard_normal_ppf

_EULER_MASCHERONI = 0.5772156649015329
_TIE_TOL = 1e-12
_STD_FLOOR = 1e-12

STATEFUL_CSCV_CAVEAT = (
    "Online portfolio learners retain cross-block state across sequential updates; "
    "CSCV therefore measures temporal rank stability of realized out-of-sample returns "
    "rather than stateless cross-validation re-training."
)


@dataclass(frozen=True)
class CSCVResult:
    """Result of Combinatorially Symmetric Cross-Validation (CSCV) overfitting analysis."""

    pbo: float
    mean_logit: float
    median_logit: float
    logit_bins: tuple[tuple[float, float, int], ...]
    logits: tuple[float, ...]
    n_splits: int
    n_blocks: int
    n_strategies: int
    n_obs: int
    top_is_winners: tuple[tuple[str, float], ...]
    is_oos_rank_corr: float
    caveat: str = STATEFUL_CSCV_CAVEAT

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "pbo": round(self.pbo, 6),
            "mean_logit": round(self.mean_logit, 6),
            "median_logit": round(self.median_logit, 6),
            "logit_bins": [
                {"lo": round(lo, 6), "hi": round(hi, 6), "count": count}
                for lo, hi, count in self.logit_bins
            ],
            "n_splits": self.n_splits,
            "n_blocks": self.n_blocks,
            "n_strategies": self.n_strategies,
            "n_obs": self.n_obs,
            "top_is_winners": [
                {"strategy": name, "share": round(share, 6)}
                for name, share in self.top_is_winners
            ],
            "is_oos_rank_corr": round(self.is_oos_rank_corr, 6),
            "caveat": self.caveat,
        }


@dataclass(frozen=True)
class MinBTLResult:
    """Guarded Minimum Backtest Length (MinBTL, Bailey et al. 2014) diagnostic."""

    min_btl_years_raw_k: float | None
    min_btl_years_neff: float | None
    observed_years: float | None
    sufficient_raw_k: bool | None
    sufficient_neff: bool | None
    variance_inflation: float
    n_trials: int
    effective_trials: float | None
    observed_sharpe: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "min_btl_years_raw_k": (
                round(self.min_btl_years_raw_k, 4)
                if self.min_btl_years_raw_k is not None
                else None
            ),
            "min_btl_years_neff": (
                round(self.min_btl_years_neff, 4)
                if self.min_btl_years_neff is not None
                else None
            ),
            "observed_years": (
                round(self.observed_years, 4) if self.observed_years is not None else None
            ),
            "sufficient_raw_k": self.sufficient_raw_k,
            "sufficient_neff": self.sufficient_neff,
            "variance_inflation": round(self.variance_inflation, 4),
            "n_trials": self.n_trials,
            "effective_trials": (
                round(self.effective_trials, 4) if self.effective_trials is not None else None
            ),
            "observed_sharpe": round(self.observed_sharpe, 4),
        }


def _average_mid_ranks(values: Sequence[float], *, tie_tol: float = _TIE_TOL) -> list[float]:
    """Compute 1-indexed ascending mid-ranks (1 = lowest, K = highest) with tie averaging."""
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        base_val = values[order[i]]
        while j < n and abs(values[order[j]] - base_val) <= tie_tol:
            j += 1
        # 1-indexed ranks for slice [i, j) are (i+1) .. j; average is 0.5 * (i + 1 + j).
        avg_rank = 0.5 * float(i + 1 + j)
        for pos in range(i, j):
            ranks[order[pos]] = avg_rank
        i = j
    return ranks


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    cov = 0.0
    vx = 0.0
    vy = 0.0
    for x, y in zip(xs, ys, strict=True):
        dx = x - mx
        dy = y - my
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    denom = math.sqrt(vx * vy)
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def _build_symmetric_histogram(
    values: Sequence[float],
    *,
    n_bins: int = 12,
) -> tuple[tuple[float, float, int], ...]:
    """Build symmetric zero-centered histogram bins so ``0.0`` is an exact bin edge."""
    if n_bins < 2 or n_bins % 2 != 0:
        raise ValueError(f"n_hist_bins must be an even integer >= 2, got {n_bins!r}.")
    max_abs = max(1.0, max((abs(v) for v in values), default=1.0))
    # Tiny padding ensures extreme values land strictly inside the outermost bin.
    bound = max_abs * (1.0 + 1e-9)
    width = (2.0 * bound) / float(n_bins)
    counts = [0] * n_bins
    for v in values:
        idx = math.floor((v + bound) / width)
        idx = max(0, min(n_bins - 1, idx))
        counts[idx] += 1
    bins: list[tuple[float, float, int]] = []
    for b in range(n_bins):
        lo = -bound + b * width
        hi = -bound + (b + 1) * width
        # Snap exact midpoint edge to 0.0 to avoid -0.0 floating drift.
        if b == n_bins // 2:
            lo = 0.0
        if b + 1 == n_bins // 2:
            hi = 0.0
        bins.append((lo, hi, counts[b]))
    return tuple(bins)


def compute_cscv_pbo(
    strategy_returns: Mapping[str, Sequence[float]],
    *,
    risk_free_returns: Sequence[float] | None = None,
    n_blocks: int = 10,
    min_obs: int = 200,
    trading_days: int = 252,
    n_hist_bins: int = 12,
) -> CSCVResult:
    """Compute exact Combinatorially Symmetric Cross-Validation (CSCV) PBO.

    Uses mean-shifted per-block sufficient statistics ``(A_{s,k}, Q_{s,k})`` so every
    ``C(S, S/2)`` split evaluates the exact concatenated excess-return Sharpe ratio in
    ``O(S)`` arithmetic without averaging per-block Sharpes.

    Parameters
    ----------
    strategy_returns:
        Mapping ``strategy_id -> daily return sequence`` (all identical length ``T``).
    risk_free_returns:
        Optional daily risk-free return sequence of length ``T``.
    n_blocks:
        Even number of contiguous equal-length blocks ``S`` (default ``10`` -> ``252`` splits).
    min_obs:
        Minimum required observations ``T`` (default ``200``, >= 20 days/block for ``S=10``).
    trading_days:
        Annualization factor (default ``252``).
    n_hist_bins:
        Even number of zero-centered histogram bins for logits (default ``12``).
    """
    if n_blocks < 4 or n_blocks % 2 != 0 or n_blocks > 16:
        raise ValueError(f"n_blocks must be an even integer in [4, 16], got {n_blocks!r}.")
    if min_obs < n_blocks * 2:
        raise ValueError(f"min_obs ({min_obs}) must be >= 2 * n_blocks ({2 * n_blocks}).")
    if trading_days < 1:
        raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

    names = list(strategy_returns.keys())
    k_strats = len(names)
    if k_strats < 2:
        raise ValueError(f"CSCV requires at least 2 strategies, got {k_strats}.")

    lengths = {len(strategy_returns[name]) for name in names}
    if len(lengths) != 1:
        raise ValueError("All strategy return sequences must have identical length.")
    total_obs = next(iter(lengths))
    if total_obs < min_obs:
        raise ValueError(
            f"CSCV requires at least min_obs={min_obs} observations, got {total_obs}."
        )

    if risk_free_returns is not None:
        if len(risk_free_returns) != total_obs:
            raise ValueError(
                f"risk_free_returns length ({len(risk_free_returns)}) must match "
                f"strategy returns ({total_obs})."
            )
        rf_clean = [float(rf) for rf in risk_free_returns]
        if any(not math.isfinite(rf) for rf in rf_clean):
            raise ValueError("risk_free_returns contains non-finite values.")
    else:
        rf_clean = None

    block_len = total_obs // n_blocks
    n_obs = block_len * n_blocks
    start_offset = total_obs - n_obs
    half_blocks = n_blocks // 2
    half_n = half_blocks * block_len
    inv_half_n = 1.0 / float(half_n)
    inv_half_dof = 1.0 / float(half_n - 1)
    sqrt_td = math.sqrt(float(trading_days))

    # Precompute mean-shifted block sufficient stats (A_{s,k}, Q_{s,k}) for each strategy.
    means: list[float] = [0.0] * k_strats
    block_a: list[list[float]] = [[0.0] * n_blocks for _ in range(k_strats)]
    block_q: list[list[float]] = [[0.0] * n_blocks for _ in range(k_strats)]
    tot_a: list[float] = [0.0] * k_strats
    tot_q: list[float] = [0.0] * k_strats

    for k, name in enumerate(names):
        raw = strategy_returns[name]
        excess: list[float] = []
        for idx in range(start_offset, total_obs):
            val = float(raw[idx])
            if not math.isfinite(val):
                raise ValueError(f"Strategy {name!r} contains non-finite return at index {idx}.")
            if rf_clean is not None:
                val -= rf_clean[idx]
            excess.append(val)

        mu = sum(excess) / float(n_obs)
        means[k] = mu
        sum_a_all = 0.0
        sum_q_all = 0.0
        for s in range(n_blocks):
            b_start = s * block_len
            b_end = b_start + block_len
            a_sk = 0.0
            q_sk = 0.0
            for t in range(b_start, b_end):
                diff = excess[t] - mu
                a_sk += diff
                q_sk += diff * diff
            block_a[k][s] = a_sk
            block_q[k][s] = q_sk
            sum_a_all += a_sk
            sum_q_all += q_sk
        tot_a[k] = sum_a_all
        tot_q[k] = sum_q_all

    logits: list[float] = []
    winner_counts: list[float] = [0.0] * k_strats
    pbo_accum = 0.0
    rank_corr_accum = 0.0
    n_splits = 0

    for is_combo in itertools.combinations(range(n_blocks), half_blocks):
        n_splits += 1
        is_sharpes = [0.0] * k_strats
        oos_sharpes = [0.0] * k_strats

        for k in range(k_strats):
            a_is = 0.0
            q_is = 0.0
            ba_k = block_a[k]
            bq_k = block_q[k]
            for s in is_combo:
                a_is += ba_k[s]
                q_is += bq_k[s]

            mu_k = means[k]
            mean_is = mu_k + a_is * inv_half_n
            ss_is = max(0.0, q_is - (a_is * a_is) * inv_half_n)
            std_is = math.sqrt(ss_is * inv_half_dof)
            is_sharpes[k] = (mean_is / std_is) * sqrt_td if std_is > _STD_FLOOR else 0.0

            a_oos = tot_a[k] - a_is
            q_oos = tot_q[k] - q_is
            mean_oos = mu_k + a_oos * inv_half_n
            ss_oos = max(0.0, q_oos - (a_oos * a_oos) * inv_half_n)
            std_oos = math.sqrt(ss_oos * inv_half_dof)
            oos_sharpes[k] = (mean_oos / std_oos) * sqrt_td if std_oos > _STD_FLOOR else 0.0

        max_is = max(is_sharpes)
        winners = [k for k in range(k_strats) if abs(is_sharpes[k] - max_is) <= _TIE_TOL]
        w_share = 1.0 / float(len(winners))
        for k in winners:
            winner_counts[k] += w_share

        is_ranks = _average_mid_ranks(is_sharpes)
        oos_ranks = _average_mid_ranks(oos_sharpes)
        rank_corr_accum += _pearson_corr(is_ranks, oos_ranks)

        # Tie-averaged OOS mid-rank mapped symmetrically via (K + 1).
        mean_oos_rank = sum(oos_ranks[k] for k in winners) * w_share
        omega = mean_oos_rank / float(k_strats + 1)
        logit = math.log(omega / (1.0 - omega))
        logits.append(logit)

        if logit < -_TIE_TOL:
            pbo_accum += 1.0
        elif abs(logit) <= _TIE_TOL:
            pbo_accum += 0.5

    pbo = pbo_accum / float(n_splits)
    mean_logit = sum(logits) / float(n_splits)
    sorted_logits = sorted(logits)
    mid = n_splits // 2
    median_logit = (
        sorted_logits[mid]
        if n_splits % 2 == 1
        else 0.5 * (sorted_logits[mid - 1] + sorted_logits[mid])
    )
    is_oos_rank_corr = rank_corr_accum / float(n_splits)

    winner_shares = sorted(
        ((names[k], winner_counts[k] / float(n_splits)) for k in range(k_strats)),
        key=lambda item: (-item[1], item[0]),
    )
    top_winners = tuple((name, share) for name, share in winner_shares if share > 0.0)
    logit_bins = _build_symmetric_histogram(logits, n_bins=n_hist_bins)

    return CSCVResult(
        pbo=pbo,
        mean_logit=mean_logit,
        median_logit=median_logit,
        logit_bins=logit_bins,
        logits=tuple(logits),
        n_splits=n_splits,
        n_blocks=n_blocks,
        n_strategies=k_strats,
        n_obs=n_obs,
        top_is_winners=top_winners,
        is_oos_rank_corr=is_oos_rank_corr,
    )


def compute_return_moments(
    returns: Sequence[float],
    *,
    risk_free_returns: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Compute sample ``(skewness, excess_kurtosis, ac1)`` of daily excess returns."""
    n = len(returns)
    if n < 4:
        return 0.0, 0.0, 0.0
    if risk_free_returns is not None:
        if len(risk_free_returns) != n:
            raise ValueError("risk_free_returns length must match returns.")
        excess = [float(r) - float(rf) for r, rf in zip(returns, risk_free_returns, strict=True)]
    else:
        excess = [float(r) for r in returns]

    mean = sum(excess) / float(n)
    centered = [x - mean for x in excess]
    m2 = sum(u * u for u in centered) / float(n)
    if m2 <= 1e-30:
        return 0.0, 0.0, 0.0
    std = math.sqrt(m2)
    m3 = sum(u * u * u for u in centered) / float(n)
    m4 = sum((u * u) * (u * u) for u in centered) / float(n)
    skew = m3 / (std ** 3)
    excess_kurt = (m4 / (m2 * m2)) - 3.0

    ac1 = 0.0
    if n >= 10:
        denom = sum(u * u for u in centered)
        if denom > 1e-30:
            ac1 = sum(centered[t] * centered[t - 1] for t in range(1, n)) / denom
            ac1 = max(-0.95, min(0.95, ac1))
    return skew, excess_kurt, ac1


def _expected_max_z(n_trials: float) -> float:
    """Bailey et al. (2014) Gumbel EVT expected maximum of ``n_trials >= 2`` standard normals."""
    p1 = 1.0 - 1.0 / n_trials
    p2 = 1.0 - 1.0 / (n_trials * math.e)
    return (1.0 - _EULER_MASCHERONI) * standard_normal_ppf(p1) + (
        _EULER_MASCHERONI * standard_normal_ppf(p2)
    )


def compute_min_btl(
    observed_sharpe: float,
    *,
    n_trials: int,
    effective_trials: float | None = None,
    observed_years: float | None = None,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
    ac1: float = 0.0,
    trading_days: int = 252,
) -> MinBTLResult:
    """Compute guarded Minimum Backtest Length (Bailey et al. 2014) in years.

    Applies the non-normal skewness/kurtosis Sharpe variance term (Bailey & Lopez de Prado
    2012) and Lo (2002) AR(1) serial-correlation variance inflation factor. Explicitly guards:
      - ``observed_sharpe <= 0`` (or non-finite): returns ``None`` (infinite length required).
      - ``effective_trials < 2.0``: sets ``min_btl_years_neff = None`` to avoid Gumbel EVT
        breakdown when highly correlated strategies yield ``N_eff in [1, 2)``, while always
        reporting the conservative raw-``K`` bound ``min_btl_years_raw_k``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}.")
    if effective_trials is not None and (
        not math.isfinite(effective_trials) or effective_trials <= 0.0
    ):
        raise ValueError(
            f"effective_trials must be finite and > 0 when provided, got {effective_trials!r}."
        )
    if observed_years is not None and (not math.isfinite(observed_years) or observed_years <= 0.0):
        raise ValueError(
            f"observed_years must be finite and > 0 when provided, got {observed_years!r}."
        )
    if trading_days < 1:
        raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")
    for fname, val in (("skewness", skewness), ("excess_kurtosis", excess_kurtosis), ("ac1", ac1)):
        if not math.isfinite(val):
            raise ValueError(f"{fname} must be finite, got {val!r}.")

    sr_obs = float(observed_sharpe)
    sr_daily = sr_obs / math.sqrt(float(trading_days)) if math.isfinite(sr_obs) else 0.0
    raw_kurt = float(excess_kurtosis) + 3.0
    var_nonnorm = max(
        1e-12,
        1.0 - float(skewness) * sr_daily + 0.25 * (raw_kurt - 1.0) * (sr_daily * sr_daily),
    )
    rho1 = max(-0.95, min(0.95, float(ac1)))
    var_ar1 = (1.0 + rho1) / (1.0 - rho1)
    var_inflation = var_nonnorm * var_ar1

    if not math.isfinite(sr_obs) or sr_obs <= 0.0:
        return MinBTLResult(
            min_btl_years_raw_k=None,
            min_btl_years_neff=None,
            observed_years=observed_years,
            sufficient_raw_k=False if observed_years is not None else None,
            sufficient_neff=None,
            variance_inflation=var_inflation,
            n_trials=n_trials,
            effective_trials=effective_trials,
            observed_sharpe=sr_obs,
        )

    min_btl_raw: float | None = None
    if n_trials >= 2:
        z_raw = _expected_max_z(float(n_trials))
        min_btl_raw = var_inflation * ((z_raw / sr_obs) ** 2)

    min_btl_neff: float | None = None
    if effective_trials is not None and effective_trials >= 2.0:
        z_neff = _expected_max_z(float(effective_trials))
        min_btl_neff = var_inflation * ((z_neff / sr_obs) ** 2)

    suff_raw = (
        observed_years >= min_btl_raw
        if observed_years is not None and min_btl_raw is not None
        else None
    )
    suff_neff = (
        observed_years >= min_btl_neff
        if observed_years is not None and min_btl_neff is not None
        else None
    )

    return MinBTLResult(
        min_btl_years_raw_k=min_btl_raw,
        min_btl_years_neff=min_btl_neff,
        observed_years=observed_years,
        sufficient_raw_k=suff_raw,
        sufficient_neff=suff_neff,
        variance_inflation=var_inflation,
        n_trials=n_trials,
        effective_trials=effective_trials,
        observed_sharpe=sr_obs,
    )
