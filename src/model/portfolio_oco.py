"""Online Convex Optimization (OCO) portfolio strategies, projections, and risk controls.

All strategies implement the strictly causal :class:`PortfolioStrategy` protocol:
weights for day ``t`` are emitted by :meth:`select_weights` using only returns
observed strictly prior to day ``t``, and :meth:`update` ingests day ``t``'s
realized returns afterward.
"""

from __future__ import annotations

import math
import operator
from collections import deque
from collections.abc import Sequence
from itertools import repeat
from typing import Literal, Protocol, runtime_checkable

from src.model.epsilon_greedy import EpsilonGreedy
from src.model.follow_the_regularized_leader import FollowTheRegularizedLeader

_MIN_PRICE_RELATIVE = 1e-12


@runtime_checkable
class PortfolioStrategy(Protocol):
    """Protocol for strictly causal online portfolio allocation strategies."""

    @property
    def name(self) -> str:
        """Human-readable strategy identifier."""
        ...

    def reset(self, n_assets: int) -> None:
        """Initialize or reset internal state for ``n_assets`` risky assets."""
        ...

    def select_weights(self) -> list[float]:
        """Return non-negative asset weights with ``sum(w) <= 1.0`` (remainder in cash)."""
        ...

    def update(self, asset_returns: Sequence[float]) -> None:
        """Observe realized single-period simple returns for all assets."""
        ...


def project_simplex(v: Sequence[float], z: float = 1.0) -> list[float]:
    """Exact Euclidean projection onto the simplex ``{w >= 0, sum(w) = z}`` (Duchi et al. 2008)."""
    if not v:
        raise ValueError("v must be non-empty.")
    if not math.isfinite(z) or z < 0.0:
        raise ValueError(f"Simplex radius z must be finite and >= 0, got {z!r}.")
    if z == 0.0:
        return [0.0] * len(v)

    u = sorted((float(val) for val in v), reverse=True)
    cumsum = 0.0
    rho = 0
    theta = 0.0
    for idx, u_val in enumerate(u, start=1):
        cumsum += u_val
        candidate_theta = (cumsum - z) / float(idx)
        if u_val - candidate_theta > 0.0:
            rho = idx
            theta = candidate_theta

    if rho == 0:
        theta = (cumsum - z) / float(len(u))

    return [max(float(val) - theta, 0.0) for val in v]


def project_capped_simplex(
    v: Sequence[float],
    cap: float = 1.0,
    total: float = 1.0,
) -> list[float]:
    """Exact Euclidean projection onto ``{0 <= w_i <= cap, sum(w) = total}``."""
    n = len(v)
    if n == 0:
        raise ValueError("v must be non-empty.")
    if not math.isfinite(cap) or cap < 0.0:
        raise ValueError(f"cap must be finite and >= 0, got {cap!r}.")
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"total must be finite and >= 0, got {total!r}.")
    if total > n * cap + 1e-12:
        raise ValueError(
            f"Infeasible capped simplex: total={total} exceeds n * cap = {n * cap}."
        )
    if total == 0.0:
        return [0.0] * n
    if abs(total - n * cap) <= 1e-14:
        return [cap] * n

    vals = [float(x) for x in v]
    breakpoints = sorted({x for x in vals} | {x - cap for x in vals})

    def _sum_clipped(tau: float) -> float:
        return sum(min(cap, max(0.0, x - tau)) for x in vals)

    lo = 0
    hi = len(breakpoints) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _sum_clipped(breakpoints[mid]) >= total:
            lo = mid
        else:
            hi = mid

    tau_lo = breakpoints[lo]
    tau_hi = breakpoints[hi]
    if abs(_sum_clipped(tau_lo) - total) <= 1e-15:
        tau = tau_lo
    elif abs(_sum_clipped(tau_hi) - total) <= 1e-15:
        tau = tau_hi
    else:
        tau_mid = 0.5 * (tau_lo + tau_hi)
        active_sum = 0.0
        active_count = 0
        upper_count = 0
        for x in vals:
            shifted = x - tau_mid
            if shifted >= cap:
                upper_count += 1
            elif shifted > 0.0:
                active_sum += x
                active_count += 1
        if active_count > 0:
            tau = (active_sum + upper_count * cap - total) / float(active_count)
        else:
            tau = tau_lo

    return [min(cap, max(0.0, x - tau)) for x in vals]


def project_capped_entropic_simplex(
    scores: Sequence[float],
    cap: float = 1.0,
    total: float = 1.0,
) -> list[float]:
    """Exact entropic (KL) projection onto ``{0 <= w_i <= cap, sum(w) = total}``.

    Solves ``argmin_w { -scores^T w + sum_i w_i log(w_i) }`` subject to box and
    sum constraints via exact iterative water-filling with per-iteration log-sum-exp
    re-shifting so extreme score spreads never overflow or underflow.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("scores must be non-empty.")
    if not math.isfinite(cap) or cap < 0.0:
        raise ValueError(f"cap must be finite and >= 0, got {cap!r}.")
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"total must be finite and >= 0, got {total!r}.")
    if total > n * cap + 1e-12:
        raise ValueError(
            f"Infeasible capped entropic simplex: total={total} exceeds n * cap = {n * cap}."
        )
    if total == 0.0:
        return [0.0] * n
    if abs(total - n * cap) <= 1e-14:
        return [cap] * n

    vals = [float(s) for s in scores]
    free = set(range(n))
    capped: set[int] = set()
    remaining = total
    weights = [0.0] * n

    while free:
        max_score = max(vals[i] for i in free)
        unnorm = {i: math.exp(max(-700.0, vals[i] - max_score)) for i in free}
        denom = sum(unnorm.values())
        scale = remaining / denom
        newly_capped = [i for i in free if scale * unnorm[i] >= cap - 1e-15]
        if not newly_capped:
            for i in free:
                weights[i] = scale * unnorm[i]
            break
        for i in newly_capped:
            weights[i] = cap
            capped.add(i)
            free.remove(i)
            remaining -= cap
        if remaining <= 1e-15:
            for i in free:
                weights[i] = 0.0
            break

    for i in capped:
        weights[i] = cap
    return weights


def _validate_asset_returns(asset_returns: Sequence[float], n_assets: int) -> list[float]:
    if len(asset_returns) != n_assets:
        raise ValueError(f"Expected {n_assets} asset returns, got {len(asset_returns)}.")
    cleaned = [float(r) for r in asset_returns]
    for idx, val in enumerate(cleaned):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite return at asset index {idx}: {val!r}.")
    return cleaned


class EqualWeightPortfolio:
    """Constant 1/N rebalanced portfolio benchmark."""

    def __init__(self, name: str = "equal_weight") -> None:
        self._name = name
        self._n_assets: int = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        w = 1.0 / float(self._n_assets)
        return [w] * self._n_assets

    def update(self, asset_returns: Sequence[float]) -> None:
        _validate_asset_returns(asset_returns, self._n_assets)


class FollowTheLeaderPortfolio:
    """True unregularized Follow-The-Leader (FTL) portfolio strategy.

    Supports two canonical unregularized modes:
    - ``"best_asset"``: allocates 100% to the highest cumulative wealth asset so far
      (splitting equally on exact ties).
    - ``"simplex"``: Cover (1984) unregularized Best Constantly Rebalanced Portfolio
      (BCRP) maximizing historical log-wealth ``sum_{s < t} log(w^T (1 + r_s))``
      over the probability simplex.
    """

    def __init__(
        self,
        mode: Literal["best_asset", "simplex"] = "best_asset",
        *,
        max_iter: int = 120,
        tol: float = 1e-6,
        name: str | None = None,
    ) -> None:
        if mode not in {"best_asset", "simplex"}:
            raise ValueError(f"mode must be 'best_asset' or 'simplex', got {mode!r}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol!r}.")
        self.mode: Literal["best_asset", "simplex"] = mode
        self.max_iter: int = max_iter
        self.tol: float = tol
        self._name = name or f"ftl_{mode}"
        self._n_assets: int = 0
        self._cum_log_wealth: list[float] = []
        self._asset_relatives: list[list[float]] = []
        self._dots: list[float] = []
        self._weights: list[float] = []
        self._grad_sums: list[float] = []
        self._has_tiny_rel: bool = False

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._cum_log_wealth = [0.0] * n_assets
        self._asset_relatives = [[] for _ in range(n_assets)]
        self._dots = []
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._grad_sums = []
        self._has_tiny_rel = False

    def _compute_bcrp_grad_sums(self) -> list[float]:
        inv_dots = list(map(operator.truediv, repeat(1.0), self._dots))
        mul = operator.mul
        return [sum(map(mul, col, inv_dots)) for col in self._asset_relatives]

    def _solve_cover_bcrp(self) -> list[float]:
        """Solve historical BCRP on the simplex via Pairwise Frank-Wolfe with 1D Newton."""
        t_count = len(self._dots)
        if t_count == 1:
            rels = [col[0] for col in self._asset_relatives]
            max_rel = max(rels)
            winners = [idx for idx, r_val in enumerate(rels) if abs(r_val - max_rel) <= 1e-12]
            share = 1.0 / float(len(winners))
            weights = [share if idx in winners else 0.0 for idx in range(self._n_assets)]
            dot0 = max(_MIN_PRICE_RELATIVE, max_rel)
            self._dots[0] = dot0
            inv0 = 1.0 / dot0
            self._grad_sums = [r * inv0 for r in rels]
            return weights

        weights = list(self._weights)
        inv_t = 1.0 / float(t_count)
        mul = operator.mul
        add = operator.add
        sub = operator.sub
        truediv = operator.truediv
        use_fast = not self._has_tiny_rel

        for it in range(self.max_iter):
            if it == 0 and self._grad_sums and (t_count & 255) != 0:
                grads = [gs * inv_t for gs in self._grad_sums]
            else:
                self._grad_sums = self._compute_bcrp_grad_sums()
                grads = [gs * inv_t for gs in self._grad_sums]

            i_fw = max(range(self._n_assets), key=grads.__getitem__)
            if grads[i_fw] - 1.0 <= self.tol:
                break

            active = [idx for idx, w_val in enumerate(weights) if w_val > 0.0]
            i_away = min(active, key=grads.__getitem__)
            if i_fw == i_away or grads[i_fw] - grads[i_away] <= self.tol:
                break

            gamma_max = weights[i_away]
            col_fw = self._asset_relatives[i_fw]
            col_away = self._asset_relatives[i_away]
            deltas = list(map(sub, col_fw, col_away))
            dots = self._dots

            # Check right boundary first: hits exact boundary zeros in a single step.
            if use_fast:
                denoms_r = map(add, dots, map(mul, repeat(gamma_max), deltas))
                g_right = sum(map(truediv, deltas, denoms_r))
            else:
                g_right = 0.0
                for p_val, d_val in zip(dots, deltas, strict=True):
                    g_right += d_val / max(_MIN_PRICE_RELATIVE, p_val + gamma_max * d_val)

            if g_right >= 0.0:
                gamma = gamma_max
            else:
                lo = 0.0
                hi = gamma_max
                # Initial safeguarded Newton guess from gamma = 0.
                ratios0 = list(map(truediv, deltas, dots))
                g0 = sum(ratios0)
                h0 = -sum(map(mul, ratios0, ratios0))
                if h0 < 0.0:
                    cand = -g0 / h0
                    gamma = cand if lo < cand < hi else 0.5 * (lo + hi)
                else:
                    gamma = 0.5 * (lo + hi)

                for _ in range(12):
                    if use_fast:
                        denoms = map(add, dots, map(mul, repeat(gamma), deltas))
                        ratios = list(map(truediv, deltas, denoms))
                        g_val = sum(ratios)
                        h_val = -sum(map(mul, ratios, ratios))
                    else:
                        g_val = 0.0
                        h_val = 0.0
                        for p_val, d_val in zip(dots, deltas, strict=True):
                            denom = max(_MIN_PRICE_RELATIVE, p_val + gamma * d_val)
                            ratio = d_val / denom
                            g_val += ratio
                            h_val -= ratio * ratio
                    if abs(g_val) * inv_t <= 1e-10:
                        break
                    if g_val > 0.0:
                        lo = gamma
                    else:
                        hi = gamma
                    if hi - lo <= 1e-11:
                        gamma = 0.5 * (lo + hi)
                        break
                    if h_val < 0.0:
                        cand = gamma - g_val / h_val
                        gamma = cand if lo < cand < hi else 0.5 * (lo + hi)
                    else:
                        gamma = 0.5 * (lo + hi)

            if gamma <= 1e-15:
                break

            weights[i_fw] += gamma
            weights[i_away] -= gamma
            if weights[i_away] <= 1e-15:
                weights[i_away] = 0.0
            total = sum(weights)
            weights = [w / total for w in weights]
            if use_fast:
                self._dots = list(map(add, dots, map(mul, repeat(gamma), deltas)))
            else:
                self._dots = [
                    max(_MIN_PRICE_RELATIVE, p_val + gamma * d_val)
                    for p_val, d_val in zip(dots, deltas, strict=True)
                ]
            self._grad_sums = []

        return weights

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        x_t = tuple(max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets)

        if self.mode == "best_asset":
            for idx, rel in enumerate(x_t):
                self._cum_log_wealth[idx] += math.log(rel)
            max_lw = max(self._cum_log_wealth)
            leaders = [
                idx
                for idx, lw in enumerate(self._cum_log_wealth)
                if abs(lw - max_lw) <= 1e-12
            ]
            share = 1.0 / float(len(leaders))
            self._weights = [share if idx in leaders else 0.0 for idx in range(self._n_assets)]
        else:
            for idx, rel in enumerate(x_t):
                if rel <= 1e-6:
                    self._has_tiny_rel = True
                self._asset_relatives[idx].append(rel)
            new_dot = max(_MIN_PRICE_RELATIVE, sum(map(operator.mul, self._weights, x_t)))
            self._dots.append(new_dot)
            if self._grad_sums:
                inv_new = 1.0 / new_dot
                grad_sums = self._grad_sums
                for idx, rel in enumerate(x_t):
                    grad_sums[idx] += rel * inv_new
            self._weights = self._solve_cover_bcrp()


class SimplexFTRLPortfolio:
    """Follow-The-Regularized-Leader directly on the portfolio simplex.

    Minimizes linearized log-wealth loss ``ell_t(w) = -log(w^T (1 + r_t))`` with
    either negative-entropy (``entropic``) or squared-L2 (``euclidean``) regularization.
    """

    def __init__(
        self,
        regularizer: Literal["entropic", "euclidean"] = "entropic",
        eta: float = 0.5,
        *,
        adaptive_lr: bool = True,
        max_weight: float = 1.0,
        name: str | None = None,
    ) -> None:
        if regularizer not in {"entropic", "euclidean"}:
            raise ValueError(
                f"regularizer must be 'entropic' or 'euclidean', got {regularizer!r}."
            )
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta!r}.")
        if not math.isfinite(max_weight) or not (0.0 < max_weight <= 1.0):
            raise ValueError(f"max_weight must be in (0, 1], got {max_weight!r}.")

        self.regularizer: Literal["entropic", "euclidean"] = regularizer
        self.eta: float = float(eta)
        self.adaptive_lr: bool = adaptive_lr
        self.max_weight: float = float(max_weight)
        self._name = name or f"simplex_ftrl_{regularizer}"
        self._n_assets: int = 0
        self._cum_grad: list[float] = []
        self._weights: list[float] = []
        self._step: int = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        if n_assets * self.max_weight < 1.0 - 1e-12:
            raise ValueError(
                f"max_weight={self.max_weight} is infeasible for n_assets={n_assets}."
            )
        self._n_assets = n_assets
        self._cum_grad = [0.0] * n_assets
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._step = 0

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        portfolio_rel = max(
            _MIN_PRICE_RELATIVE,
            sum(w * rel for w, rel in zip(self._weights, x_t, strict=True)),
        )

        # Gradient of ell_t(w) = -log(w^T x_t) at w_t is -x_t / (w_t^T x_t).
        for idx, rel in enumerate(x_t):
            self._cum_grad[idx] += -rel / portfolio_rel

        self._step += 1
        eta_t = self.eta / math.sqrt(float(self._step)) if self.adaptive_lr else self.eta

        if self.regularizer == "entropic":
            scores = [-eta_t * g for g in self._cum_grad]
            self._weights = project_capped_entropic_simplex(
                scores,
                cap=self.max_weight,
                total=1.0,
            )
        else:
            uniform = 1.0 / float(self._n_assets)
            target = [uniform - eta_t * g for g in self._cum_grad]
            if self.max_weight >= 1.0 - 1e-12:
                self._weights = project_simplex(target, z=1.0)
            else:
                self._weights = project_capped_simplex(target, cap=self.max_weight, total=1.0)


class ExponentiatedGradientPortfolio:
    """Helmbold et al. (1998) Exponentiated Gradient (EG) online portfolio selection."""

    def __init__(self, eta: float = 0.5, *, name: str = "exponentiated_gradient") -> None:
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta!r}.")
        self.eta: float = float(eta)
        self._name = name
        self._n_assets: int = 0
        self._weights: list[float] = []

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._weights = [1.0 / float(n_assets)] * n_assets

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        portfolio_rel = max(
            _MIN_PRICE_RELATIVE,
            sum(w * rel for w, rel in zip(self._weights, x_t, strict=True)),
        )
        exponents = [self.eta * (rel / portfolio_rel) for rel in x_t]
        max_exp = max(exponents)
        unnorm = [
            w * math.exp(max(-700.0, exp_val - max_exp))
            for w, exp_val in zip(self._weights, exponents, strict=True)
        ]
        total = sum(unnorm)
        if total <= 0.0:
            self._weights = [1.0 / float(self._n_assets)] * self._n_assets
        else:
            self._weights = [u / total for u in unnorm]


class _WelfordStats:
    """Online numerically stable running mean and variance (Welford 1962)."""

    __slots__ = ("count", "m2", "mean")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def standardize(self, value: float, clip: float) -> float:
        if self.count < 2:
            return 0.0
        variance = self.m2 / float(self.count - 1)
        if variance <= 1e-18:
            return 0.0
        z = (value - self.mean) / math.sqrt(variance)
        return max(-clip, min(clip, z))


class OnlineFeatureExtractor:
    """Strictly causal 7- or 9-feature extractor with online Welford z-scoring.

    Features per asset (index 0 is constant bias ``1.0``; remaining features are
    standardized online using only observations strictly prior to prediction day ``t``):
      0. ``bias``: constant ``1.0``
      1. ``lag1_return``: previous day return ``r_{t-1, i}``
      2. ``mean_short``: trailing short-window mean return
      3. ``mean_long``: trailing long-window mean return
      4. ``vol_long``: trailing long-window return volatility
      5. ``rel_mean_short``: asset short-window mean minus cross-sectional mean
      6. ``drawdown_long``: drawdown from trailing long-window cumulative wealth peak

    When ``include_cross_sectional=True``, appends two additional strictly causal
    cross-sectional alpha features (9 features total):
      7. ``rel_mean_long``: asset long-window mean minus cross-sectional mean
      8. ``inv_vol_rank``: centered cross-sectional inverse-volatility rank in ``[-1, +1]``
    """

    FEATURE_NAMES: tuple[str, ...] = (
        "bias",
        "lag1_return",
        "mean_short",
        "mean_long",
        "vol_long",
        "rel_mean_short",
        "drawdown_long",
    )

    EXTENDED_FEATURE_NAMES: tuple[str, ...] = (
        *FEATURE_NAMES,
        "rel_mean_long",
        "inv_vol_rank",
    )

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 20,
        *,
        z_clip: float = 5.0,
        include_cross_sectional: bool = False,
    ) -> None:
        if short_window < 1:
            raise ValueError(f"short_window must be >= 1, got {short_window!r}.")
        if long_window < short_window:
            raise ValueError(
                f"long_window ({long_window}) must be >= short_window ({short_window})."
            )
        if not math.isfinite(z_clip) or z_clip <= 0.0:
            raise ValueError(f"z_clip must be finite and > 0, got {z_clip!r}.")

        self.short_window: int = short_window
        self.long_window: int = long_window
        self.z_clip: float = float(z_clip)
        self.include_cross_sectional: bool = include_cross_sectional
        self._n_assets: int = 0
        self._return_windows: list[deque[float]] = []
        self._wealth_windows: list[deque[float]] = []
        self._wealth: list[float] = []
        self._stats: list[list[_WelfordStats]] = []
        self._cached_features: list[list[float]] = []

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.EXTENDED_FEATURE_NAMES if self.include_cross_sectional else self.FEATURE_NAMES

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @staticmethod
    def _centered_inverse_vol_ranks(vols: Sequence[float]) -> list[float]:
        """Map trailing volatilities to tie-averaged centered ranks (+1 lowest vol, -1 highest)."""
        n = len(vols)
        if n <= 1:
            return [0.0] * n
        order = sorted(range(n), key=lambda idx: vols[idx])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(vols[order[j]] - vols[order[i]]) <= 1e-15:
                j += 1
            avg_pos = 0.5 * float(i + j - 1)
            score = 1.0 - 2.0 * (avg_pos / float(n - 1))
            for k in range(i, j):
                ranks[order[k]] = score
            i = j
        return ranks

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._return_windows = [deque(maxlen=self.long_window) for _ in range(n_assets)]
        self._wealth_windows = [deque([1.0], maxlen=self.long_window) for _ in range(n_assets)]
        self._wealth = [1.0] * n_assets
        self._stats = [
            [_WelfordStats() for _ in range(self.n_features - 1)] for _ in range(n_assets)
        ]
        self._cached_features = [[1.0] + [0.0] * (self.n_features - 1) for _ in range(n_assets)]

    def extract(self) -> list[list[float]]:
        """Return causal standardized feature vectors for every asset."""
        if self._n_assets < 1:
            raise ValueError("OnlineFeatureExtractor not initialized; call reset(n_assets) first.")
        return [list(vec) for vec in self._cached_features]

    def update(self, asset_returns: Sequence[float]) -> None:
        """Ingest realized returns from day ``t`` and refresh features for day ``t + 1``."""
        rets = _validate_asset_returns(asset_returns, self._n_assets)

        short_means: list[float] = []
        long_means: list[float] = []
        long_vols: list[float] = []
        drawdowns: list[float] = []

        for idx, ret in enumerate(rets):
            win = self._return_windows[idx]
            win.append(ret)
            self._wealth[idx] = max(_MIN_PRICE_RELATIVE, self._wealth[idx] * (1.0 + ret))
            self._wealth_windows[idx].append(self._wealth[idx])

            win_list = list(win)
            short_slice = win_list[-self.short_window :]
            s_mean = sum(short_slice) / float(len(short_slice))
            l_mean = sum(win_list) / float(len(win_list))
            if len(win_list) >= 2:
                var = sum((r - l_mean) ** 2 for r in win_list) / float(len(win_list) - 1)
                l_vol = math.sqrt(max(0.0, var))
            else:
                l_vol = 0.0
            peak = max(self._wealth_windows[idx])
            dd = (self._wealth[idx] / peak) - 1.0 if peak > 0.0 else 0.0

            short_means.append(s_mean)
            long_means.append(l_mean)
            long_vols.append(l_vol)
            drawdowns.append(dd)

        cross_short_mean = sum(short_means) / float(self._n_assets)
        cross_long_mean = sum(long_means) / float(self._n_assets)
        inv_vol_ranks = (
            self._centered_inverse_vol_ranks(long_vols) if self.include_cross_sectional else []
        )

        next_features: list[list[float]] = []
        for idx in range(self._n_assets):
            base_raw: tuple[float, ...] = (
                rets[idx],
                short_means[idx],
                long_means[idx],
                long_vols[idx],
                short_means[idx] - cross_short_mean,
                drawdowns[idx],
            )
            raw = (
                (*base_raw, long_means[idx] - cross_long_mean, inv_vol_ranks[idx])
                if self.include_cross_sectional
                else base_raw
            )
            asset_stats = self._stats[idx]
            z_vals: list[float] = [1.0]
            for f_idx, raw_val in enumerate(raw):
                asset_stats[f_idx].update(raw_val)
                z_vals.append(asset_stats[f_idx].standardize(raw_val, self.z_clip))
            next_features.append(z_vals)

        self._cached_features = next_features


class FTRLPredictorPortfolio:
    """Portfolio strategy pairing per-asset FTRL models with causal online features."""

    def __init__(
        self,
        *,
        reg_func: str = "FTRL_PROXIMAL",
        loss: str = "huber",
        alpha: float = 0.05,
        beta: float = 1.0,
        l1: float = 0.01,
        l2: float = 1.0,
        huber_delta: float = 0.05,
        allocation: Literal["softmax", "top_1"] = "softmax",
        temperature: float = 5.0,
        use_features: bool = True,
        short_window: int = 5,
        long_window: int = 20,
        include_cross_sectional: bool = False,
        name: str | None = None,
    ) -> None:
        if allocation not in {"softmax", "top_1"}:
            raise ValueError(f"allocation must be 'softmax' or 'top_1', got {allocation!r}.")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}.")

        self.reg_func: str = reg_func
        self.loss: str = loss
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.l1: float = float(l1)
        self.l2: float = float(l2)
        self.huber_delta: float = float(huber_delta)
        self.allocation: Literal["softmax", "top_1"] = allocation
        self.temperature: float = float(temperature)
        self.use_features: bool = use_features
        self.short_window: int = short_window
        self.long_window: int = long_window
        self.include_cross_sectional: bool = include_cross_sectional
        self._name = name or f"ftrl_predictor_{reg_func.lower()}_{loss.lower()}"

        self._n_assets: int = 0
        self._extractor: OnlineFeatureExtractor = OnlineFeatureExtractor(
            short_window=short_window,
            long_window=long_window,
            include_cross_sectional=include_cross_sectional,
        )
        self._models: list[FollowTheRegularizedLeader] = []
        self._last_features: list[list[float]] | None = None
        self._last_predictions: list[float] | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def models(self) -> list[FollowTheRegularizedLeader]:
        return self._models

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._extractor.reset(n_assets)
        n_features = self._extractor.n_features if self.use_features else 1
        bias_index = 0 if self.use_features else None
        self._models = [
            FollowTheRegularizedLeader(
                alpha=self.alpha,
                beta=self.beta,
                l1=self.l1,
                l2=self.l2,
                features=n_features,
                reg_func=self.reg_func,
                loss=self.loss,
                huber_delta=self.huber_delta,
                bias_index=bias_index,
            )
            for _ in range(n_assets)
        ]
        self._last_features = None
        self._last_predictions = None

    def _current_features(self) -> list[list[float]]:
        if self.use_features:
            return self._extractor.extract()
        return [[1.0] for _ in range(self._n_assets)]

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        feats = self._current_features()
        preds = [
            model.predict(feat_vec)
            for model, feat_vec in zip(self._models, feats, strict=True)
        ]
        self._last_features = feats
        self._last_predictions = preds

        if self.allocation == "top_1":
            max_pred = max(preds)
            winners = [idx for idx, p in enumerate(preds) if abs(p - max_pred) <= 1e-12]
            share = 1.0 / float(len(winners))
            return [share if idx in winners else 0.0 for idx in range(self._n_assets)]

        scores = [self.temperature * p for p in preds]
        return project_capped_entropic_simplex(scores, cap=1.0, total=1.0)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)

        if self._last_features is None or self._last_predictions is None:
            feats = self._current_features()
            preds = [
                model.predict(feat_vec)
                for model, feat_vec in zip(self._models, feats, strict=True)
            ]
        else:
            feats = self._last_features
            preds = self._last_predictions

        for model, pred, ret, feat_vec in zip(
            self._models, preds, rets, feats, strict=True
        ):
            target = (1.0 if ret > 0.0 else 0.0) if model.loss == "logistic" else ret
            model.update(pred, target, feat_vec)

        self._last_features = None
        self._last_predictions = None
        if self.use_features:
            self._extractor.update(rets)


class EpsilonGreedyPortfolio:
    """PortfolioStrategy adapter for :class:`EpsilonGreedy` (bandit feedback)."""

    def __init__(
        self,
        epsilon: float = 0.1,
        *,
        seed: int | None = 42,
        initial_exploration: bool = True,
        epsilon_decay: float = 1.0,
        min_epsilon: float = 0.0,
        step_size: float | None = None,
        name: str | None = None,
    ) -> None:
        self.epsilon = float(epsilon)
        self.seed = seed
        self.initial_exploration = initial_exploration
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.step_size = step_size
        self._name = name or f"epsilon_greedy_{epsilon:g}"
        self._n_assets: int = 0
        self._bandit: EpsilonGreedy | None = None
        self._last_arm: int | None = None

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._bandit = EpsilonGreedy(
            self.epsilon,
            seed=self.seed,
            initial_exploration=self.initial_exploration,
            epsilon_decay=self.epsilon_decay,
            min_epsilon=self.min_epsilon,
            step_size=self.step_size,
        )
        self._bandit.initialize(n_assets)
        self._last_arm = None

    def select_weights(self) -> list[float]:
        if self._bandit is None or self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        arm = self._bandit.arm_selection()
        self._last_arm = arm
        return [1.0 if idx == arm else 0.0 for idx in range(self._n_assets)]

    def update(self, asset_returns: Sequence[float]) -> None:
        if self._bandit is None:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        arm = self._last_arm if self._last_arm is not None else self._bandit.arm_selection()
        self._bandit.update(arm, rets[arm])
        self._last_arm = None


class RiskManagedPortfolio:
    """Strictly causal risk overlay adding concentration cap, vol targeting, and drawdown brake.

    Overlays three institutional risk controls on top of any :class:`PortfolioStrategy`:
      1. **Concentration cap** (``max_weight``): projects weights onto the capped simplex
         so no single asset exceeds ``max_weight`` (excess weight stays in cash if
         ``n_assets * max_weight < 1``).
      2. **Realized volatility targeting** (``target_annual_vol``): scales risky exposure
         by ``min(max_leverage, target_annual_vol / realized_annual_vol)`` into cash using
         strictly historical daily returns. When ``vol_on_unscaled=True`` (default),
         realized volatility is measured on the unscaled (post-cap, pre-deleverage) risky
         basket so deleveraging never causes closed-loop volatility-targeting collapse.
      3. **Drawdown circuit breaker** (``max_drawdown``): scales risky exposure by
         ``drawdown_scale`` whenever historical portfolio drawdown reaches ``max_drawdown``
         (with hysteresis recovery threshold ``recovery_drawdown`` and optional
         ``cost_bps_hint`` so internal drawdown stays aligned with net-of-cost wealth).
    """

    def __init__(
        self,
        inner: PortfolioStrategy,
        *,
        max_weight: float | None = 0.35,
        target_annual_vol: float | None = 0.15,
        vol_window: int = 20,
        min_vol_observations: int = 5,
        trading_days: int = 252,
        max_leverage: float = 1.0,
        max_drawdown: float | None = 0.15,
        drawdown_scale: float = 0.25,
        recovery_drawdown: float | None = None,
        cash_daily_return: float = 0.0,
        vol_on_unscaled: bool = True,
        cost_bps_hint: float = 0.0,
        name: str | None = None,
    ) -> None:
        if max_weight is not None and (
            not math.isfinite(max_weight) or not (0.0 < max_weight <= 1.0)
        ):
            raise ValueError(f"max_weight must be in (0, 1], got {max_weight!r}.")
        if target_annual_vol is not None and (
            not math.isfinite(target_annual_vol) or target_annual_vol <= 0.0
        ):
            raise ValueError(f"target_annual_vol must be > 0, got {target_annual_vol!r}.")
        if vol_window < 2:
            raise ValueError(f"vol_window must be >= 2, got {vol_window!r}.")
        if min_vol_observations < 2:
            raise ValueError(
                f"min_vol_observations must be >= 2, got {min_vol_observations!r}."
            )
        if trading_days < 1:
            raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")
        if not math.isfinite(max_leverage) or not (0.0 < max_leverage <= 1.0):
            raise ValueError(f"max_leverage must be in (0, 1], got {max_leverage!r}.")
        if max_drawdown is not None and (
            not math.isfinite(max_drawdown) or not (0.0 < max_drawdown < 1.0)
        ):
            raise ValueError(f"max_drawdown must be in (0, 1), got {max_drawdown!r}.")
        if not math.isfinite(drawdown_scale) or not (0.0 <= drawdown_scale <= 1.0):
            raise ValueError(f"drawdown_scale must be in [0, 1], got {drawdown_scale!r}.")
        if recovery_drawdown is not None and max_drawdown is not None and not (
            0.0 <= recovery_drawdown <= max_drawdown
        ):
            raise ValueError(
                f"recovery_drawdown must be in [0, max_drawdown={max_drawdown}], "
                f"got {recovery_drawdown!r}."
            )
        if not math.isfinite(cash_daily_return):
            raise ValueError(
                f"cash_daily_return must be finite, got {cash_daily_return!r}."
            )
        if not math.isfinite(cost_bps_hint) or cost_bps_hint < 0.0:
            raise ValueError(f"cost_bps_hint must be finite and >= 0, got {cost_bps_hint!r}.")

        self.inner: PortfolioStrategy = inner
        self.max_weight: float | None = max_weight
        self.target_annual_vol: float | None = target_annual_vol
        self.vol_window: int = vol_window
        self.min_vol_observations: int = min(min_vol_observations, vol_window)
        self.trading_days: int = trading_days
        self.max_leverage: float = float(max_leverage)
        self.max_drawdown: float | None = max_drawdown
        self.drawdown_scale: float = float(drawdown_scale)
        self.recovery_drawdown: float | None = recovery_drawdown
        self.cash_daily_return: float = float(cash_daily_return)
        self._active_cash_daily_return: float = float(cash_daily_return)
        self.vol_on_unscaled: bool = bool(vol_on_unscaled)
        self.cost_bps_hint: float = float(cost_bps_hint)
        self._name = name or f"risk_managed_{inner.name}"

        self._n_assets: int = 0
        self._return_window: deque[float] = deque(maxlen=vol_window)
        self._wealth: float = 1.0
        self._peak_wealth: float = 1.0
        self._brake_active: bool = False
        self._last_risky_weights: list[float] = []
        self._last_weights: list[float] = []
        self._drifted_weights: list[float] | None = None
        self._drifted_cash: float = 1.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def current_drawdown(self) -> float:
        if self._peak_wealth <= 0.0:
            return 1.0
        return max(0.0, 1.0 - self._wealth / self._peak_wealth)

    @property
    def brake_active(self) -> bool:
        return self._brake_active

    @property
    def realized_annual_vol(self) -> float | None:
        if len(self._return_window) < self.min_vol_observations:
            return None
        vals = list(self._return_window)
        mean = sum(vals) / float(len(vals))
        var = sum((r - mean) ** 2 for r in vals) / float(len(vals) - 1)
        return math.sqrt(max(0.0, var)) * math.sqrt(float(self.trading_days))

    def set_cash_daily_return(self, cash_daily_return: float) -> None:
        """Set the realized daily cash yield strictly after ``select_weights()``."""
        if not math.isfinite(cash_daily_return):
            raise ValueError(
                f"cash_daily_return must be finite, got {cash_daily_return!r}."
            )
        self._active_cash_daily_return = float(cash_daily_return)
        inner_hook = getattr(self.inner, "set_cash_daily_return", None)
        if callable(inner_hook):
            inner_hook(self._active_cash_daily_return)

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._active_cash_daily_return = self.cash_daily_return
        self.inner.reset(n_assets)
        self._return_window = deque(maxlen=self.vol_window)
        self._wealth = 1.0
        self._peak_wealth = 1.0
        self._brake_active = False
        self._last_risky_weights = [0.0] * n_assets
        self._last_weights = [0.0] * n_assets
        self._drifted_weights = None
        self._drifted_cash = 1.0

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        raw = self.inner.select_weights()
        total_raw = sum(raw)
        if total_raw <= 0.0:
            self._last_risky_weights = [0.0] * self._n_assets
            self._last_weights = [0.0] * self._n_assets
            return list(self._last_weights)

        weights = list(raw)

        # 1. Concentration cap (defines the unscaled risky basket)
        if self.max_weight is not None:
            target_total = min(total_raw, self._n_assets * self.max_weight)
            weights = project_capped_simplex(weights, cap=self.max_weight, total=target_total)

        self._last_risky_weights = list(weights)

        # 2. Realized volatility targeting into cash
        exposure_scale = self.max_leverage
        if self.target_annual_vol is not None:
            ann_vol = self.realized_annual_vol
            if ann_vol is not None and ann_vol > 1e-12:
                exposure_scale = min(exposure_scale, self.target_annual_vol / ann_vol)

        # 3. Drawdown circuit breaker
        if self._brake_active:
            exposure_scale *= self.drawdown_scale

        exposure_scale = max(0.0, min(1.0, exposure_scale))
        weights = [w * exposure_scale for w in weights]
        self._last_weights = weights
        return list(weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        weights = self._last_weights
        cash_weight = max(0.0, 1.0 - sum(weights))
        cash_ret = self._active_cash_daily_return
        gross_ret = (
            sum(w * r for w, r in zip(weights, rets, strict=True))
            + cash_weight * cash_ret
        )

        # Account for estimated drifted one-way turnover cost so drawdown stays
        # aligned with net backtest wealth when cost_bps_hint > 0.
        if self._drifted_weights is None:
            turnover = 0.0
        else:
            asset_diff = sum(
                abs(w - dw) for w, dw in zip(weights, self._drifted_weights, strict=True)
            )
            turnover = 0.5 * (asset_diff + abs(cash_weight - self._drifted_cash))
        tx_cost = turnover * (self.cost_bps_hint / 10_000.0)
        net_ret = (1.0 + gross_ret) * (1.0 - tx_cost) - 1.0

        denom = 1.0 + gross_ret
        if denom > _MIN_PRICE_RELATIVE:
            self._drifted_weights = [
                w * (1.0 + r) / denom for w, r in zip(weights, rets, strict=True)
            ]
            self._drifted_cash = cash_weight * (1.0 + cash_ret) / denom
        else:
            self._drifted_weights = [0.0] * self._n_assets
            self._drifted_cash = 1.0

        if self.vol_on_unscaled:
            risky_w = self._last_risky_weights
            risky_cash = max(0.0, 1.0 - sum(risky_w))
            vol_obs_ret = (
                sum(w * r for w, r in zip(risky_w, rets, strict=True))
                + risky_cash * cash_ret
            )
        else:
            vol_obs_ret = net_ret

        self._return_window.append(vol_obs_ret)
        self._wealth = max(_MIN_PRICE_RELATIVE, self._wealth * (1.0 + net_ret))
        self._peak_wealth = max(self._peak_wealth, self._wealth)

        if self.max_drawdown is not None:
            dd = self.current_drawdown
            if dd >= self.max_drawdown:
                self._brake_active = True
            elif self._brake_active:
                threshold = (
                    self.recovery_drawdown
                    if self.recovery_drawdown is not None
                    else self.max_drawdown
                )
                if dd < threshold:
                    self._brake_active = False

        self.inner.update(rets)
