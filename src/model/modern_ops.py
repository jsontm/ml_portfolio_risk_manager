"""Post-2019 Online Portfolio Selection (OPS), bandit, and scale-free meta-allocator strategies.

All strategies implement the strictly causal :class:`PortfolioStrategy` protocol using
Python 3.10+ standard library only (zero external runtime dependencies).
"""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Sequence
from typing import Literal

from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    PortfolioStrategy,
    _validate_asset_returns,
    project_simplex,
)


def _solve_log_barrier_simplex(
    cum_grad: Sequence[float],
    numerators: Sequence[float],
) -> list[float]:
    """Solve ``sum_i numerators[i] / (cum_grad[i] + lam) = 1`` for ``lam > -min(cum_grad)``.

    Uses exact analytical brackets ``[-min_L + c_min, -min_L + sum(c)]`` and safeguarded
    Newton-bisection (quadratic convergence in ~6-10 iterations to <1e-13).
    """
    n = len(cum_grad)
    if n == 0 or len(numerators) != n:
        raise ValueError("cum_grad and numerators must be non-empty with equal length.")
    if any(c <= 0.0 or not math.isfinite(c) for c in numerators):
        raise ValueError("All numerators must be finite and strictly positive.")

    min_g = min(cum_grad)
    # Shift by min_g so shifted_g >= 0 with at least one exact 0.0 for numerical precision.
    shifted = [g - min_g for g in cum_grad]
    total_c = sum(numerators)
    c_at_min = sum(c for s, c in zip(shifted, numerators, strict=True) if s <= 1e-15)
    c_at_min = max(c_at_min, min(numerators))

    # Solve sum_i c_i / (shifted_i + mu) = 1 for mu = lam + min_g > 0.
    lo = max(1e-15, c_at_min * (1.0 - 1e-12))
    hi = total_c * (1.0 + 1e-12)
    mu = 0.5 * (lo + hi)

    for _ in range(60):
        f_val = -1.0
        df_val = 0.0
        for s_i, c_i in zip(shifted, numerators, strict=True):
            denom = s_i + mu
            inv = 1.0 / denom
            f_val += c_i * inv
            df_val -= c_i * inv * inv

        if abs(f_val) <= 1e-13:
            break
        if f_val > 0.0:
            lo = mu
        else:
            hi = mu
        if hi - lo <= 1e-14 * max(1.0, abs(mu)):
            mu = 0.5 * (lo + hi)
            break
        if df_val < 0.0:
            cand = mu - f_val / df_val
            mu = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            mu = 0.5 * (lo + hi)

    weights = [c_i / (s_i + mu) for s_i, c_i in zip(shifted, numerators, strict=True)]
    total = sum(weights)
    return [w / total for w in weights]


class LogBarrierFTRLPortfolio:
    """Optimistic Log-Barrier FTRL for Online Portfolio Selection (Tsai, Lin & Li, NeurIPS 2023).

    Minimizes linearized log-wealth loss ``ell_t(w) = -log(w^T x_t)`` over the simplex with
    the self-concordant log-barrier regularizer ``phi(w) = -sum_i log(w_i)``, yielding
    data-dependent gradual-variation bounds in ``O(d log(1/eps))`` per round without
    assuming Lipschitzness or smoothness.

    Supports three optimism modes:
      - ``"multiplicative"`` (default, Tsai et al. 2023 Alg. 2): implicit multiplicative-gradient
        optimism ``w_i(lam) = (1 - eta_t * m_hat_i) / (eta_t * (L_{t-1, i} + lam))`` with
        stability clamp ``|eta_t * m_hat_i| <= 0.5``.
      - ``"prev_grad"``: dual-space optimistic gradient ``L_{t-1} + g_{t-1}``.
      - ``"none"``: standard non-optimistic Log-Barrier FTRL.

    Because the log-barrier Hessian at ``1/d`` scales as ``d^2`` (``d`` times stiffer than
    negative entropy), ``scale_eta_by_dim=True`` (default) scales the learning rate by ``d``
    so portfolio weights adapt meaningfully instead of degenerating to Equal-Weight.
    """

    def __init__(
        self,
        eta: float = 1.0,
        *,
        adaptive_lr: bool = True,
        scale_eta_by_dim: bool = True,
        optimism: Literal["multiplicative", "prev_grad", "none"] = "multiplicative",
        name: str | None = None,
    ) -> None:
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta!r}.")
        if optimism not in {"multiplicative", "prev_grad", "none"}:
            raise ValueError(
                f"optimism must be 'multiplicative', 'prev_grad', or 'none', got {optimism!r}."
            )

        self.eta: float = float(eta)
        self.adaptive_lr: bool = adaptive_lr
        self.scale_eta_by_dim: bool = scale_eta_by_dim
        self.optimism: Literal["multiplicative", "prev_grad", "none"] = optimism
        self._name = name or f"log_barrier_ftrl_{optimism}"

        self._n_assets: int = 0
        self._cum_grad: list[float] = []
        self._last_grad: list[float] = []
        self._last_mult_grad: list[float] = []
        self._cum_local_var: float = 0.0
        self._weights: list[float] = []
        self._step: int = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._cum_grad = [0.0] * n_assets
        self._last_grad = [-1.0] * n_assets
        self._last_mult_grad = [-1.0 / float(n_assets)] * n_assets
        self._cum_local_var = 0.0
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

        # Dual gradient g_t = -x_t / (w_t^T x_t), mult gradient m_t = w_t * g_t in [-1, 0].
        grad = [-rel / portfolio_rel for rel in x_t]
        mult_grad = [w * g for w, g in zip(self._weights, grad, strict=True)]

        # Data-dependent local-norm variation V_t (Tsai, Lin & Li, NeurIPS 2023):
        # stays small on calm equity data while decaying O(1/sqrt(t)) under adversarial shocks.
        if self.optimism == "multiplicative":
            local_var = sum(
                (m_i - pm_i) ** 2
                for m_i, pm_i in zip(mult_grad, self._last_mult_grad, strict=True)
            )
        elif self.optimism == "prev_grad":
            local_var = sum(
                (w_i * (g_i - pg_i)) ** 2
                for w_i, g_i, pg_i in zip(self._weights, grad, self._last_grad, strict=True)
            )
        else:
            local_var = sum(
                (w_i * (g_i + 1.0)) ** 2 for w_i, g_i in zip(self._weights, grad, strict=True)
            )

        self._cum_local_var += local_var
        for idx, g_i in enumerate(grad):
            self._cum_grad[idx] += g_i

        self._last_grad = grad
        self._last_mult_grad = mult_grad
        self._step += 1

        base_eta = self.eta * float(self._n_assets) if self.scale_eta_by_dim else self.eta
        eta_t = (
            base_eta / math.sqrt(1.0 + self._cum_local_var) if self.adaptive_lr else base_eta
        )

        if self.optimism == "multiplicative":
            # Enforce stability invariant |eta_t * m_hat_i| <= 0.5 (centered around mean -1/d).
            mean_m = sum(mult_grad) / float(self._n_assets)
            numerators: list[float] = []
            for m_i in mult_grad:
                delta = max(-0.5, min(0.5, eta_t * (m_i - mean_m)))
                numerators.append((1.0 - delta) / eta_t)
            effective_grad = self._cum_grad
        elif self.optimism == "prev_grad":
            numerators = [1.0 / eta_t] * self._n_assets
            effective_grad = [
                cg + g_prev for cg, g_prev in zip(self._cum_grad, grad, strict=True)
            ]
        else:
            numerators = [1.0 / eta_t] * self._n_assets
            effective_grad = self._cum_grad

        self._weights = _solve_log_barrier_simplex(effective_grad, numerators)


def _solve_composite_log_barrier_simplex(
    cum_grad: Sequence[float],
    numerators: Sequence[float],
    anchor: Sequence[float] | None,
    penalty: float,
) -> list[float]:
    """Solve ``argmin_{w in Delta_d} <L, w> - sum_i c_i log(w_i) + penalty * ||w - anchor||_1``.

    Exact 1D KKT primal-dual solver in ``O(d log(1/eps))`` using analytical brackets
    ``[c_min, 2 * penalty + sum(c)]``, safeguarded Newton-bisection, and an ``O(d)``
    zero-trade fast path when ``max_i (c_i/a_i - L_i) - min_i (c_i/a_i - L_i) <= 2 * penalty``.
    Reduces identically to :func:`_solve_log_barrier_simplex` when ``penalty == 0`` or
    ``anchor is None``.
    """
    n = len(cum_grad)
    if n == 0 or len(numerators) != n:
        raise ValueError("cum_grad and numerators must be non-empty with equal length.")
    if any(c <= 0.0 or not math.isfinite(c) for c in numerators):
        raise ValueError("All numerators must be finite and strictly positive.")
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError(f"penalty must be finite and >= 0, got {penalty!r}.")

    if anchor is None or penalty <= 0.0:
        return _solve_log_barrier_simplex(cum_grad, numerators)
    if len(anchor) != n:
        raise ValueError("anchor must have the same length as cum_grad.")

    min_g = min(cum_grad)
    shifted = [g - min_g for g in cum_grad]
    a = [max(0.0, float(x)) for x in anchor]
    a_sum = sum(a)

    # Exact O(d) zero-trade fast path when anchor strictly satisfies the composite L1 KKT band.
    if abs(a_sum - 1.0) <= 1e-14 and all(ai > 0.0 for ai in a):
        resids = [c_i / a_i - s_i for c_i, a_i, s_i in zip(numerators, a, shifted, strict=True)]
        if max(resids) - min(resids) <= 2.0 * penalty + 1e-14:
            return [ai / a_sum for ai in a]

    total_c = sum(numerators)
    c_at_min = sum(c for s, c in zip(shifted, numerators, strict=True) if s <= 1e-15)
    c_at_min = max(c_at_min, min(numerators))

    two_lam = 2.0 * penalty
    lo = max(1e-15, c_at_min * (1.0 - 1e-12))
    hi = two_lam + total_c * (1.0 + 1e-12)
    mu = 0.5 * (lo + hi)

    for _ in range(60):
        f_val = -1.0
        df_val = 0.0
        for s_i, c_i, a_i in zip(shifted, numerators, a, strict=True):
            d_lo = s_i + mu
            w_lo = c_i / d_lo
            if a_i <= 0.0 or w_lo > a_i:
                f_val += w_lo
                df_val -= w_lo / d_lo
            else:
                d_hi = d_lo - two_lam
                if d_hi > 0.0:
                    w_hi = c_i / d_hi
                    if w_hi < a_i:
                        f_val += w_hi
                        df_val -= w_hi / d_hi
                    else:
                        f_val += a_i
                else:
                    f_val += a_i

        if abs(f_val) <= 1e-13:
            break
        if f_val > 0.0:
            lo = mu
        else:
            hi = mu
        if hi - lo <= 1e-14 * max(1.0, abs(mu)):
            mu = 0.5 * (lo + hi)
            break
        if df_val < -1e-15:
            cand = mu - f_val / df_val
            mu = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            mu = 0.5 * (lo + hi)

    weights: list[float] = []
    for s_i, c_i, a_i in zip(shifted, numerators, a, strict=True):
        d_lo = s_i + mu
        w_lo = c_i / d_lo
        if a_i <= 0.0 or w_lo > a_i:
            weights.append(w_lo)
        else:
            d_hi = d_lo - two_lam
            if d_hi > 0.0:
                w_hi = c_i / d_hi
                weights.append(w_hi if w_hi < a_i else a_i)
            else:
                weights.append(a_i)
    total = sum(weights)
    return [w / total for w in weights]


class CompositeCostLBFTRLPortfolio:
    """Composite Transaction-Cost-Aware Optimistic Log-Barrier FTRL.

    Jointly solves the non-smooth L1 turnover penalty inside the Log-Barrier FTRL primal step:
        ``argmin_{w in Delta_d} <L_t, w> - sum_i c_i log(w_i) + lam * ||w - w_t^drift||_1``
    in a single exact ``O(d log(1/eps))`` safeguarded 1D Newton solve anchored at the exact
    causal pre-rebalance drifted weights ``w_t^drift``. Unlike a post-hoc wrapper, this embeds
    proportional friction directly into the dual optimality conditions while preserving strict
    simplex interiority (``w_i > 0``) and reducing bit-for-bit to
    :class:`LogBarrierFTRLPortfolio` when ``turnover_penalty == 0``.
    """

    def __init__(
        self,
        eta: float = 1.5,
        *,
        turnover_penalty: float | None = None,
        cost_bps_hint: float = 10.0,
        adaptive_lr: bool = True,
        scale_eta_by_dim: bool = True,
        optimism: Literal["multiplicative", "prev_grad", "none"] = "multiplicative",
        discount_gamma: float = 1.0,
        ref_horizon: float = 252.0,
        name: str = "composite_lb_ftrl",
    ) -> None:
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta!r}.")
        if turnover_penalty is not None and (
            not math.isfinite(turnover_penalty) or turnover_penalty < 0.0
        ):
            raise ValueError(
                f"turnover_penalty must be None or finite >= 0, got {turnover_penalty!r}."
            )
        if not math.isfinite(cost_bps_hint) or cost_bps_hint < 0.0:
            raise ValueError(f"cost_bps_hint must be finite and >= 0, got {cost_bps_hint!r}.")
        if optimism not in {"multiplicative", "prev_grad", "none"}:
            raise ValueError(
                f"optimism must be 'multiplicative', 'prev_grad', or 'none', got {optimism!r}."
            )
        if not math.isfinite(discount_gamma) or not (0.0 < discount_gamma <= 1.0):
            raise ValueError(
                f"discount_gamma must be finite and in (0, 1], got {discount_gamma!r}."
            )
        if not math.isfinite(ref_horizon) or ref_horizon <= 0.0:
            raise ValueError(f"ref_horizon must be finite and > 0, got {ref_horizon!r}.")

        self.eta: float = float(eta)
        self.turnover_penalty: float | None = (
            float(turnover_penalty) if turnover_penalty is not None else None
        )
        self.cost_bps_hint: float = float(cost_bps_hint)
        self.adaptive_lr: bool = adaptive_lr
        self.scale_eta_by_dim: bool = scale_eta_by_dim
        self.optimism: Literal["multiplicative", "prev_grad", "none"] = optimism
        self.discount_gamma: float = float(discount_gamma)
        self.ref_horizon: float = float(ref_horizon)
        self._name = name

        self._n_assets: int = 0
        self._cum_grad: list[float] = []
        self._last_grad: list[float] = []
        self._last_mult_grad: list[float] = []
        self._cum_local_var: float = 0.0
        self._eff_horizon: float = 0.0
        self._weights: list[float] = []
        self._drifted_weights: list[float] | None = None
        self._step: int = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def effective_penalty(self) -> float:
        """Active L1 composite penalty used in the primal simplex step."""
        if self.turnover_penalty is not None:
            base_pen = self.turnover_penalty
        elif self.cost_bps_hint <= 0.0:
            base_pen = 0.0
        else:
            base_pen = 0.03 + 20.0 * (self.cost_bps_hint / 10_000.0)

        if self.discount_gamma >= 1.0 or base_pen <= 0.0:
            return base_pen

        eff_n = max(1.0, self._eff_horizon)
        return base_pen * min(1.0, eff_n / self.ref_horizon)

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._cum_grad = [0.0] * n_assets
        self._last_grad = [-1.0] * n_assets
        self._last_mult_grad = [-1.0 / float(n_assets)] * n_assets
        self._cum_local_var = 0.0
        self._eff_horizon = 0.0
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._drifted_weights = None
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
            sum(map(operator.mul, self._weights, x_t)),
        )
        # Exact causal pre-rebalance drifted weights after day t returns realize.
        self._drifted_weights = [
            w * rel / portfolio_rel for w, rel in zip(self._weights, x_t, strict=True)
        ]

        grad = [-rel / portfolio_rel for rel in x_t]
        mult_grad = [w * g for w, g in zip(self._weights, grad, strict=True)]

        if self.optimism == "multiplicative":
            local_var = sum(
                (m_i - pm_i) ** 2
                for m_i, pm_i in zip(mult_grad, self._last_mult_grad, strict=True)
            )
        elif self.optimism == "prev_grad":
            local_var = sum(
                (w_i * (g_i - pg_i)) ** 2
                for w_i, g_i, pg_i in zip(self._weights, grad, self._last_grad, strict=True)
            )
        else:
            local_var = sum(
                (w_i * (g_i + 1.0)) ** 2 for w_i, g_i in zip(self._weights, grad, strict=True)
            )

        gamma = self.discount_gamma
        if gamma < 1.0:
            self._cum_local_var = gamma * self._cum_local_var + local_var
            self._eff_horizon = gamma * self._eff_horizon + 1.0
            for idx, g_i in enumerate(grad):
                self._cum_grad[idx] = gamma * self._cum_grad[idx] + g_i
        else:
            self._cum_local_var += local_var
            self._eff_horizon += 1.0
            for idx, g_i in enumerate(grad):
                self._cum_grad[idx] += g_i

        self._last_grad = grad
        self._last_mult_grad = mult_grad
        self._step += 1

        base_eta = self.eta * float(self._n_assets) if self.scale_eta_by_dim else self.eta
        if gamma < 1.0:
            steady_h = 1.0 / (1.0 - gamma)
            base_eta *= math.sqrt(self.ref_horizon / min(self.ref_horizon, steady_h))
        eta_t = (
            base_eta / math.sqrt(1.0 + self._cum_local_var) if self.adaptive_lr else base_eta
        )

        if self.optimism == "multiplicative":
            mean_m = sum(mult_grad) / float(self._n_assets)
            numerators = [
                (1.0 - max(-0.5, min(0.5, eta_t * (m_i - mean_m)))) / eta_t
                for m_i in mult_grad
            ]
            effective_grad = self._cum_grad
        elif self.optimism == "prev_grad":
            numerators = [1.0 / eta_t] * self._n_assets
            effective_grad = [
                cg + g_prev for cg, g_prev in zip(self._cum_grad, grad, strict=True)
            ]
        else:
            numerators = [1.0 / eta_t] * self._n_assets
            effective_grad = self._cum_grad

        self._weights = _solve_composite_log_barrier_simplex(
            effective_grad,
            numerators,
            self._drifted_weights,
            self.effective_penalty,
        )


class SoftBayesPortfolio:
    """Soft-Bayes Online Portfolio Selection (Orseau, Lattimore & Legg, ALT 2017).

    Pure ``O(d)``-per-round fast-rate universal log-loss update interpolating between
    previous weights and Bayesian posterior wealth weights:
        ``w_{t+1, i} = (1 - eta_t) * w_{t, i} + eta_t * w_{t, i} * x_{t, i} / (w_t^T x_t)``.
    """

    def __init__(
        self,
        eta: float = 0.5,
        *,
        adaptive_lr: bool = True,
        name: str = "soft_bayes",
    ) -> None:
        if not math.isfinite(eta) or not (0.0 < eta <= 1.0):
            raise ValueError(f"eta must be in (0, 1], got {eta!r}.")
        self.eta: float = float(eta)
        self.adaptive_lr: bool = adaptive_lr
        self._name = name
        self._n_assets: int = 0
        self._weights: list[float] = []
        self._step: int = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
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
        self._step += 1
        if self.adaptive_lr:
            eta_t = min(1.0, self.eta * math.sqrt(float(self._n_assets) / float(self._step)))
        else:
            eta_t = self.eta

        one_minus = 1.0 - eta_t
        updated = [
            one_minus * w + eta_t * (w * rel / portfolio_rel)
            for w, rel in zip(self._weights, x_t, strict=True)
        ]
        total = sum(updated)
        self._weights = [w / total for w in updated] if total > 0.0 else [
            1.0 / float(self._n_assets)
        ] * self._n_assets


def _matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    mul = operator.mul
    return [sum(map(mul, row, vec)) for row in mat]


def _cholesky_factor(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute lower-triangular Cholesky factor ``L`` such that ``L @ L.T == mat`` (SPD)."""
    n = len(mat)
    mul = operator.mul
    l_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = l_mat[i]
        mat_row_i = mat[i]
        for j in range(i):
            row_j = l_mat[j]
            s = sum(map(mul, row_i[:j], row_j[:j]))
            row_i[j] = (mat_row_i[j] - s) / row_j[j]
        diag_s = sum(map(mul, row_i[:i], row_i[:i]))
        row_i[i] = math.sqrt(max(1e-15, mat_row_i[i] - diag_s))
    return l_mat


def _cholesky_solve_with_factor(
    l_mat: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> list[float]:
    """Solve ``(L @ L.T) x = rhs`` in ``O(d^2)`` given lower-triangular ``L``."""
    n = len(rhs)
    mul = operator.mul
    y = [0.0] * n
    for i in range(n):
        row_i = l_mat[i]
        y[i] = (rhs[i] - sum(map(mul, row_i[:i], y[:i]))) / row_i[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, n):
            s += l_mat[k][i] * x[k]
        x[i] = (y[i] - s) / l_mat[i][i]
    return x


def _cholesky_inverse_from_factor(l_mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute exact symmetric inverse ``L^{-T} @ L^{-1}`` from lower-triangular ``L``."""
    n = len(l_mat)
    mul = operator.mul
    cols = [[0.0] * n for _ in range(n)]
    for j in range(n):
        col = cols[j]
        col[j] = 1.0 / l_mat[j][j]
        for i in range(j + 1, n):
            row_i = l_mat[i]
            col[i] = -sum(map(mul, row_i[j:i], col[j:i])) / row_i[i]
    inv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ci = cols[i]
        row_inv = inv[i]
        for j in range(i, n):
            val = sum(map(mul, ci[j:], cols[j][j:]))
            row_inv[j] = val
            inv[j][i] = val
    return inv


def _cholesky_inverse(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute exact symmetric inverse of SPD ``mat`` via ``L^{-T} @ L^{-1}``."""
    return _cholesky_inverse_from_factor(_cholesky_factor(mat))


def _project_mahalanobis_simplex(
    y: Sequence[float],
    mat_a: Sequence[Sequence[float]],
    warm_start: Sequence[float],
    *,
    lipschitz_bound: float,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> list[float]:
    """Solve ``argmin_{w in Delta_d} 0.5 * (w - y)^T A (w - y)`` via warm-started FISTA."""
    if min(y) >= 0.0 and abs(sum(y) - 1.0) <= 1e-11:
        s_y = sum(y)
        return [yi / s_y for yi in y]

    step = 1.0 / max(1e-12, lipschitz_bound)
    d = len(y)
    inv_d = 1.0 / float(d)
    w = list(warm_start)
    z = list(warm_start)
    t_fista = 1.0
    ay = _matvec(mat_a, y)
    mul = operator.mul
    sub = operator.sub

    for _ in range(max_iter):
        az = _matvec(mat_a, z)
        grad = list(map(sub, az, ay))

        # KKT duality gap on the simplex: max_i <grad, z - e_i> = <grad, z> - min_i grad_i.
        if sum(map(mul, grad, z)) - min(grad) <= tol:
            w = z
            break

        # Project gradient onto simplex tangent plane (invariant under project_simplex,
        # eliminates normal-direction numerical noise).
        mean_g = sum(grad) * inv_d
        cand = [zi - step * (gi - mean_g) for zi, gi in zip(z, grad, strict=True)]
        w_next = project_simplex(cand, z=1.0)

        # Adaptive restart if momentum opposes descent direction.
        if sum((zi - wn) * (wn - wi) for zi, wn, wi in zip(z, w_next, w, strict=True)) > 0.0:
            t_fista = 1.0
            z = list(w_next)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            z = [wn + mom * (wn - wi) for wn, wi in zip(w_next, w, strict=True)]
            t_fista = t_next
        w = w_next

    return w


class DampedOnlineNewtonPortfolio:
    """Curvature-adaptive Damped Online Newton Step (Hazan et al. 2007; Mhammedi & Rakhlin 2022).

    Maintains ``A_t = eff_damping * I + sum_{s=1}^t g_s g_s^T`` and its inverse ``A_t^{-1}``
    in ``O(d^2)`` per round via Sherman-Morrison rank-1 updates (with periodic exact Cholesky
    inverse refreshes every ``refresh_interval`` steps to eliminate long-horizon drift),
    followed by warm-started FISTA Mahalanobis simplex projection using the exact simplex
    tangent-space smoothness bound ``L_tan = eff_damping + sum_{s=1}^t ||g_s - mean(g_s) 1||_2^2``.

    When ``scale_damping_by_dim=True`` (default), ``eff_damping = damping * n_assets`` so the
    initial diagonal matches ``||g_t||_2^2 ~ d`` across both small and large universes.
    """

    def __init__(
        self,
        beta: float = 0.25,
        *,
        damping: float = 4.0,
        scale_damping_by_dim: bool = True,
        refresh_interval: int = 250,
        max_proj_iter: int = 40,
        proj_tol: float = 1e-8,
        name: str = "damped_ons",
    ) -> None:
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta!r}.")
        if not math.isfinite(damping) or damping <= 0.0:
            raise ValueError(f"damping must be finite and > 0, got {damping!r}.")
        if refresh_interval < 0:
            raise ValueError(f"refresh_interval must be >= 0, got {refresh_interval!r}.")
        if max_proj_iter < 1:
            raise ValueError(f"max_proj_iter must be >= 1, got {max_proj_iter!r}.")
        if not math.isfinite(proj_tol) or proj_tol <= 0.0:
            raise ValueError(f"proj_tol must be finite and > 0, got {proj_tol!r}.")

        self.beta: float = float(beta)
        self.damping: float = float(damping)
        self.scale_damping_by_dim: bool = scale_damping_by_dim
        self.refresh_interval: int = refresh_interval
        self.max_proj_iter: int = max_proj_iter
        self.proj_tol: float = float(proj_tol)
        self._name = name

        self._n_assets: int = 0
        self._step: int = 0
        self._effective_damping: float = 0.0
        self._weights: list[float] = []
        self._mat_a: list[list[float]] = []
        self._mat_a_inv: list[list[float]] = []
        self._tangent_lipschitz: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._weights = [1.0 / float(n_assets)] * n_assets
        eff_damping = self.damping * float(n_assets) if self.scale_damping_by_dim else self.damping
        self._effective_damping = eff_damping
        self._mat_a = [
            [eff_damping if i == j else 0.0 for j in range(n_assets)]
            for i in range(n_assets)
        ]
        inv_damp = 1.0 / eff_damping
        self._mat_a_inv = [
            [inv_damp if i == j else 0.0 for j in range(n_assets)]
            for i in range(n_assets)
        ]
        self._tangent_lipschitz = eff_damping

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        portfolio_rel = max(
            _MIN_PRICE_RELATIVE,
            sum(map(operator.mul, self._weights, x_t)),
        )
        inv_rel = -1.0 / portfolio_rel
        grad = [rel * inv_rel for rel in x_t]
        self._step += 1

        # Exact O(d^2) rank-1 update to A_t and Sherman-Morrison update to A_t^{-1}.
        u = _matvec(self._mat_a_inv, grad)
        denom = 1.0 + sum(map(operator.mul, grad, u))
        inv_denom = 1.0 / max(1e-15, denom)

        d = self._n_assets
        mat_a = self._mat_a
        mat_inv = self._mat_a_inv
        for i in range(d):
            gi = grad[i]
            ui = u[i]
            ui_scaled = ui * inv_denom
            row_a = mat_a[i]
            row_inv = mat_inv[i]
            for j in range(i, d):
                new_a = row_a[j] + gi * grad[j]
                row_a[j] = new_a
                mat_a[j][i] = new_a

                new_inv = row_inv[j] - ui_scaled * u[j]
                row_inv[j] = new_inv
                mat_inv[j][i] = new_inv

        if self.refresh_interval > 0 and self._step % self.refresh_interval == 0:
            self._mat_a_inv = _cholesky_inverse(mat_a)
            mat_inv = self._mat_a_inv

        # Exact simplex tangent-space smoothness upper bound (orthogonal to 1_d).
        mean_g = sum(grad) / float(d)
        self._tangent_lipschitz += sum((g - mean_g) ** 2 for g in grad)

        # Unconstrained Newton step y = w_t - (1 / beta) * A_t^{-1} g_t.
        newton_dir = _matvec(mat_inv, grad)
        inv_beta = 1.0 / self.beta
        y = [w - inv_beta * nd for w, nd in zip(self._weights, newton_dir, strict=True)]

        # Exact closed-form Mahalanobis projection onto {1^T w = 1}:
        # w_eq = y - ((sum(y) - 1) / (1^T A_t^{-1} 1)) * A_t^{-1} 1.
        # Whenever w_eq >= 0, it is the exact KKT simplex projection in zero FISTA iterations.
        inv_ones = [sum(row) for row in mat_inv]
        denom_ones = sum(inv_ones)
        if denom_ones > 1e-15:
            lam_eq = (sum(y) - 1.0) / denom_ones
            w_eq = [yi - lam_eq * io for yi, io in zip(y, inv_ones, strict=True)]
            if min(w_eq) >= -1e-12:
                w_pos = [max(0.0, wi) for wi in w_eq]
                total = sum(w_pos)
                self._weights = [wi / total for wi in w_pos]
                return

        self._weights = _project_mahalanobis_simplex(
            y,
            mat_a,
            self._weights,
            lipschitz_bound=self._tangent_lipschitz,
            max_iter=self.max_proj_iter,
            tol=self.proj_tol,
        )


class LogBarrierONSPortfolio:
    """Log-Barrier-Augmented Online Newton Step (LB-ONS; Mhammedi & Rakhlin, NeurIPS 2022).

    Combines second-order empirical gradient curvature ``G_t = (damping_per_asset * d) I +
    sum_{s=1}^t g_s g_s^T`` with the self-concordant log-barrier Hessian
    ``barrier_weight * diag(1 / w_i^2)`` to form ``H_t = G_t + barrier_weight * diag(1 / w_i^2)``.
    Solves the exact simplex-tangent Newton direction via Cholesky factorization and enforces
    strict simplex interiority (``w_i > 0``) via backtracking line search—eliminating boundary
    corner-collapse and Mahalanobis projection stall in regime-switching markets.
    """

    def __init__(
        self,
        *,
        beta: float = 0.5,
        damping_per_asset: float = 2.0,
        barrier_weight: float = 0.15,
        min_weight: float = 1e-4,
        name: str = "lb_ons",
    ) -> None:
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta!r}.")
        if not math.isfinite(damping_per_asset) or damping_per_asset <= 0.0:
            raise ValueError(
                f"damping_per_asset must be finite and > 0, got {damping_per_asset!r}."
            )
        if not math.isfinite(barrier_weight) or barrier_weight < 0.0:
            raise ValueError(f"barrier_weight must be finite and >= 0, got {barrier_weight!r}.")
        if not math.isfinite(min_weight) or min_weight <= 0.0:
            raise ValueError(f"min_weight must be finite and > 0, got {min_weight!r}.")

        self.beta: float = float(beta)
        self.damping_per_asset: float = float(damping_per_asset)
        self.barrier_weight: float = float(barrier_weight)
        self.min_weight: float = float(min_weight)
        self._name = name

        self._n_assets: int = 0
        self._weights: list[float] = []
        self._mat_g: list[list[float]] = []

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._weights = [1.0 / float(n_assets)] * n_assets
        base = self.damping_per_asset * float(n_assets)
        self._mat_g = [
            [base if i == j else 0.0 for j in range(n_assets)]
            for i in range(n_assets)
        ]

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        d = self._n_assets
        if d == 1:
            return

        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        portfolio_rel = max(
            _MIN_PRICE_RELATIVE,
            sum(map(operator.mul, self._weights, x_t)),
        )
        inv_rel = -1.0 / portfolio_rel
        grad = [rel * inv_rel for rel in x_t]

        mat_g = self._mat_g
        for i in range(d):
            gi = grad[i]
            row = mat_g[i]
            for j in range(i, d):
                val = row[j] + gi * grad[j]
                row[j] = val
                mat_g[j][i] = val

        # Local barrier-augmented Hessian H_t = G_t + barrier_weight * diag(1 / w_i^2).
        h_mat = [list(row) for row in mat_g]
        if self.barrier_weight > 0.0:
            bw = self.barrier_weight
            for i, wi in enumerate(self._weights):
                h_mat[i][i] += bw / max(1e-8, wi * wi)

        # Single Cholesky factorization for both H_t^{-1} g_t and H_t^{-1} 1.
        l_mat = _cholesky_factor(h_mat)
        d_grad = _cholesky_solve_with_factor(l_mat, grad)
        d_ones = _cholesky_solve_with_factor(l_mat, [1.0] * d)
        lam = sum(d_grad) / max(1e-15, sum(d_ones))

        inv_beta = 1.0 / self.beta
        step_dir = [-(dg - lam * do) * inv_beta for dg, do in zip(d_grad, d_ones, strict=True)]

        floor = min(self.min_weight, 0.1 / float(d))
        alpha = 1.0
        for _ in range(16):
            cand = [w + alpha * sd for w, sd in zip(self._weights, step_dir, strict=True)]
            if min(cand) > floor:
                total = sum(cand)
                self._weights = [c / total for c in cand]
                return
            alpha *= 0.5


class VolumetricBarrierFTRLPortfolio:
    """Volumetric-Barrier FTRL for Online Portfolio Selection (VB-FTRL; Jezequel et al. 2025).

    Minimizes the exact exp-concave second-order log-wealth surrogate regularized by the
    Vaidya / Volumetric Barrier ``0.5 * log det(mu * diag(w^{-2}) + beta * G_t)`` plus a
    lightweight log-barrier over the simplex interior:
        ``F_t(w) = 0.5 * beta * w^T G_t w + (1 + beta) <L_t, w>
                   - lb * sum_i log(w_i) + 0.5 * gamma * log det(mu * diag(w^{-2}) + beta * G_t)``.

    Because ``V(w) = 0.5 * log det(M(w))`` has exact leverage-weighted gradient
    ``dV/dw_i = -sigma_i(w) / w_i`` (where ``sigma_i = mu * w_i^{-2} * [M^{-1}]_{ii} in (0, 1)``)
    and exact globally SPD Hessian ``nabla^2 V = D (3 diag(sigma) - 2 A o A) D >= D diag(sigma) D``,
    warm-started damped simplex Newton converges quadratically in ``O(d^3)`` per round
    independent of horizon ``T`` while automatically loosening the barrier along high-curvature
    market directions and protecting against boundary collapse.
    """

    def __init__(
        self,
        *,
        beta: float = 0.5,
        damping_per_asset: float = 0.5,
        log_barrier_weight: float = 0.05,
        vol_barrier_weight: float = 0.30,
        barrier_mu: float = 1.0,
        scale_barrier_by_dim: bool = True,
        max_newton_iter: int = 3,
        kkt_tol: float = 1e-6,
        min_weight: float = 1e-6,
        name: str = "vb_ftrl",
    ) -> None:
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta!r}.")
        if not math.isfinite(damping_per_asset) or damping_per_asset <= 0.0:
            raise ValueError(
                f"damping_per_asset must be finite and > 0, got {damping_per_asset!r}."
            )
        if not math.isfinite(log_barrier_weight) or log_barrier_weight < 0.0:
            raise ValueError(
                f"log_barrier_weight must be finite and >= 0, got {log_barrier_weight!r}."
            )
        if not math.isfinite(vol_barrier_weight) or vol_barrier_weight < 0.0:
            raise ValueError(
                f"vol_barrier_weight must be finite and >= 0, got {vol_barrier_weight!r}."
            )
        if log_barrier_weight == 0.0 and vol_barrier_weight == 0.0:
            raise ValueError(
                "At least one of log_barrier_weight or vol_barrier_weight must be > 0."
            )
        if not math.isfinite(barrier_mu) or barrier_mu <= 0.0:
            raise ValueError(f"barrier_mu must be finite and > 0, got {barrier_mu!r}.")
        if max_newton_iter < 1:
            raise ValueError(f"max_newton_iter must be >= 1, got {max_newton_iter!r}.")
        if not math.isfinite(kkt_tol) or kkt_tol <= 0.0:
            raise ValueError(f"kkt_tol must be finite and > 0, got {kkt_tol!r}.")
        if not math.isfinite(min_weight) or min_weight <= 0.0:
            raise ValueError(f"min_weight must be finite and > 0, got {min_weight!r}.")

        self.beta: float = float(beta)
        self.damping_per_asset: float = float(damping_per_asset)
        self.log_barrier_weight: float = float(log_barrier_weight)
        self.vol_barrier_weight: float = float(vol_barrier_weight)
        self.barrier_mu: float = float(barrier_mu)
        self.scale_barrier_by_dim: bool = scale_barrier_by_dim
        self.max_newton_iter: int = max_newton_iter
        self.kkt_tol: float = float(kkt_tol)
        self.min_weight: float = float(min_weight)
        self._name = name

        self._n_assets: int = 0
        self._eff_lb: float = 0.0
        self._eff_gamma: float = 0.0
        self._eff_mu: float = 0.0
        self._weights: list[float] = []
        self._lin_grad: list[float] = []
        self._mat_bg: list[list[float]] = []

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        inv_dim = (1.0 / float(n_assets)) if self.scale_barrier_by_dim else 1.0
        self._eff_lb = self.log_barrier_weight * inv_dim
        self._eff_gamma = self.vol_barrier_weight * inv_dim
        self._eff_mu = self.barrier_mu * inv_dim
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._lin_grad = [0.0] * n_assets
        base = self.beta * self.damping_per_asset * float(n_assets)
        self._mat_bg = [
            [base if i == j else 0.0 for j in range(n_assets)]
            for i in range(n_assets)
        ]

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def _objective_grad_hess(
        self,
        w: Sequence[float],
    ) -> tuple[float, list[float], list[list[float]]]:
        """Evaluate exact objective ``F_t(w)``, gradient, and SPD Hessian at interior ``w``."""
        d = self._n_assets
        mul = operator.mul
        mat_bg = self._mat_bg
        lin_g = self._lin_grad
        mu = self._eff_mu
        gamma = self._eff_gamma
        lb = self._eff_lb

        bg_w = [sum(map(mul, row, w)) for row in mat_bg]
        inv_w = [1.0 / wi for wi in w]
        inv_w2 = [iw * iw for iw in inv_w]

        # M(w) = mu * diag(w^{-2}) + beta * G_t (SPD).
        m_mat = [list(row) for row in mat_bg]
        for i in range(d):
            m_mat[i][i] += mu * inv_w2[i]

        l_m = _cholesky_factor(m_mat)
        logdet_half = sum(math.log(l_m[i][i]) for i in range(d))
        p_mat = _cholesky_inverse_from_factor(l_m)

        # Leverage scores sigma_i(w) = mu * w_i^{-2} * [M(w)^{-1}]_{ii} in (0, 1).
        sigmas = [mu * inv_w2[i] * p_mat[i][i] for i in range(d)]

        quad = 0.5 * sum(map(mul, w, bg_w))
        lin = sum(map(mul, lin_g, w))
        log_b = -lb * sum(math.log(wi) for wi in w) if lb > 0.0 else 0.0
        obj = quad + lin + log_b + gamma * logdet_half

        grad = [
            bg_w[i] + lin_g[i] - (lb + gamma * sigmas[i]) * inv_w[i]
            for i in range(d)
        ]

        hess = [list(row) for row in mat_bg]
        coef = -2.0 * gamma * (mu * mu)
        inv_w3 = [inv_w2[i] * inv_w[i] for i in range(d)]
        for i in range(d):
            hess[i][i] += (lb + 3.0 * gamma * sigmas[i]) * inv_w2[i]
            if gamma > 0.0:
                p_row = p_mat[i]
                c_i = coef * inv_w3[i]
                h_row = hess[i]
                for j in range(i, d):
                    p_ij = p_row[j]
                    term = c_i * inv_w3[j] * (p_ij * p_ij)
                    h_row[j] += term
                    if i != j:
                        hess[j][i] += term
        return obj, grad, hess

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        d = self._n_assets
        if d == 1:
            return

        mul = operator.mul
        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        portfolio_rel = max(_MIN_PRICE_RELATIVE, sum(map(mul, self._weights, x_t)))
        inv_rel = -1.0 / portfolio_rel
        g_t = [rel * inv_rel for rel in x_t]

        beta = self.beta
        one_plus_beta = 1.0 + beta
        mat_bg = self._mat_bg
        lin_g = self._lin_grad
        for i in range(d):
            gi = g_t[i]
            lin_g[i] += one_plus_beta * gi
            bgi = beta * gi
            row = mat_bg[i]
            for j in range(i, d):
                val = row[j] + bgi * g_t[j]
                row[j] = val
                mat_bg[j][i] = val

        w = list(self._weights)
        ones = [1.0] * d
        floor = min(self.min_weight, 0.1 / float(d))

        for _ in range(self.max_newton_iter):
            _, grad, hess = self._objective_grad_hess(w)
            if max(grad) - min(grad) <= self.kkt_tol:
                break

            l_h = _cholesky_factor(hess)
            d_g = _cholesky_solve_with_factor(l_h, grad)
            d_1 = _cholesky_solve_with_factor(l_h, ones)
            lam = sum(d_g) / max(1e-15, sum(d_1))
            step = [-(dg - lam * d1) for dg, d1 in zip(d_g, d_1, strict=True)]
            dir_deriv = sum(map(mul, grad, step))
            if dir_deriv >= -1e-15:
                break

            alpha = 1.0
            accepted = False
            for _ in range(14):
                cand = [wi + alpha * si for wi, si in zip(w, step, strict=True)]
                if min(cand) > floor:
                    tot = sum(cand)
                    w = [c / tot for c in cand]
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

            # Self-concordant quadratic convergence certificate: when full step succeeds with
            # tiny Newton decrement lambda_N <= sqrt(kkt_tol), residual KKT error is <= lambda_N^2.
            if alpha == 1.0 and (-dir_deriv) <= self.kkt_tol:
                break

        self._weights = w


def _solve_tsallis_half_simplex(
    cum_losses: Sequence[float],
    eta: float,
) -> list[float]:
    """Solve ``sum_i (eta * (cum_losses[i] + lam))^{-2} = 1`` for ``lam > -min(cum_losses)``.

    Exact KKT solution for 1/2-Tsallis entropy FTRL
    ``argmin_{p in Delta_K} <L, p> - (2/eta) sum sqrt(p_i)`` via exact analytical
    brackets ``[sqrt(m_min)/eta, sqrt(K)/eta]`` and safeguarded Newton.
    """
    k = len(cum_losses)
    if k == 0:
        raise ValueError("cum_losses must be non-empty.")
    if not math.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"eta must be finite and > 0, got {eta!r}.")

    min_l = min(cum_losses)
    shifted = [loss - min_l for loss in cum_losses]
    m_min = max(1, sum(1 for s in shifted if s <= 1e-15))

    inv_eta = 1.0 / eta
    lo = math.sqrt(float(m_min)) * inv_eta * (1.0 - 1e-12)
    hi = math.sqrt(float(k)) * inv_eta * (1.0 + 1e-12)
    mu = 0.5 * (lo + hi)

    for _ in range(60):
        f_val = -1.0
        df_val = 0.0
        for s_i in shifted:
            z = eta * (s_i + mu)
            inv_z = 1.0 / max(1e-15, z)
            inv_z2 = inv_z * inv_z
            f_val += inv_z2
            df_val -= 2.0 * eta * inv_z2 * inv_z

        if abs(f_val) <= 1e-13:
            break
        if f_val > 0.0:
            lo = mu
        else:
            hi = mu
        if hi - lo <= 1e-14 * max(1.0, abs(mu)):
            mu = 0.5 * (lo + hi)
            break
        if df_val < 0.0:
            cand = mu - f_val / df_val
            mu = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            mu = 0.5 * (lo + hi)

    probs = [1.0 / (max(1e-15, eta * (s_i + mu)) ** 2) for s_i in shifted]
    total = sum(probs)
    return [p / total for p in probs]


def _maximal_coupling_sample(
    rng: random.Random,
    prev_arm: int | None,
    prev_probs: Sequence[float] | None,
    next_probs: Sequence[float],
) -> int:
    """Exact optimal-transport maximal coupling between consecutive arm distributions.

    Preserves the exact marginal distribution ``P(I_t = j) = next_probs[j]`` while
    minimizing the switching probability to the exact Total Variation distance
    ``Pr(I_t != I_{t-1}) = 0.5 * sum_j |next_probs[j] - prev_probs[j]|``.
    """

    def _draw_categorical(probs: Sequence[float]) -> int:
        u = rng.random()
        acc = 0.0
        for idx, p_i in enumerate(probs):
            acc += p_i
            if u < acc:
                return idx
        return len(probs) - 1

    if prev_arm is None or prev_probs is None:
        return _draw_categorical(next_probs)

    p_old = prev_probs[prev_arm]
    p_new = next_probs[prev_arm]
    keep_prob = 1.0 if p_old <= 0.0 else min(1.0, p_new / p_old)
    if rng.random() < keep_prob:
        return prev_arm

    excess = [max(0.0, pn - po) for pn, po in zip(next_probs, prev_probs, strict=True)]
    tot_excess = sum(excess)
    if tot_excess <= 1e-15:
        return prev_arm
    return _draw_categorical([e / tot_excess for e in excess])


class TsallisINFPortfolio:
    """Best-of-Both-Worlds 1/2-Tsallis-INF bandit portfolio (Zimmert & Seldin, JMLR 2021).

    True single-asset bandit-feedback strategy directly comparable to
    :class:`EpsilonGreedyPortfolio`:
      - Samples one arm ``I_t ~ p_t`` and invests 100% in asset ``I_t``.
      - Uses exact **Maximal Coupling** (``coupling="maximal"``, default; Dekel et al. 2014;
        Rouyer, Seldin & Cesa-Bianchi ICML 2021) so ``P(I_t = j) = p_{t,j}`` holds identically
        while reducing daily switching probability from ``1 - sum(p_i^2)`` down to the
        Total Variation distance ``0.5 * ||p_t - p_{t-1}||_1``.
      - Maps realized log-return strictly into bounded ``[0, 1]`` loss via
        ``ell = clip((return_clip - log(1 + r)) / (2 * return_clip), 0, 1)``.
      - Updates cumulative loss estimates via Zimmert & Seldin (2021) Section 4
        Reduced-Variance importance weighting ``(ell - b_i) * I[i == I_t] / p_i + b_i``
        with ``b_i = 0.5 * I[p_i >= eta_t]`` and solves 1/2-Tsallis FTRL in ``O(K)``.
    """

    def __init__(
        self,
        *,
        eta: float = 1.0,
        return_clip: float = 0.15,
        min_hold_days: int = 1,
        coupling: Literal["maximal", "independent"] = "maximal",
        seed: int | None = 42,
        name: str = "tsallis_inf_bandit",
    ) -> None:
        if not math.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"eta must be finite and > 0, got {eta!r}.")
        if not math.isfinite(return_clip) or return_clip <= 0.0:
            raise ValueError(f"return_clip must be finite and > 0, got {return_clip!r}.")
        if min_hold_days < 1:
            raise ValueError(f"min_hold_days must be >= 1, got {min_hold_days!r}.")
        if coupling not in {"maximal", "independent"}:
            raise ValueError(f"coupling must be 'maximal' or 'independent', got {coupling!r}.")

        self.eta: float = float(eta)
        self.return_clip: float = float(return_clip)
        self.min_hold_days: int = min_hold_days
        self.coupling: Literal["maximal", "independent"] = coupling
        self.seed: int | None = seed
        self._name = name

        self._rng: random.Random = random.Random(seed)
        self._n_assets: int = 0
        self._cum_losses: list[float] = []
        self._probs: list[float] = []
        self._prev_probs: list[float] | None = None
        self._step: int = 0
        self._active_arm: int | None = None
        self._last_chosen_arm: int | None = None
        self._hold_counter: int = 0
        self._block_loss_sum: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def arm_probabilities(self) -> list[float]:
        """Current 1/2-Tsallis-INF arm sampling probabilities ``p_t``."""
        return list(self._probs)

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._rng = random.Random(self.seed)
        self._n_assets = n_assets
        self._cum_losses = [0.0] * n_assets
        self._probs = [1.0 / float(n_assets)] * n_assets
        self._prev_probs = None
        self._step = 0
        self._active_arm = None
        self._last_chosen_arm = None
        self._hold_counter = 0
        self._block_loss_sum = 0.0

    def _sample_arm(self) -> int:
        if self.coupling == "maximal":
            return _maximal_coupling_sample(
                self._rng,
                self._last_chosen_arm,
                self._prev_probs,
                self._probs,
            )
        return _maximal_coupling_sample(self._rng, None, None, self._probs)

    def _bounded_loss(self, simple_return: float) -> float:
        log_ret = math.log(max(_MIN_PRICE_RELATIVE, 1.0 + simple_return))
        scaled = (self.return_clip - log_ret) / (2.0 * self.return_clip)
        return max(0.0, min(1.0, scaled))

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        if self._active_arm is None or self._hold_counter == 0:
            self._active_arm = self._sample_arm()
            self._last_chosen_arm = self._active_arm
        arm = self._active_arm
        return [1.0 if idx == arm else 0.0 for idx in range(self._n_assets)]

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        arm = self._active_arm if self._active_arm is not None else self._sample_arm()
        self._last_chosen_arm = arm

        # Bandit feedback: observe ONLY the chosen arm's return.
        self._block_loss_sum += self._bounded_loss(rets[arm])
        self._hold_counter += 1
        if self._hold_counter < self.min_hold_days:
            return

        avg_loss = self._block_loss_sum / float(self._hold_counter)
        self._block_loss_sum = 0.0
        self._hold_counter = 0
        self._active_arm = None

        self._step += 1
        eta_t = self.eta / math.sqrt(float(self._step))
        self._prev_probs = list(self._probs)

        # Zimmert & Seldin (2021) Section 4 Reduced-Variance IW estimator.
        for idx in range(self._n_assets):
            p_i = max(1e-12, self._probs[idx])
            shift = 0.5 if p_i >= eta_t else 0.0
            iw_loss = shift + ((avg_loss - shift) / p_i if idx == arm else 0.0)
            self._cum_losses[idx] += iw_loss

        self._probs = _solve_tsallis_half_simplex(self._cum_losses, eta_t)


class AdaHedgeMetaPortfolio:
    """Scale-free, parameter-free AdaHedge meta-allocator (de Rooij et al., JMLR 2014).

    Combines ``K >= 2`` child :class:`PortfolioStrategy` experts by dynamically adapting
    the Hedge learning rate ``eta_t = ln(K) / Delta_{t-1}`` using the cumulative mixability
    gap ``Delta_t = sum_{s=1}^t (h_s - m_s)``. Unlike ``AdaNormalHedge``, AdaHedge is
    strictly invariant to loss scale (never collapses to uniform ``1/K`` on small daily
    equity return spreads) and optionally scores each child expert by its estimated
    net-of-cost log-return via ``cost_bps_hint``.

    When ``share_alpha > 0`` (Fixed-Share Scale-Free AdaHedge; Herbster & Warmuth 1998),
    mixes posterior weights ``q_{t+1} = (1 - share_alpha) * post_t + (share_alpha / K)``
    each step so no expert's weight decays to zero, enabling rapid switching across regime
    shifts while preserving exact scale invariance.
    """

    def __init__(
        self,
        experts: Sequence[PortfolioStrategy],
        *,
        cost_bps_hint: float = 0.0,
        cash_daily_return: float = 0.0,
        share_alpha: float = 0.0,
        delta_decay: float = 1.0,
        name: str = "adahedge_meta",
    ) -> None:
        expert_tuple = tuple(experts)
        if len(expert_tuple) < 2:
            raise ValueError(
                f"AdaHedgeMetaPortfolio requires >= 2 experts, got {len(expert_tuple)}."
            )
        if not math.isfinite(cost_bps_hint) or cost_bps_hint < 0.0:
            raise ValueError(f"cost_bps_hint must be finite and >= 0, got {cost_bps_hint!r}.")
        if not math.isfinite(cash_daily_return):
            raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")
        if not math.isfinite(share_alpha) or not (0.0 <= share_alpha < 1.0):
            raise ValueError(f"share_alpha must be finite and in [0, 1), got {share_alpha!r}.")
        if not math.isfinite(delta_decay) or not (0.0 < delta_decay <= 1.0):
            raise ValueError(f"delta_decay must be finite and in (0, 1], got {delta_decay!r}.")

        self.experts: tuple[PortfolioStrategy, ...] = expert_tuple
        self.cost_bps_hint: float = float(cost_bps_hint)
        self.cash_daily_return: float = float(cash_daily_return)
        self._active_cash_daily_return: float = float(cash_daily_return)
        self.share_alpha: float = float(share_alpha)
        self.delta_decay: float = float(delta_decay)
        self._name = name

        self._n_assets: int = 0
        self._cum_losses: list[float] = []
        self._delta: float = 0.0
        self._expert_weights: list[float] = []
        self._last_child_allocs: list[list[float]] = []
        self._child_drifted: list[list[float] | None] = []
        self._child_drifted_cash: list[float] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def expert_weights(self) -> list[float]:
        """Current AdaHedge probability weights across child experts."""
        return list(self._expert_weights)

    def set_cash_daily_return(self, cash_daily_return: float) -> None:
        """Set the realized daily cash yield strictly after ``select_weights()``."""
        if not math.isfinite(cash_daily_return):
            raise ValueError(
                f"cash_daily_return must be finite, got {cash_daily_return!r}."
            )
        self._active_cash_daily_return = float(cash_daily_return)
        for expert in self.experts:
            child_hook = getattr(expert, "set_cash_daily_return", None)
            if callable(child_hook):
                child_hook(self._active_cash_daily_return)

    def _compute_expert_weights(self) -> tuple[list[float], float | None]:
        k = len(self.experts)
        if self.share_alpha > 0.0:
            eta_t = None if self._delta <= 1e-15 else math.log(float(k)) / self._delta
            return list(self._expert_weights), eta_t

        min_l = min(self._cum_losses)
        max_l = max(self._cum_losses)
        if self._delta <= 1e-15:
            # Exact eta = +inf limit (FTL over leaders), scale-invariant tie tolerance.
            tie_tol = 1e-12 * (max_l - min_l)
            leaders = [
                idx for idx, loss in enumerate(self._cum_losses) if loss - min_l <= tie_tol
            ]
            share = 1.0 / float(len(leaders))
            return [share if idx in leaders else 0.0 for idx in range(k)], None

        eta_t = math.log(float(k)) / self._delta
        unnorm = [
            math.exp(max(-700.0, -eta_t * (loss - min_l))) for loss in self._cum_losses
        ]
        total = sum(unnorm)
        weights = [u / total for u in unnorm] if total > 0.0 else [1.0 / float(k)] * k
        return weights, eta_t

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._active_cash_daily_return = self.cash_daily_return
        k = len(self.experts)
        for expert in self.experts:
            expert.reset(n_assets)
        self._cum_losses = [0.0] * k
        self._delta = 0.0
        self._expert_weights = [1.0 / float(k)] * k
        self._last_child_allocs = [[1.0 / float(n_assets)] * n_assets for _ in range(k)]
        self._child_drifted = [None for _ in range(k)]
        self._child_drifted_cash = [1.0] * k

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        q_weights, _ = self._compute_expert_weights()
        self._expert_weights = q_weights

        child_allocs: list[list[float]] = []
        blended = [0.0] * self._n_assets
        for q_k, expert in zip(q_weights, self.experts, strict=True):
            alloc = [max(0.0, float(w)) for w in expert.select_weights()]
            child_allocs.append(alloc)
            if q_k > 0.0:
                for idx, w_i in enumerate(alloc):
                    blended[idx] += q_k * w_i

        self._last_child_allocs = child_allocs
        total_w = sum(blended)
        if total_w > 1.0:
            blended = [w / total_w for w in blended]
        return blended

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        q_weights, eta_t = self._compute_expert_weights()
        cost_rate = self.cost_bps_hint / 10_000.0
        cash_ret = self._active_cash_daily_return
        losses: list[float] = []

        for k_idx, (expert, alloc) in enumerate(
            zip(self.experts, self._last_child_allocs, strict=True)
        ):
            cash_w = max(0.0, 1.0 - sum(alloc))
            gross_ret = (
                sum(map(operator.mul, alloc, rets)) + cash_w * cash_ret
            )

            prev_drift = self._child_drifted[k_idx]
            if prev_drift is None:
                turnover = 0.0
            else:
                asset_diff = sum(
                    abs(w - dw) for w, dw in zip(alloc, prev_drift, strict=True)
                )
                turnover = 0.5 * (asset_diff + abs(cash_w - self._child_drifted_cash[k_idx]))
            net_ret = (1.0 + gross_ret) * (1.0 - turnover * cost_rate) - 1.0
            losses.append(-math.log(max(_MIN_PRICE_RELATIVE, 1.0 + net_ret)))

            denom = 1.0 + gross_ret
            if denom > _MIN_PRICE_RELATIVE:
                self._child_drifted[k_idx] = [
                    w * (1.0 + r) / denom for w, r in zip(alloc, rets, strict=True)
                ]
                self._child_drifted_cash[k_idx] = (
                    cash_w * (1.0 + cash_ret) / denom
                )
            else:
                self._child_drifted[k_idx] = [0.0] * self._n_assets
                self._child_drifted_cash[k_idx] = 1.0

            expert.update(rets)

        # Exact AdaHedge mixability gap delta_t = h_t - m_t >= 0.
        k = len(self.experts)
        hedge_loss = sum(map(operator.mul, q_weights, losses))
        min_loss = min(losses)
        max_loss = max(losses)
        if eta_t is None:
            mix_loss = min_loss
            tie_tol = 1e-12 * (max_loss - min_loss)
            leaders = [idx for idx, l_k in enumerate(losses) if l_k - min_loss <= tie_tol]
            lead_share = 1.0 / float(len(leaders))
            posterior = [lead_share if idx in leaders else 0.0 for idx in range(k)]
        else:
            unnorm = [
                q_k * math.exp(max(-700.0, -eta_t * (l_k - min_loss)))
                for q_k, l_k in zip(q_weights, losses, strict=True)
            ]
            mix_sum = sum(unnorm)
            mix_loss = min_loss - math.log(max(1e-300, mix_sum)) / eta_t
            posterior = [u / mix_sum for u in unnorm] if mix_sum > 0.0 else [1.0 / float(k)] * k

        gap = max(0.0, hedge_loss - mix_loss)
        if self.delta_decay < 1.0:
            self._delta = self.delta_decay * self._delta + gap
        else:
            self._delta += gap
        for k_idx, l_k in enumerate(losses):
            self._cum_losses[k_idx] += l_k

        if self.share_alpha > 0.0:
            one_minus = 1.0 - self.share_alpha
            floor_share = self.share_alpha / float(k)
            self._expert_weights = [one_minus * p + floor_share for p in posterior]
        else:
            self._expert_weights, _ = self._compute_expert_weights()


class MultiScaleDiscountedLBFTRLPortfolio(AdaHedgeMetaPortfolio):
    """Multi-scale horizon-normalized discounted Composite-Cost LB-FTRL meta-allocator.

    Combines a bank of exponentially discounted :class:`CompositeCostLBFTRLPortfolio`
    experts spanning distinct calendar regime half-lives (default: 63d, 189d, 504d,
    and undiscounted ``None``). Supports two aggregation modes:

      - ``"bayes"`` (default): exact 1-exp-concave Fixed-Share Universal Portfolio
        (Bayesian wealth compounding ``p_{t,k} proportional to q_{t,k} * (1 + r_{t,k}^{net})``
        mixed with ``share_alpha / M``), achieving ``O(S log(MT))`` dynamic regret on
        1-exp-concave portfolio log-loss with near-zero meta-rebalancing whipsaw.
      - ``"adahedge"``: Fixed-Share Scale-Free :class:`AdaHedgeMetaPortfolio` with
        optional ``delta_decay`` mixability-gap tracking.
    """

    def __init__(
        self,
        *,
        half_lives: Sequence[float | None] = (63.0, 189.0, 504.0, None),
        eta: float = 1.5,
        cost_bps_hint: float = 10.0,
        ref_horizon: float = 252.0,
        share_alpha: float = 0.002,
        delta_decay: float = 0.995,
        aggregation: Literal["bayes", "adahedge"] = "bayes",
        optimism: Literal["multiplicative", "prev_grad", "none"] = "multiplicative",
        name: str = "dynamic_lb_ftrl",
    ) -> None:
        if aggregation not in {"bayes", "adahedge"}:
            raise ValueError(
                f"aggregation must be 'bayes' or 'adahedge', got {aggregation!r}."
            )
        hl_tuple = tuple(half_lives)
        if len(hl_tuple) < 2:
            raise ValueError(
                f"MultiScaleDiscountedLBFTRLPortfolio requires >= 2 half_lives, got {hl_tuple!r}."
            )
        experts: list[PortfolioStrategy] = []
        gammas: list[float] = []
        for hl in hl_tuple:
            if hl is None:
                gamma = 1.0
                label = "inf"
            else:
                hl_val = float(hl)
                if not math.isfinite(hl_val) or hl_val <= 0.0:
                    raise ValueError(f"half_lives entries must be None or > 0, got {hl!r}.")
                gamma = 0.5 ** (1.0 / hl_val)
                label = f"{hl_val:g}d"
            gammas.append(gamma)
            experts.append(
                CompositeCostLBFTRLPortfolio(
                    eta=eta,
                    cost_bps_hint=cost_bps_hint,
                    optimism=optimism,
                    discount_gamma=gamma,
                    ref_horizon=ref_horizon,
                    name=f"{name}_hl_{label}",
                )
            )
        self.half_lives: tuple[float | None, ...] = hl_tuple
        self.discount_gammas: tuple[float, ...] = tuple(gammas)
        self.aggregation: Literal["bayes", "adahedge"] = aggregation
        super().__init__(
            experts,
            cost_bps_hint=cost_bps_hint,
            share_alpha=share_alpha,
            delta_decay=delta_decay,
            name=name,
        )

    def _compute_expert_weights(self) -> tuple[list[float], float | None]:
        if self.aggregation == "bayes":
            return list(self._expert_weights), 1.0
        return super()._compute_expert_weights()

    def update(self, asset_returns: Sequence[float]) -> None:
        if self.aggregation == "adahedge":
            super().update(asset_returns)
            return

        rets = _validate_asset_returns(asset_returns, self._n_assets)
        q_weights = list(self._expert_weights)
        cost_rate = self.cost_bps_hint / 10_000.0
        cash_ret = self._active_cash_daily_return
        k = len(self.experts)
        unnorm_post: list[float] = []

        for k_idx, (expert, alloc) in enumerate(
            zip(self.experts, self._last_child_allocs, strict=True)
        ):
            cash_w = max(0.0, 1.0 - sum(alloc))
            gross_ret = (
                sum(map(operator.mul, alloc, rets)) + cash_w * cash_ret
            )
            prev_drift = self._child_drifted[k_idx]
            if prev_drift is None:
                turnover = 0.0
            else:
                asset_diff = sum(
                    abs(w - dw) for w, dw in zip(alloc, prev_drift, strict=True)
                )
                turnover = 0.5 * (asset_diff + abs(cash_w - self._child_drifted_cash[k_idx]))
            net_ret = (1.0 + gross_ret) * (1.0 - turnover * cost_rate) - 1.0
            wealth_rel = max(_MIN_PRICE_RELATIVE, 1.0 + net_ret)
            unnorm_post.append(q_weights[k_idx] * wealth_rel)
            self._cum_losses[k_idx] += -math.log(wealth_rel)

            denom = 1.0 + gross_ret
            if denom > _MIN_PRICE_RELATIVE:
                self._child_drifted[k_idx] = [
                    w * (1.0 + r) / denom for w, r in zip(alloc, rets, strict=True)
                ]
                self._child_drifted_cash[k_idx] = (
                    cash_w * (1.0 + cash_ret) / denom
                )
            else:
                self._child_drifted[k_idx] = [0.0] * self._n_assets
                self._child_drifted_cash[k_idx] = 1.0

            expert.update(rets)

        total_post = sum(unnorm_post)
        posterior = (
            [u / total_post for u in unnorm_post]
            if total_post > 0.0
            else [1.0 / float(k)] * k
        )
        one_minus = 1.0 - self.share_alpha
        floor_share = self.share_alpha / float(k)
        self._expert_weights = [one_minus * p + floor_share for p in posterior]
