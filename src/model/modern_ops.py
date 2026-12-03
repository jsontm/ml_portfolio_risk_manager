"""Post-2019 Online Portfolio Selection (OPS), bandit, and scale-free meta-allocator strategies.

All strategies implement the strictly causal :class:`PortfolioStrategy` protocol using
Python 3.10+ standard library only (zero external runtime dependencies).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    _validate_asset_returns,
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
