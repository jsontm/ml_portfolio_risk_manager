"""Online Risk Parity (Spinu 2013 ERC) and Inverse-Volatility portfolio strategies.

All routines use Python 3.10+ standard library only (zero external runtime dependencies)
and implement the strictly causal :class:`PortfolioStrategy` protocol.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

from src.model.modern_ops import _cholesky_factor, _cholesky_solve_with_factor, _matvec
from src.model.portfolio_oco import _MIN_PRICE_RELATIVE, _validate_asset_returns


def solve_spinu_erc(
    cov_matrix: Sequence[Sequence[float]],
    *,
    risk_budgets: Sequence[float] | None = None,
    warm_start: Sequence[float] | None = None,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> list[float]:
    """Solve the strictly convex risk-budgeting problem (Spinu 2013) on the simplex.

    Minimizes the self-concordant log-barrier objective:
        ``F(x) = 0.5 * x^T Sigma x - sum_i b_i * log(x_i)`` over ``x in R_{++}^d``
    using damped Newton steps solved via Cholesky factorization with Armijo positive-orthant
    backtracking, then normalizes ``w* = x* / sum(x*)`` so each asset's relative risk
    contribution ``w_i * (Sigma w)_i / (w^T Sigma w)`` equals ``b_i`` (``1/d`` for ERC).
    """
    d = len(cov_matrix)
    if d < 1:
        raise ValueError("cov_matrix must be non-empty.")
    if any(len(row) != d for row in cov_matrix):
        raise ValueError("cov_matrix must be square.")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")

    if d == 1:
        return [1.0]

    if risk_budgets is None:
        budgets = [1.0 / float(d)] * d
    else:
        if len(risk_budgets) != d:
            raise ValueError(
                f"risk_budgets length ({len(risk_budgets)}) must match dimension ({d})."
            )
        budgets = [float(b) for b in risk_budgets]
        if any(not math.isfinite(b) or b <= 0.0 for b in budgets):
            raise ValueError("All risk_budgets must be finite and strictly positive.")
        b_sum = sum(budgets)
        budgets = [b / b_sum for b in budgets]

    # Symmetrize input covariance matrix for numerical cleanliness.
    sigma = [
        [0.5 * (float(cov_matrix[i][j]) + float(cov_matrix[j][i])) for j in range(d)]
        for i in range(d)
    ]

    # Build positive initial iterate scaled onto the optimal variance manifold x^T Sigma x = 1.
    if warm_start is not None and len(warm_start) == d:
        w0 = [max(1e-8, float(w)) for w in warm_start]
    else:
        w0 = [
            budgets[i] / math.sqrt(max(1e-12, sigma[i][i]))
            for i in range(d)
        ]
    w0_sum = sum(w0)
    w0 = [wi / w0_sum for wi in w0]
    sigma_w0 = _matvec(sigma, w0)
    var0 = max(1e-15, sum(map(operator.mul, w0, sigma_w0)))
    scale0 = 1.0 / math.sqrt(var0)
    x = [wi * scale0 for wi in w0]

    def _objective(vec_x: Sequence[float], sigma_x: Sequence[float]) -> float:
        quad = 0.5 * float(sum(map(operator.mul, vec_x, sigma_x)))
        log_term = sum(
            b_i * math.log(max(1e-300, xi)) for b_i, xi in zip(budgets, vec_x, strict=True)
        )
        return float(quad - log_term)

    for _ in range(max_iter):
        sx = _matvec(sigma, x)
        port_var = sum(map(operator.mul, x, sx))
        if port_var > 1e-15:
            max_rc_err = max(
                abs((xi * sxi) / port_var - bi)
                for xi, sxi, bi in zip(x, sx, budgets, strict=True)
            )
            if max_rc_err <= tol:
                break

        grad = [sxi - bi / xi for sxi, bi, xi in zip(sx, budgets, x, strict=True)]
        if max(abs(gi) for gi in grad) <= tol:
            break

        # Hessian H(x) = Sigma + diag(b_i / x_i^2) is strictly SPD for all x > 0.
        hess = [list(row) for row in sigma]
        for i in range(d):
            hess[i][i] += budgets[i] / (x[i] * x[i])

        chol = _cholesky_factor(hess)
        neg_grad = [-gi for gi in grad]
        step_dir = _cholesky_solve_with_factor(chol, neg_grad)

        # Positive-orthant step cap guaranteeing x + alpha * step_dir > 0 strictly.
        max_neg_ratio = 0.0
        for xi, di in zip(x, step_dir, strict=True):
            if di < 0.0:
                ratio = -di / xi
                if ratio > max_neg_ratio:
                    max_neg_ratio = ratio
        alpha = min(1.0, 0.9 / max_neg_ratio) if max_neg_ratio > 0.0 else 1.0

        dir_deriv = sum(map(operator.mul, grad, step_dir))
        if dir_deriv >= 0.0:
            break

        f_curr = _objective(x, sx)
        accepted = False
        for _ in range(25):
            x_cand = [xi + alpha * di for xi, di in zip(x, step_dir, strict=True)]
            if all(xi > 1e-15 for xi in x_cand):
                sx_cand = _matvec(sigma, x_cand)
                f_cand = _objective(x_cand, sx_cand)
                if f_cand <= f_curr + 1e-4 * alpha * dir_deriv:
                    x = x_cand
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break

    x_sum = sum(x)
    if x_sum <= 0.0:
        return [1.0 / float(d)] * d
    return [xi / x_sum for xi in x]


class OnlineERCPortfolio:
    """Strictly causal Online Equal Risk Contribution (Risk Parity) via Spinu (2013) Newton.

    Maintains a causal zero-mean EWMA covariance matrix (default 63-day quarterly half-life,
    ``ewma_decay = 0.5 ** (1 / 63)``) annualized by ``trading_days`` to well-conditioned
    ``O(10^-2)`` scale, applies Ledoit-Wolf-style diagonal shrinkage
    ``(1 - shrinkage) * Sigma_a + shrinkage * diag(Sigma_a) + diag_floor * I``, and solves
    the exact convex risk-budgeting problem on a configurable rebalance cadence (default
    bi-weekly, ``rebalance_every=10``) with true drifted holding between rebalance dates so
    off-schedule days incur zero turnover.
    """

    def __init__(
        self,
        *,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 10,
        min_obs: int | None = None,
        min_vol_obs: int = 5,
        tol: float = 1e-10,
        max_iter: int = 50,
        name: str = "online_erc",
    ) -> None:
        if not math.isfinite(ewma_decay) or not (0.0 < ewma_decay < 1.0):
            raise ValueError(f"ewma_decay must be finite and in (0, 1), got {ewma_decay!r}.")
        if not math.isfinite(shrinkage) or not (0.0 <= shrinkage <= 1.0):
            raise ValueError(f"shrinkage must be finite and in [0, 1], got {shrinkage!r}.")
        if not math.isfinite(diag_floor) or diag_floor <= 0.0:
            raise ValueError(f"diag_floor must be finite and > 0, got {diag_floor!r}.")
        if trading_days < 1:
            raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}.")
        if min_obs is not None and min_obs < 2:
            raise ValueError(f"min_obs must be None or >= 2, got {min_obs!r}.")
        if min_vol_obs < 2:
            raise ValueError(f"min_vol_obs must be >= 2, got {min_vol_obs!r}.")
        if not math.isfinite(tol) or tol <= 0.0:
            raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")

        self.ewma_decay: float = float(ewma_decay)
        self.shrinkage: float = float(shrinkage)
        self.diag_floor: float = float(diag_floor)
        self.trading_days: int = trading_days
        self.rebalance_every: int = rebalance_every
        self.min_obs: int | None = min_obs
        self.min_vol_obs: int = min_vol_obs
        self.tol: float = float(tol)
        self.max_iter: int = max_iter
        self._name = name

        self._n_assets: int = 0
        self._step: int = 0
        self._eff_min_obs: int = 20
        self._ewma_cov: list[list[float]] = []
        self._weights: list[float] = []

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._eff_min_obs = (
            self.min_obs if self.min_obs is not None else max(20, n_assets)
        )
        self._ewma_cov = [[0.0] * n_assets for _ in range(n_assets)]
        self._weights = [1.0 / float(n_assets)] * n_assets

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def _shrunk_annualized_cov(self) -> list[list[float]]:
        d = self._n_assets
        td = float(self.trading_days)
        one_minus_s = 1.0 - self.shrinkage
        floor = self.diag_floor
        cov = [[0.0] * d for _ in range(d)]
        for i in range(d):
            row_in = self._ewma_cov[i]
            row_out = cov[i]
            row_out[i] = max(floor, row_in[i] * td + floor)
            for j in range(i + 1, d):
                val = one_minus_s * (row_in[j] * td)
                row_out[j] = val
                cov[j][i] = val
        return cov

    def _inverse_vol_weights(self) -> list[float]:
        td = float(self.trading_days)
        floor = self.diag_floor
        inv_vols = [
            1.0 / math.sqrt(max(floor, self._ewma_cov[i][i] * td + floor))
            for i in range(self._n_assets)
        ]
        total = sum(inv_vols)
        return [iv / total for iv in inv_vols]

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        d = self._n_assets

        # Drift current weights first so off-rebalance days incur zero turnover.
        x_t = [max(_MIN_PRICE_RELATIVE, 1.0 + r) for r in rets]
        port_rel = max(_MIN_PRICE_RELATIVE, sum(map(operator.mul, self._weights, x_t)))
        drifted = [w * rel / port_rel for w, rel in zip(self._weights, x_t, strict=True)]

        # Update causal zero-mean EWMA covariance strictly AFTER day t returns realize.
        if self._step == 0:
            for i in range(d):
                ri = rets[i]
                row_i = self._ewma_cov[i]
                for j in range(i, d):
                    val = ri * rets[j]
                    row_i[j] = val
                    self._ewma_cov[j][i] = val
        else:
            lam = self.ewma_decay
            one_minus = 1.0 - lam
            for i in range(d):
                ri = rets[i]
                row_i = self._ewma_cov[i]
                for j in range(i, d):
                    val = lam * row_i[j] + one_minus * (ri * rets[j])
                    row_i[j] = val
                    self._ewma_cov[j][i] = val

        self._step += 1

        if self._step < self.min_vol_obs:
            self._weights = drifted
            return

        if self._step < self._eff_min_obs:
            if (self._step - self.min_vol_obs) % self.rebalance_every == 0:
                self._weights = self._inverse_vol_weights()
            else:
                self._weights = drifted
            return

        if (self._step - self._eff_min_obs) % self.rebalance_every == 0:
            if self.shrinkage >= 1.0 - 1e-12:
                self._weights = self._inverse_vol_weights()
            else:
                shrunk_cov = self._shrunk_annualized_cov()
                self._weights = solve_spinu_erc(
                    shrunk_cov,
                    warm_start=drifted,
                    tol=self.tol,
                    max_iter=self.max_iter,
                )
        else:
            self._weights = drifted


class InverseVolatilityPortfolio(OnlineERCPortfolio):
    """Strictly causal Inverse-Volatility (diagonal risk parity) ablation baseline.

    Equivalent to :class:`OnlineERCPortfolio` with full diagonal shrinkage
    (``shrinkage=1.0``), allocating ``w_i proportional to 1 / sigma_{t,i}``.
    Provided as a library/ablation baseline (not registered in the 28-strategy default suite).
    """

    def __init__(
        self,
        *,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 10,
        min_vol_obs: int = 5,
        name: str = "inv_vol",
    ) -> None:
        super().__init__(
            ewma_decay=ewma_decay,
            shrinkage=1.0,
            diag_floor=diag_floor,
            trading_days=trading_days,
            rebalance_every=rebalance_every,
            min_obs=min_vol_obs,
            min_vol_obs=min_vol_obs,
            name=name,
        )
