"""Composable portfolio overlays for transaction-cost regularization and adaptive risk control.

All overlays implement the strictly causal :class:`PortfolioStrategy` protocol and wrap any
inner strategy without altering its internal state or leaking future returns.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Literal

from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    PortfolioStrategy,
    _validate_asset_returns,
    project_capped_simplex,
)


def _soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def project_l1_euclidean_no_trade(
    target: Sequence[float],
    anchor: Sequence[float],
    penalty: float,
    total: float,
) -> list[float]:
    """Solve ``argmin_{w >= 0, sum(w) = total} 0.5*||w - target||_2^2 + penalty*||w - anchor||_1``.

    Exact piecewise-linear breakpoint sweep in ``O(d log d)`` with an ``O(d)`` zero-trade
    fast path when ``anchor`` already satisfies the KKT no-trade band:
        ``w_i(nu) = max(0, anchor_i + soft_threshold(target_i - nu - anchor_i, penalty))``.
    """
    n = len(target)
    if n == 0 or len(anchor) != n:
        raise ValueError("target and anchor must be non-empty and have identical length.")
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError(f"penalty must be finite and >= 0, got {penalty!r}.")
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"total must be finite and >= 0, got {total!r}.")
    if total == 0.0:
        return [0.0] * n

    u = [float(x) for x in target]
    d = [max(0.0, float(x)) for x in anchor]

    # O(d) zero-trade fast path: w = d is optimal iff there exists nu satisfying all KKT bounds.
    d_sum = sum(d)
    if abs(d_sum - total) <= 1e-14 * max(1.0, total):
        nu_min = max(ui - di - penalty for ui, di in zip(u, d, strict=True))
        pos_upper = [ui - di + penalty for ui, di in zip(u, d, strict=True) if di > 0.0]
        if pos_upper and nu_min <= min(pos_upper) + 1e-15:
            if d_sum > 0.0 and abs(d_sum - total) > 0.0:
                scale = total / d_sum
                return [di * scale for di in d]
            return d

    # Exact O(d log d) breakpoint sweep of S(nu) = sum_i w_i(nu) as nu decreases from +inf.
    # For d_i > 0 and penalty > 0:
    #   nu >= u_i + p:                    w_i = 0             (slope 0 w.r.t. -nu)
    #   u_i - d_i + p <= nu < u_i + p:    w_i = u_i + p - nu  (slope +1)
    #   u_i - d_i - p <= nu < u_i - d_i + p: w_i = d_i        (slope 0)
    #   nu < u_i - d_i - p:               w_i = u_i - p - nu  (slope +1)
    # For d_i == 0 (or penalty == 0): single slope +1 activation breakpoint.
    events: list[tuple[float, int]] = []
    if penalty == 0.0:
        for ui in u:
            events.append((ui, 1))
    else:
        for ui, di in zip(u, d, strict=True):
            if di > 0.0:
                events.append((ui + penalty, 1))
                events.append((ui - di + penalty, -1))
                events.append((ui - di - penalty, 1))
            else:
                events.append((ui - penalty, 1))

    events.sort(key=lambda item: item[0], reverse=True)
    slope = 0
    val = 0.0
    prev_nu = events[0][0]
    nu_star = prev_nu
    found = False
    tol = 1e-15 * max(1.0, total)
    for nu_ev, d_slope in events:
        if nu_ev < prev_nu:
            next_val = val + float(slope) * (prev_nu - nu_ev)
            if slope > 0 and next_val >= total - tol:
                nu_star = prev_nu - max(0.0, total - val) / float(slope)
                found = True
                break
            val = next_val
            prev_nu = nu_ev
        slope += d_slope

    if not found:
        nu_star = prev_nu - max(0.0, total - val) / float(max(1, slope))

    weights = [
        max(0.0, di + _soft_threshold(ui - nu_star - di, penalty))
        for ui, di in zip(u, d, strict=True)
    ]
    w_sum = sum(weights)
    if w_sum > 0.0 and abs(w_sum - total) > 1e-12 * max(1.0, total):
        scale = total / w_sum
        weights = [w * scale for w in weights]
    return weights


def project_l1_kl_no_trade(
    target: Sequence[float],
    anchor: Sequence[float],
    penalty: float,
    total: float,
) -> list[float]:
    """Solve ``argmin_{w >= 0, sum(w) = total} KL(w || target) + penalty*||w - anchor||_1``.

    Exact KKT solution via safeguarded Newton-bisection (~5-7 iterations) with ``O(d)``
    fast paths for zero penalty and interior no-trade holds:
        ``w_i(nu) = clip(anchor_i, target_i * exp(-penalty - nu), target_i * exp(penalty - nu))``
    for coordinates with ``target_i > 0`` (and ``0`` where ``target_i == 0``).
    """
    n = len(target)
    if n == 0 or len(anchor) != n:
        raise ValueError("target and anchor must be non-empty and have identical length.")
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError(f"penalty must be finite and >= 0, got {penalty!r}.")
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"total must be finite and >= 0, got {total!r}.")
    if total == 0.0:
        return [0.0] * n

    u = [max(0.0, float(x)) for x in target]
    d = [max(0.0, float(x)) for x in anchor]
    active = [(idx, ui, d[idx]) for idx, ui in enumerate(u) if ui > 1e-15]
    if not active:
        return [total / float(n)] * n

    u_sum = sum(ui for _, ui, _ in active)

    # O(d) exact closed form when penalty == 0.
    if penalty == 0.0:
        out = [0.0] * n
        scale = total / u_sum
        for idx, ui, _ in active:
            out[idx] = ui * scale
        return out

    # O(d) zero-trade fast path when anchor strictly satisfies the multiplicative no-trade band.
    d_active_sum = sum(di for _, _, di in active)
    if abs(d_active_sum - total) <= 1e-14 * max(1.0, total) and all(
        di > 0.0 for _, _, di in active
    ):
        log_ratios = [math.log(ui / di) for _, ui, di in active]
        if max(log_ratios) - penalty <= min(log_ratios) + penalty + 1e-15:
            out = [0.0] * n
            scale = total / d_active_sum if d_active_sum > 0.0 else 1.0
            for idx, _, di in active:
                out[idx] = di * scale
            return out

    def _eval_and_deriv(nu: float) -> tuple[float, float]:
        s = 0.0
        ds = 0.0
        e_lo = math.exp(max(-700.0, min(700.0, -penalty - nu)))
        e_hi = math.exp(max(-700.0, min(700.0, penalty - nu)))
        for _, ui, di in active:
            w_lo = ui * e_lo
            w_hi = ui * e_hi
            if di < w_lo:
                s += w_lo
                ds -= w_lo
            elif di > w_hi:
                s += w_hi
                ds -= w_hi
            else:
                s += di
        return s, ds

    ratio = math.log(max(1e-300, u_sum / total))
    nu_lo = max(-650.0, ratio - penalty - 2.0)
    nu_hi = min(650.0, ratio + penalty + 2.0)

    while _eval_and_deriv(nu_lo)[0] < total and nu_lo > -650.0:
        nu_lo = max(-650.0, nu_lo - 10.0)
    while _eval_and_deriv(nu_hi)[0] > total and nu_hi < 650.0:
        nu_hi = min(650.0, nu_hi + 10.0)

    tol = 1e-13 * max(1.0, total)
    nu = 0.5 * (nu_lo + nu_hi)
    for _ in range(60):
        s, ds = _eval_and_deriv(nu)
        err = s - total
        if abs(err) <= tol:
            break
        if err > 0.0:
            nu_lo = nu
        else:
            nu_hi = nu
        if nu_hi - nu_lo <= 1e-14 * max(1.0, abs(nu)):
            nu = 0.5 * (nu_lo + nu_hi)
            break
        if ds < -1e-15:
            cand = nu - err / ds
            nu = cand if nu_lo < cand < nu_hi else 0.5 * (nu_lo + nu_hi)
        else:
            nu = 0.5 * (nu_lo + nu_hi)

    e_lo = math.exp(max(-700.0, min(700.0, -penalty - nu)))
    e_hi = math.exp(max(-700.0, min(700.0, penalty - nu)))
    weights = [0.0] * n
    for idx, ui, di in active:
        w_lo = ui * e_lo
        w_hi = ui * e_hi
        weights[idx] = w_lo if di < w_lo else (w_hi if di > w_hi else di)
    w_sum = sum(weights)
    if w_sum > 0.0 and abs(w_sum - total) > 1e-12 * max(1.0, total):
        scale = total / w_sum
        weights = [w * scale for w in weights]
    return weights


class TurnoverRegularizedPortfolio:
    """Composable L1 proximal no-trade-band overlay around drifted portfolio weights.

    Wraps any :class:`PortfolioStrategy` and suppresses small, costly daily rebalances by
    solving an exact L1-regularized projection toward the inner strategy's target weights
    anchored at the true pre-rebalance drifted weights ``w_{t-1}^{drift}``.
    """

    def __init__(
        self,
        inner: PortfolioStrategy,
        *,
        turnover_penalty: float = 0.002,
        mode: Literal["l1_l2", "l1_kl"] = "l1_kl",
        cash_daily_return: float = 0.0,
        name: str | None = None,
    ) -> None:
        if not math.isfinite(turnover_penalty) or turnover_penalty < 0.0:
            raise ValueError(
                f"turnover_penalty must be finite and >= 0, got {turnover_penalty!r}."
            )
        if mode not in {"l1_l2", "l1_kl"}:
            raise ValueError(f"mode must be 'l1_l2' or 'l1_kl', got {mode!r}.")
        if not math.isfinite(cash_daily_return):
            raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")

        self.inner: PortfolioStrategy = inner
        self.turnover_penalty: float = float(turnover_penalty)
        self.mode: Literal["l1_l2", "l1_kl"] = mode
        self.cash_daily_return: float = float(cash_daily_return)
        self._active_cash_daily_return: float = float(cash_daily_return)
        self._name = name or f"turnover_reg_{inner.name}"

        self._n_assets: int = 0
        self._drifted_weights: list[float] | None = None
        self._last_weights: list[float] = []

    @property
    def name(self) -> str:
        return self._name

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
        self._drifted_weights = None
        self._last_weights = [0.0] * n_assets

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        target = [max(0.0, float(w)) for w in self.inner.select_weights()]
        total = sum(target)
        if total > 1.0:
            target = [w / total for w in target]
            total = 1.0

        if (
            self._drifted_weights is None
            or self.turnover_penalty <= 0.0
            or total <= 1e-15
        ):
            self._last_weights = list(target)
            return list(target)

        if self.mode == "l1_l2":
            weights = project_l1_euclidean_no_trade(
                target,
                self._drifted_weights,
                penalty=self.turnover_penalty,
                total=total,
            )
        else:
            weights = project_l1_kl_no_trade(
                target,
                self._drifted_weights,
                penalty=self.turnover_penalty,
                total=total,
            )

        self._last_weights = weights
        return list(weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        weights = self._last_weights
        cash_w = max(0.0, 1.0 - sum(weights))
        gross_ret = (
            sum(w * r for w, r in zip(weights, rets, strict=True))
            + cash_w * self._active_cash_daily_return
        )
        denom = 1.0 + gross_ret
        if denom > _MIN_PRICE_RELATIVE:
            self._drifted_weights = [
                w * (1.0 + r) / denom for w, r in zip(weights, rets, strict=True)
            ]
        else:
            self._drifted_weights = [0.0] * self._n_assets

        self.inner.update(rets)


class AdaptiveConformalRiskPortfolio:
    """Distribution-free adaptive tail-risk overlay via vol-normalized DtACI.

    Implements Dynamic Adaptive Conformal Inference (Gibbs & Candes, JMLR 2024) on
    **unscaled**, EWMA-volatility-normalized risky basket losses so exposure scaling
    never induces closed-loop volatility/coverage feedback:

      1. Cap the inner strategy weights (optional ``max_weight``) to define the unit-exposure
         risky basket ``w_risky``.
      2. Compute strictly causal EWMA volatility ``sigma_t`` of historical unscaled risky
         losses and maintain a rolling calibration window ``W`` of standardized nonconformity
         scores ``u_s = loss_s / sigma_s``.
      3. Track a pool of candidate ACI step sizes ``gammas`` aggregated via fixed-share
         exponential weights on pinball loss (DtACI) to adapt dynamically across regime shifts.
      4. Predict next-day unit-exposure tail VaR ``q_hat_t = sigma_t * Q_{1-alpha_t}(W)``
         (and when ``risk_measure="cvar"``, coherent Conformal Expected Shortfall
         ``sigma_t * mean{u in W : u >= Q_{1-alpha_t}(W)}``; enforcing
         ``alpha_t <= 1/(|W|+1) => min_exposure``) and scale exposure
         ``e_t = clip(var_budget / risk_hat_t, min_exposure, 1.0)`` with optional asymmetric
         ``reentry_smoothing`` (immediate deleveraging, smooth re-entry) and deadband.
    """

    def __init__(
        self,
        inner: PortfolioStrategy,
        *,
        target_alpha: float = 0.05,
        var_budget: float = 0.018,
        risk_measure: Literal["var", "cvar"] = "var",
        reentry_smoothing: float | None = None,
        max_weight: float | None = 0.35,
        ewma_decay: float = 0.94,
        cal_window: int = 120,
        min_cal_observations: int = 20,
        min_vol_observations: int = 5,
        gammas: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.10),
        eta_dtaci: float = 1.0,
        share_sigma: float = 0.02,
        min_exposure: float = 0.15,
        exposure_deadband: float = 0.05,
        cash_daily_return: float = 0.0,
        name: str | None = None,
    ) -> None:
        if not math.isfinite(target_alpha) or not (0.0 < target_alpha < 0.5):
            raise ValueError(f"target_alpha must be in (0, 0.5), got {target_alpha!r}.")
        if not math.isfinite(var_budget) or var_budget <= 0.0:
            raise ValueError(f"var_budget must be finite and > 0, got {var_budget!r}.")
        if risk_measure not in {"var", "cvar"}:
            raise ValueError(f"risk_measure must be 'var' or 'cvar', got {risk_measure!r}.")
        if reentry_smoothing is not None and (
            not math.isfinite(reentry_smoothing) or not (0.0 < reentry_smoothing <= 1.0)
        ):
            raise ValueError(
                f"reentry_smoothing must be None or in (0, 1], got {reentry_smoothing!r}."
            )
        if max_weight is not None and (
            not math.isfinite(max_weight) or not (0.0 < max_weight <= 1.0)
        ):
            raise ValueError(f"max_weight must be in (0, 1], got {max_weight!r}.")
        if not math.isfinite(ewma_decay) or not (0.0 < ewma_decay < 1.0):
            raise ValueError(f"ewma_decay must be in (0, 1), got {ewma_decay!r}.")
        min_feasible_window = math.ceil(1.0 / target_alpha)
        if cal_window < min_feasible_window:
            raise ValueError(
                f"cal_window ({cal_window}) must be >= ceil(1 / target_alpha) = "
                f"{min_feasible_window} to represent the nominal conformal quantile."
            )
        if min_cal_observations < 5 or min_cal_observations > cal_window:
            raise ValueError(
                f"min_cal_observations must be in [5, {cal_window}], got {min_cal_observations!r}."
            )
        if min_vol_observations < 2:
            raise ValueError(
                f"min_vol_observations must be >= 2, got {min_vol_observations!r}."
            )
        gamma_tuple = tuple(float(g) for g in gammas)
        if not gamma_tuple or any(not math.isfinite(g) or g <= 0.0 for g in gamma_tuple):
            raise ValueError(f"gammas must be non-empty positive finite floats, got {gammas!r}.")
        if not math.isfinite(eta_dtaci) or eta_dtaci <= 0.0:
            raise ValueError(f"eta_dtaci must be finite and > 0, got {eta_dtaci!r}.")
        if not math.isfinite(share_sigma) or not (0.0 <= share_sigma < 1.0):
            raise ValueError(f"share_sigma must be in [0, 1), got {share_sigma!r}.")
        if not math.isfinite(min_exposure) or not (0.0 <= min_exposure <= 1.0):
            raise ValueError(f"min_exposure must be in [0, 1], got {min_exposure!r}.")
        if not math.isfinite(exposure_deadband) or exposure_deadband < 0.0:
            raise ValueError(
                f"exposure_deadband must be finite and >= 0, got {exposure_deadband!r}."
            )
        if not math.isfinite(cash_daily_return):
            raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")

        self.inner: PortfolioStrategy = inner
        self.target_alpha: float = float(target_alpha)
        self.var_budget: float = float(var_budget)
        self.risk_measure: Literal["var", "cvar"] = risk_measure
        self.reentry_smoothing: float | None = (
            float(reentry_smoothing) if reentry_smoothing is not None else None
        )
        self.max_weight: float | None = max_weight
        self.ewma_decay: float = float(ewma_decay)
        self.cal_window: int = cal_window
        self.min_cal_observations: int = max(min_cal_observations, min_feasible_window)
        self.min_vol_observations: int = min_vol_observations
        self.gammas: tuple[float, ...] = gamma_tuple
        self.eta_dtaci: float = float(eta_dtaci)
        self.share_sigma: float = float(share_sigma)
        self.min_exposure: float = float(min_exposure)
        self.exposure_deadband: float = float(exposure_deadband)
        self.cash_daily_return: float = float(cash_daily_return)
        self._active_cash_daily_return: float = float(cash_daily_return)
        self._name = name or f"aci_risk_{inner.name}"

        self._n_assets: int = 0
        self._raw_losses: list[float] = []
        self._ewma_var: float | None = None
        self._scores: deque[float] = deque(maxlen=cal_window)
        self._expert_alphas: list[float] = []
        self._expert_weights: list[float] = []
        self._last_risky_weights: list[float] = []
        self._prev_exposure: float = 1.0
        self._last_exposure: float = 1.0
        self._last_predicted_var: float | None = None
        self._last_predicted_risk: float | None = None
        self._n_scored: int = 0
        self._n_exceedances: int = 0

    @property
    def name(self) -> str:
        return self._name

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

    @property
    def current_alpha(self) -> float:
        if not self._expert_alphas:
            return self.target_alpha
        return sum(
            w * a for w, a in zip(self._expert_weights, self._expert_alphas, strict=True)
        )

    @property
    def empirical_exceedance_rate(self) -> float | None:
        if self._n_scored == 0:
            return None
        return float(self._n_exceedances) / float(self._n_scored)

    @property
    def predicted_var(self) -> float | None:
        return self._last_predicted_var

    @property
    def predicted_risk(self) -> float | None:
        """Active risk estimate used for exposure sizing (VaR or Conformal CVaR)."""
        return self._last_predicted_risk

    @property
    def last_exposure(self) -> float:
        return self._last_exposure

    def _current_sigma(self) -> float | None:
        if self._ewma_var is None:
            return None
        return max(1e-4, math.sqrt(max(0.0, self._ewma_var)))

    def _predict_var_and_risk(self, alpha: float) -> tuple[float | None, float | None]:
        sigma = self._current_sigma()
        w_len = len(self._scores)
        if sigma is None or w_len < self.min_cal_observations:
            return None, None
        if alpha <= 1.0 / float(w_len + 1):
            return math.inf, math.inf
        if alpha >= 1.0:
            return 0.0, 0.0
        sorted_scores = sorted(self._scores)
        rank = math.ceil(float(w_len + 1) * (1.0 - alpha))
        idx = min(w_len - 1, max(0, rank - 1))
        pred_var = sigma * sorted_scores[idx]
        if self.risk_measure == "cvar":
            tail = sorted_scores[idx:]
            pred_risk = sigma * (sum(tail) / float(len(tail)))
        else:
            pred_risk = pred_var
        return pred_var, pred_risk

    @staticmethod
    def _pinball_loss(target_alpha: float, diff: float) -> float:
        if diff >= 0.0:
            return target_alpha * diff
        return (target_alpha - 1.0) * diff

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._active_cash_daily_return = self.cash_daily_return
        self.inner.reset(n_assets)
        self._raw_losses = []
        self._ewma_var = None
        self._scores = deque(maxlen=self.cal_window)
        m = len(self.gammas)
        self._expert_alphas = [self.target_alpha] * m
        self._expert_weights = [1.0 / float(m)] * m
        self._last_risky_weights = [0.0] * n_assets
        self._prev_exposure = 1.0
        self._last_exposure = 1.0
        self._last_predicted_var = None
        self._last_predicted_risk = None
        self._n_scored = 0
        self._n_exceedances = 0

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        raw = self.inner.select_weights()
        total_raw = sum(raw)
        if total_raw <= 0.0:
            self._last_risky_weights = [0.0] * self._n_assets
            self._last_predicted_var = None
            self._last_predicted_risk = None
            return [0.0] * self._n_assets

        risky_w = list(raw)
        if self.max_weight is not None:
            target_total = min(total_raw, self._n_assets * self.max_weight)
            risky_w = project_capped_simplex(risky_w, cap=self.max_weight, total=target_total)
        self._last_risky_weights = list(risky_w)

        pred_var, pred_risk = self._predict_var_and_risk(self.current_alpha)
        self._last_predicted_var = pred_var
        self._last_predicted_risk = pred_risk

        if pred_risk is None:
            raw_exposure = 1.0
        elif math.isinf(pred_risk):
            raw_exposure = self.min_exposure
        elif pred_risk <= 1e-12:
            raw_exposure = 1.0
        else:
            raw_exposure = max(self.min_exposure, min(1.0, self.var_budget / pred_risk))

        prev_exp = self._prev_exposure
        if (
            self.exposure_deadband > 0.0
            and self.min_exposure < raw_exposure < 1.0
            and abs(raw_exposure - prev_exp) < self.exposure_deadband
        ):
            exposure = prev_exp
        elif self.reentry_smoothing is not None and raw_exposure > prev_exp:
            # Asymmetric hysteresis: deleverage immediately, ramp back up smoothly.
            smoothed = prev_exp + self.reentry_smoothing * (raw_exposure - prev_exp)
            exposure = raw_exposure if abs(raw_exposure - smoothed) < 1e-4 else smoothed
        else:
            exposure = raw_exposure

        self._last_exposure = exposure
        return [w * exposure for w in risky_w]

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        self._prev_exposure = self._last_exposure
        risky_w = self._last_risky_weights
        risky_cash = max(0.0, 1.0 - sum(risky_w))
        unscaled_ret = (
            sum(w * r for w, r in zip(risky_w, rets, strict=True))
            + risky_cash * self._active_cash_daily_return
        )
        risky_loss = -unscaled_ret

        sigma = self._current_sigma()
        if sigma is not None:
            u_t = risky_loss / sigma
            w_len = len(self._scores)

            # Evaluate coverage & update DtACI expert pool strictly BEFORE appending u_t.
            if w_len >= self.min_cal_observations:
                pred_var = self._last_predicted_var
                if pred_var is not None:
                    self._n_scored += 1
                    if not math.isinf(pred_var) and risky_loss > pred_var:
                        self._n_exceedances += 1

                # Exact finite-sample conformal p-value beta_t in [1/(W+1), 1].
                n_ge = sum(1 for s in self._scores if s >= u_t)
                beta_t = float(1 + n_ge) / float(w_len + 1)

                # 1. Pinball losses & fixed-share exponential weights update.
                losses = [
                    self._pinball_loss(self.target_alpha, beta_t - a_m)
                    for a_m in self._expert_alphas
                ]
                min_loss = min(losses)
                unnorm = [
                    w_m * math.exp(-self.eta_dtaci * (loss_m - min_loss))
                    for w_m, loss_m in zip(self._expert_weights, losses, strict=True)
                ]
                w_sum = sum(unnorm)
                m = len(self.gammas)
                bar_w = [u / w_sum for u in unnorm] if w_sum > 0.0 else [1.0 / float(m)] * m
                self._expert_weights = [
                    (1.0 - self.share_sigma) * bw + self.share_sigma / float(m) for bw in bar_w
                ]

                # 2. Per-expert ACI level updates.
                boundary = 1.0 / float(w_len + 1)
                next_alphas: list[float] = []
                for a_m, gamma_m in zip(self._expert_alphas, self.gammas, strict=True):
                    err_m = 1.0 if (a_m > boundary and a_m >= beta_t) else 0.0
                    updated_a = a_m + gamma_m * (self.target_alpha - err_m)
                    next_alphas.append(max(-0.10, min(1.0, updated_a)))
                self._expert_alphas = next_alphas

            self._scores.append(u_t)

        # Update causal EWMA variance strictly after scoring day t (RiskMetrics E[loss^2]).
        self._raw_losses.append(risky_loss)
        if self._ewma_var is None:
            if len(self._raw_losses) >= self.min_vol_observations:
                mean_sq = sum(x * x for x in self._raw_losses) / float(len(self._raw_losses))
                self._ewma_var = max(1e-8, mean_sq)
        else:
            self._ewma_var = max(
                1e-8,
                self.ewma_decay * self._ewma_var + (1.0 - self.ewma_decay) * (risky_loss ** 2),
            )

        self.inner.update(rets)


class EDetectorRiskOverlay:
    """Ticker-agnostic opt-in risk overlay driven by nonparametric ``e-CUSUM`` tail breadth.

    Wraps any :class:`PortfolioStrategy` without requiring ticker identities or asset-class
    labels. After each day ``t >= min_vol_obs``, computes the strictly causal
    portfolio-weighted downside-tail breadth observable using prior EWMA asset volatility
    ``sigma_{t,i}`` estimated from days ``0..t-1``:
        ``X_t = (sum_i w_{t,i} * I{r_{t,i} < -tail_sigma * sigma_{t,i}}) / sum_i w_{t,i}``
    bounded in ``[0, 1]``, and advances a convex-mixture nonparametric ``e-CUSUM``
    e-detector (``C_{t,k} = max(C_{t-1,k}, 1) * Lambda_{t,k}``) against
    ``H_0: E[X_t | F_{t-1}] <= null_tail_breadth`` (default ``0.18`` for ``1-sigma``
    left-tail events). Using ``e-CUSUM`` preserves the exact Shin-Ramdas-Rinaldo
    finite-sample ARL guarantee ``E_P[N] >= threshold`` while keeping ``C_t <= 1`` during
    calm markets and firing cleanly during systemic cross-asset selloffs (2008, 2018,
    2020, 2022).

    Intended as an opt-in library/CLI ablation overlay (kept outside the ``K = 31``
    default benchmark suite).
    """

    def __init__(
        self,
        inner: PortfolioStrategy,
        *,
        null_tail_breadth: float = 0.18,
        tail_sigma: float = 1.0,
        vol_half_life: float = 63.0,
        vol_floor: float = 1e-4,
        min_vol_obs: int = 21,
        threshold: float = 50.0,
        warn_ratio: float = 0.40,
        full_risk_off_ratio: float = 4.0,
        min_exposure: float = 0.35,
        reentry_smoothing: float = 0.25,
        exposure_deadband: float = 0.05,
        ceiling_multiplier: float = 20.0,
        bet_fractions: Sequence[float] = (0.05, 0.15, 0.30, 0.50, 0.75),
        name: str | None = None,
    ) -> None:
        if not math.isfinite(null_tail_breadth) or not (0.0 < null_tail_breadth < 1.0):
            raise ValueError(
                f"null_tail_breadth must be finite and in (0, 1), got {null_tail_breadth!r}."
            )
        if not math.isfinite(tail_sigma) or tail_sigma < 0.0:
            raise ValueError(f"tail_sigma must be finite and >= 0, got {tail_sigma!r}.")
        if not math.isfinite(vol_half_life) or vol_half_life <= 0.0:
            raise ValueError(f"vol_half_life must be finite and > 0, got {vol_half_life!r}.")
        if not math.isfinite(vol_floor) or vol_floor <= 0.0:
            raise ValueError(f"vol_floor must be finite and > 0, got {vol_floor!r}.")
        if min_vol_obs < 1:
            raise ValueError(f"min_vol_obs must be >= 1, got {min_vol_obs!r}.")
        if not math.isfinite(threshold) or threshold <= 1.0:
            raise ValueError(f"threshold must be finite and > 1.0, got {threshold!r}.")
        if not math.isfinite(warn_ratio) or not (0.0 < warn_ratio < full_risk_off_ratio):
            raise ValueError(
                f"warn_ratio must be in (0, full_risk_off_ratio), got {warn_ratio!r} vs "
                f"{full_risk_off_ratio!r}."
            )
        if not math.isfinite(min_exposure) or not (0.0 <= min_exposure <= 1.0):
            raise ValueError(f"min_exposure must be finite and in [0, 1], got {min_exposure!r}.")
        if not math.isfinite(reentry_smoothing) or not (0.0 < reentry_smoothing <= 1.0):
            raise ValueError(
                f"reentry_smoothing must be finite and in (0, 1], got {reentry_smoothing!r}."
            )
        if not math.isfinite(exposure_deadband) or not (0.0 <= exposure_deadband < 1.0):
            raise ValueError(
                f"exposure_deadband must be finite and in [0, 1), got {exposure_deadband!r}."
            )
        if not math.isfinite(ceiling_multiplier) or ceiling_multiplier < full_risk_off_ratio:
            raise ValueError(
                "ceiling_multiplier must be finite and >= full_risk_off_ratio, "
                f"got {ceiling_multiplier!r}."
            )
        fracs = tuple(float(f) for f in bet_fractions)
        if not fracs or any(not math.isfinite(f) or not (0.0 < f < 1.0) for f in fracs):
            raise ValueError(
                f"bet_fractions must be non-empty finite values in (0, 1), got {bet_fractions!r}."
            )

        self.inner: PortfolioStrategy = inner
        self.null_tail_breadth: float = float(null_tail_breadth)
        self.tail_sigma: float = float(tail_sigma)
        self.vol_half_life: float = float(vol_half_life)
        self._ewma_decay: float = 0.5 ** (1.0 / self.vol_half_life)
        self.vol_floor: float = float(vol_floor)
        self.min_vol_obs: int = int(min_vol_obs)
        self.threshold: float = float(threshold)
        self.warn_ratio: float = float(warn_ratio)
        self.full_risk_off_ratio: float = float(full_risk_off_ratio)
        self.min_exposure: float = float(min_exposure)
        self.reentry_smoothing: float = float(reentry_smoothing)
        self.exposure_deadband: float = float(exposure_deadband)
        self.ceiling_multiplier: float = float(ceiling_multiplier)
        self._lambdas: tuple[float, ...] = tuple(f / self.null_tail_breadth for f in fracs)
        self._log_k: float = math.log(float(len(self._lambdas)))
        self._log_warn: float = math.log(max(1.0, self.threshold * self.warn_ratio))
        self._log_full: float = math.log(max(1.0 + 1e-9, self.threshold * self.full_risk_off_ratio))
        self._log_ceiling: float = math.log(
            max(1.0 + 1e-9, self.threshold * self.ceiling_multiplier)
        )
        self._name: str = name or f"edetector_{inner.name}"

        self._n_assets: int = 0
        self._step: int = 0
        self._ewma_var: list[float] = []
        self._log_ctrl_states: list[float] = []
        self._log_raw_states: list[float] = []
        self._last_ctrl_log_m: float = 0.0
        self._last_raw_log_m: float = 0.0
        self._last_risky_weights: list[float] = []
        self._prev_exposure: float = 1.0
        self._last_exposure: float = 1.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_cost_aware(self) -> bool:
        return bool(getattr(self.inner, "is_cost_aware", False))

    @property
    def current_exposure(self) -> float:
        return self._last_exposure

    @property
    def current_detector_value(self) -> float:
        """Uncapped convex-mixture ``e-CUSUM`` statistic accumulated through day ``t - 1``."""
        if math.isinf(self._last_raw_log_m) and self._last_raw_log_m < 0.0:
            return 0.0
        return math.exp(min(700.0, self._last_raw_log_m))

    def set_cash_daily_return(self, rf_daily: float) -> None:
        val = float(rf_daily)
        if not math.isfinite(val):
            raise ValueError(f"rf_daily must be finite, got {rf_daily!r}.")
        inner_setter = getattr(self.inner, "set_cash_daily_return", None)
        if callable(inner_setter):
            inner_setter(val)

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._ewma_var = [0.0] * n_assets
        k = len(self._lambdas)
        self._log_ctrl_states = [0.0] * k
        self._log_raw_states = [0.0] * k
        self._last_ctrl_log_m = 0.0
        self._last_raw_log_m = 0.0
        self._last_risky_weights = [1.0 / float(n_assets)] * n_assets
        self._prev_exposure = 1.0
        self._last_exposure = 1.0
        self.inner.reset(n_assets)

    @staticmethod
    def _logsumexp(values: Sequence[float]) -> float:
        max_v = max(values)
        if math.isinf(max_v):
            return max_v
        return max_v + math.log(sum(math.exp(v - max_v) for v in values))

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Overlay not initialized; call reset(n_assets) first.")
        raw_w = [max(0.0, float(w)) for w in self.inner.select_weights()]
        if len(raw_w) != self._n_assets:
            raise ValueError(
                f"Inner strategy {self.inner.name!r} returned {len(raw_w)} weights, "
                f"expected {self._n_assets}."
            )
        total_raw = sum(raw_w)
        if total_raw > 1.0:
            raw_w = [w / total_raw for w in raw_w]
        self._last_risky_weights = list(raw_w)

        log_m = self._last_ctrl_log_m
        if log_m <= self._log_warn:
            raw_exposure = 1.0
        elif log_m >= self._log_full:
            raw_exposure = self.min_exposure
        else:
            frac = (log_m - self._log_warn) / max(1e-12, self._log_full - self._log_warn)
            raw_exposure = 1.0 - frac * (1.0 - self.min_exposure)

        prev_exp = self._prev_exposure
        if (
            self.exposure_deadband > 0.0
            and self.min_exposure < raw_exposure < 1.0
            and abs(raw_exposure - prev_exp) < self.exposure_deadband
        ):
            exposure = prev_exp
        elif raw_exposure > prev_exp:
            smoothed = prev_exp + self.reentry_smoothing * (raw_exposure - prev_exp)
            exposure = raw_exposure if abs(raw_exposure - smoothed) < 1e-4 else smoothed
        else:
            exposure = raw_exposure

        self._last_exposure = exposure
        return [w * exposure for w in raw_w]

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        self._prev_exposure = self._last_exposure

        risky_w = self._last_risky_weights
        w_sum = sum(risky_w)
        if self._step >= self.min_vol_obs and w_sum > 1e-12:
            tail_w = 0.0
            for idx, (w_i, r_i) in enumerate(zip(risky_w, rets, strict=True)):
                sig_i = max(self.vol_floor, math.sqrt(max(0.0, self._ewma_var[idx])))
                if r_i < -self.tail_sigma * sig_i:
                    tail_w += w_i
            x_t = max(0.0, min(1.0, tail_w / w_sum))
        else:
            x_t = self.null_tail_breadth

        diff = x_t - self.null_tail_breadth
        for j, lam in enumerate(self._lambdas):
            factor = max(0.0, 1.0 + lam * diff)
            if factor <= 0.0:
                self._log_raw_states[j] = -math.inf
                self._log_ctrl_states[j] = -math.inf
            else:
                log_f = math.log(factor)
                raw_prev = self._log_raw_states[j]
                self._log_raw_states[j] = (raw_prev if raw_prev > 0.0 else 0.0) + log_f
                ctrl_prev = self._log_ctrl_states[j]
                ctrl_next = (ctrl_prev if ctrl_prev > 0.0 else 0.0) + log_f
                self._log_ctrl_states[j] = min(self._log_ceiling, ctrl_next)

        self._last_raw_log_m = self._logsumexp(self._log_raw_states) - self._log_k
        self._last_ctrl_log_m = self._logsumexp(self._log_ctrl_states) - self._log_k

        # Strictly causal EWMA asset variance update AFTER scoring day t.
        lam_v = self._ewma_decay
        one_minus_v = 1.0 - lam_v
        if self._step == 0:
            self._ewma_var = [r * r for r in rets]
        else:
            self._ewma_var = [
                lam_v * v + one_minus_v * (r * r)
                for v, r in zip(self._ewma_var, rets, strict=True)
            ]
        self._step += 1
        self.inner.update(rets)
