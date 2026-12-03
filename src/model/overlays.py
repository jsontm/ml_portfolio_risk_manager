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

    Exact KKT solution via 1D bisection in ``O(d log(1/eps))``:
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

    def _eval(nu: float) -> list[float]:
        return [
            max(0.0, di + _soft_threshold(ui - nu - di, penalty))
            for ui, di in zip(u, d, strict=True)
        ]

    nu_lo = min(ui - di for ui, di in zip(u, d, strict=True)) - penalty - total - 1.0
    nu_hi = max(u) + penalty + 1.0

    # Expand brackets defensively if needed.
    while sum(_eval(nu_lo)) < total:
        nu_lo -= max(1.0, abs(nu_lo))
    while sum(_eval(nu_hi)) > total:
        nu_hi += max(1.0, abs(nu_hi))

    for _ in range(90):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        s_mid = sum(_eval(nu_mid))
        if abs(s_mid - total) <= 1e-14:
            nu_lo = nu_hi = nu_mid
            break
        if s_mid > total:
            nu_lo = nu_mid
        else:
            nu_hi = nu_mid

    weights = _eval(0.5 * (nu_lo + nu_hi))
    w_sum = sum(weights)
    if w_sum > 0.0 and abs(w_sum - total) > 1e-12:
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

    Exact KKT solution via 1D bisection in ``O(d log(1/eps))``:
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
    active = [idx for idx, ui in enumerate(u) if ui > 1e-15]
    if not active:
        return [total / float(n)] * n

    def _eval(nu: float) -> list[float]:
        out = [0.0] * n
        for idx in active:
            ui = u[idx]
            di = d[idx]
            lo_exp = max(-700.0, min(700.0, -penalty - nu))
            hi_exp = max(-700.0, min(700.0, penalty - nu))
            w_lo = ui * math.exp(lo_exp)
            w_hi = ui * math.exp(hi_exp)
            if di < w_lo:
                out[idx] = w_lo
            elif di > w_hi:
                out[idx] = w_hi
            else:
                out[idx] = di
        return out

    u_sum = sum(u[idx] for idx in active)
    ratio = math.log(max(1e-15, u_sum / total))
    nu_lo = ratio - penalty - 2.0
    nu_hi = ratio + penalty + 2.0

    while sum(_eval(nu_lo)) < total and nu_lo > -650.0:
        nu_lo -= 10.0
    while sum(_eval(nu_hi)) > total and nu_hi < 650.0:
        nu_hi += 10.0

    for _ in range(90):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        s_mid = sum(_eval(nu_mid))
        if abs(s_mid - total) <= 1e-14:
            nu_lo = nu_hi = nu_mid
            break
        if s_mid > total:
            nu_lo = nu_mid
        else:
            nu_hi = nu_mid

    weights = _eval(0.5 * (nu_lo + nu_hi))
    w_sum = sum(weights)
    if w_sum > 0.0 and abs(w_sum - total) > 1e-12:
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
        self._name = name or f"turnover_reg_{inner.name}"

        self._n_assets: int = 0
        self._drifted_weights: list[float] | None = None
        self._last_weights: list[float] = []

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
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
            + cash_w * self.cash_daily_return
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
      4. Predict next-day unit-exposure tail quantile ``q_hat_t = sigma_t * Q_{1-alpha_t}(W)``
         (enforcing ``alpha_t <= 1/(|W|+1) => min_exposure``) and smoothly scale exposure
         ``e_t = clip(var_budget / q_hat_t, min_exposure, 1.0)`` with an optional deadband.
    """

    def __init__(
        self,
        inner: PortfolioStrategy,
        *,
        target_alpha: float = 0.05,
        var_budget: float = 0.018,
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
        self._name = name or f"aci_risk_{inner.name}"

        self._n_assets: int = 0
        self._raw_losses: list[float] = []
        self._ewma_var: float | None = None
        self._scores: deque[float] = deque(maxlen=cal_window)
        self._expert_alphas: list[float] = []
        self._expert_weights: list[float] = []
        self._last_risky_weights: list[float] = []
        self._last_exposure: float = 1.0
        self._last_predicted_var: float | None = None
        self._n_scored: int = 0
        self._n_exceedances: int = 0

    @property
    def name(self) -> str:
        return self._name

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
    def last_exposure(self) -> float:
        return self._last_exposure

    def _current_sigma(self) -> float | None:
        if self._ewma_var is None:
            return None
        return max(1e-4, math.sqrt(max(0.0, self._ewma_var)))

    def _predict_var_quantile(self, alpha: float) -> float | None:
        sigma = self._current_sigma()
        w_len = len(self._scores)
        if sigma is None or w_len < self.min_cal_observations:
            return None
        if alpha <= 1.0 / float(w_len + 1):
            return math.inf
        if alpha >= 1.0:
            return 0.0
        sorted_scores = sorted(self._scores)
        rank = math.ceil(float(w_len + 1) * (1.0 - alpha))
        idx = min(w_len - 1, max(0, rank - 1))
        return sigma * sorted_scores[idx]

    @staticmethod
    def _pinball_loss(target_alpha: float, diff: float) -> float:
        if diff >= 0.0:
            return target_alpha * diff
        return (target_alpha - 1.0) * diff

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self.inner.reset(n_assets)
        self._raw_losses = []
        self._ewma_var = None
        self._scores = deque(maxlen=self.cal_window)
        m = len(self.gammas)
        self._expert_alphas = [self.target_alpha] * m
        self._expert_weights = [1.0 / float(m)] * m
        self._last_risky_weights = [0.0] * n_assets
        self._last_exposure = 1.0
        self._last_predicted_var = None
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
            return [0.0] * self._n_assets

        risky_w = list(raw)
        if self.max_weight is not None:
            target_total = min(total_raw, self._n_assets * self.max_weight)
            risky_w = project_capped_simplex(risky_w, cap=self.max_weight, total=target_total)
        self._last_risky_weights = list(risky_w)

        pred_var = self._predict_var_quantile(self.current_alpha)
        self._last_predicted_var = pred_var

        if pred_var is None:
            raw_exposure = 1.0
        elif math.isinf(pred_var):
            raw_exposure = self.min_exposure
        elif pred_var <= 1e-12:
            raw_exposure = 1.0
        else:
            raw_exposure = max(self.min_exposure, min(1.0, self.var_budget / pred_var))

        if (
            self.exposure_deadband > 0.0
            and self.min_exposure < raw_exposure < 1.0
            and abs(raw_exposure - self._last_exposure) < self.exposure_deadband
        ):
            exposure = self._last_exposure
        else:
            exposure = raw_exposure

        self._last_exposure = exposure
        return [w * exposure for w in risky_w]

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        risky_w = self._last_risky_weights
        risky_cash = max(0.0, 1.0 - sum(risky_w))
        unscaled_ret = (
            sum(w * r for w, r in zip(risky_w, rets, strict=True))
            + risky_cash * self.cash_daily_return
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
