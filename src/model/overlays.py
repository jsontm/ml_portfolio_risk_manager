"""Composable portfolio overlays for transaction-cost regularization and adaptive risk control.

All overlays implement the strictly causal :class:`PortfolioStrategy` protocol and wrap any
inner strategy without altering its internal state or leaking future returns.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    PortfolioStrategy,
    _validate_asset_returns,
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
