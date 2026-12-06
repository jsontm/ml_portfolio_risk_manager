"""Strictly causal time-series signal portfolio strategies (pure Python stdlib).

Implements multi-horizon volatility-scaled Time-Series Momentum (TSMOM) following
Moskowitz, Ooi & Pedersen (2012), projected onto the unlevered long-only capped
simplex with an explicit cash/T-bill residual sleeve and zero external dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.model.portfolio_oco import _validate_asset_returns

_MIN_PRICE_RELATIVE = 1e-12


class OnlineTSMOMPortfolio:
    """Strictly causal multi-horizon volatility-scaled Time-Series Momentum strategy.

    At each weekly rebalance date ``t >= min_obs``:
      1. Accumulates causal excess log-returns
         ``e_{s,i} = ln((1 + r_{s,i}) / (1 + r_{f,s}))`` using realized returns and
         cash yields delivered strictly after ``select_weights()``.
      2. Uses **available-horizon warmup**: averages only over lookbacks ``h`` in
         ``horizons`` with ``t >= h`` so shorter datasets do not sit idle for 252 days.
      3. Computes composite multi-horizon volatility-scaled trend
         ``z_bar_{t,i} = mean_{h in H_t} (sum_{s=t-h}^{t-1} e_{s,i}) / (sigma_{t,i} * sqrt(h))``
         where ``sigma_{t,i}`` is strictly causal EWMA daily volatility floored at
         ``vol_floor``, mapped to continuous conviction
         ``s_{t,i} = max(0, tanh(signal_scale * z_bar_{t,i}))`` in ``[0, 1]``.
      4. Sizes each trending asset by Moskowitz-Ooi-Pedersen volatility scaling
         ``w_{t,i}^{raw} = s_{t,i} * (sigma_target_daily / sigma_{t,i}) / sqrt(d)``,
         capped per asset at ``max_weight`` and normalized only if ``sum(w) > 1.0``
         (zero leverage), leaving cash residual ``c_t = 1 - sum_i w_{t,i}`` in ``[0, 1]``.
      5. Applies smooth exponential target blending (``trade_smoothing``) on rebalance
         days and holds drifted weights on intermediate days so daily turnover stays
         controlled without end-of-month calendar timing luck.
    """

    def __init__(
        self,
        *,
        horizons: Sequence[int] = (21, 63, 126, 252),
        vol_half_life: float = 63.0,
        vol_floor: float = 1e-4,
        target_annual_vol: float = 0.12,
        signal_scale: float = 1.5,
        min_obs: int = 21,
        rebalance_every: int = 5,
        trade_smoothing: float = 0.25,
        max_weight: float = 0.35,
        trading_days: int = 252,
        name: str = "tsmom_vol_scaled",
    ) -> None:
        clean_horizons = tuple(sorted({int(h) for h in horizons}))
        if not clean_horizons or any(h < 2 for h in clean_horizons):
            raise ValueError(f"horizons must contain integers >= 2, got {horizons!r}.")
        if not math.isfinite(vol_half_life) or vol_half_life <= 0.0:
            raise ValueError(f"vol_half_life must be finite and > 0, got {vol_half_life!r}.")
        if not math.isfinite(vol_floor) or vol_floor <= 0.0:
            raise ValueError(f"vol_floor must be finite and > 0, got {vol_floor!r}.")
        if not math.isfinite(target_annual_vol) or target_annual_vol <= 0.0:
            raise ValueError(
                f"target_annual_vol must be finite and > 0, got {target_annual_vol!r}."
            )
        if not math.isfinite(signal_scale) or signal_scale <= 0.0:
            raise ValueError(f"signal_scale must be finite and > 0, got {signal_scale!r}.")
        if min_obs < 2:
            raise ValueError(f"min_obs must be >= 2, got {min_obs!r}.")
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}.")
        if not math.isfinite(trade_smoothing) or not (0.0 < trade_smoothing <= 1.0):
            raise ValueError(f"trade_smoothing must be in (0, 1], got {trade_smoothing!r}.")
        if not math.isfinite(max_weight) or not (0.0 < max_weight <= 1.0):
            raise ValueError(f"max_weight must be in (0, 1], got {max_weight!r}.")
        if trading_days < 1:
            raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

        self.horizons: tuple[int, ...] = clean_horizons
        self._sqrt_horizons: tuple[float, ...] = tuple(math.sqrt(float(h)) for h in clean_horizons)
        self.vol_half_life: float = float(vol_half_life)
        self._ewma_decay: float = 0.5 ** (1.0 / self.vol_half_life)
        self.vol_floor: float = float(vol_floor)
        self.target_annual_vol: float = float(target_annual_vol)
        self._target_daily_vol: float = self.target_annual_vol / math.sqrt(float(trading_days))
        self.signal_scale: float = float(signal_scale)
        self.min_obs: int = int(min_obs)
        self.rebalance_every: int = int(rebalance_every)
        self.trade_smoothing: float = float(trade_smoothing)
        self.max_weight: float = float(max_weight)
        self.trading_days: int = int(trading_days)
        self._name: str = name

        self._n_assets: int = 0
        self._step: int = 0
        self._last_cash_return: float = 0.0
        self._excess_log_rets: list[list[float]] = []
        self._ewma_var: list[float] = []
        self._weights: list[float] = []
        self._cash_weight: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    def set_cash_daily_return(self, rf_daily: float) -> None:
        """Record realized cash/T-bill daily return for the day being updated."""
        val = float(rf_daily)
        if not math.isfinite(val):
            raise ValueError(f"rf_daily must be finite, got {rf_daily!r}.")
        self._last_cash_return = val

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._last_cash_return = 0.0
        self._excess_log_rets = [[] for _ in range(n_assets)]
        self._ewma_var = [0.0] * n_assets
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._cash_weight = 0.0

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def _compute_target_weights(self) -> tuple[list[float], float]:
        active = [
            (h, sqrt_h)
            for h, sqrt_h in zip(self.horizons, self._sqrt_horizons, strict=True)
            if self._step >= h
        ]
        if not active:
            return [1.0 / float(self._n_assets)] * self._n_assets, 0.0

        inv_n_horizons = 1.0 / float(len(active))
        inv_sqrt_d = 1.0 / math.sqrt(float(self._n_assets))
        target_daily = self._target_daily_vol
        scale = self.signal_scale
        cap = self.max_weight

        weights: list[float] = []
        for i in range(self._n_assets):
            sig_i = max(self.vol_floor, math.sqrt(max(0.0, self._ewma_var[i])))
            hist_i = self._excess_log_rets[i]
            z_sum = 0.0
            for h, sqrt_h in active:
                z_sum += sum(hist_i[-h:]) / (sig_i * sqrt_h)
            z_bar = z_sum * inv_n_horizons
            conviction = math.tanh(scale * z_bar) if z_bar > 0.0 else 0.0
            raw_w = conviction * (target_daily / sig_i) * inv_sqrt_d
            weights.append(min(cap, max(0.0, raw_w)))

        total_w = sum(weights)
        if total_w > 1.0:
            weights = [w / total_w for w in weights]
            total_w = 1.0
        cash_w = max(0.0, 1.0 - total_w)
        return weights, cash_w

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        rf_t = self._last_cash_return
        one_plus_rf = max(_MIN_PRICE_RELATIVE, 1.0 + rf_t)
        log_rf = math.log(one_plus_rf)

        lam = self._ewma_decay
        one_minus_lam = 1.0 - lam
        is_first = self._step == 0

        for i, r_i in enumerate(rets):
            e_i = math.log(max(_MIN_PRICE_RELATIVE, 1.0 + r_i)) - log_rf
            self._excess_log_rets[i].append(e_i)
            sq = e_i * e_i
            if is_first:
                self._ewma_var[i] = sq
            else:
                self._ewma_var[i] = lam * self._ewma_var[i] + one_minus_lam * sq

        # Drift current weights through day t's realized asset and cash returns.
        gross = (
            sum(w * r for w, r in zip(self._weights, rets, strict=True))
            + self._cash_weight * rf_t
        )
        denom = 1.0 + gross
        if denom > _MIN_PRICE_RELATIVE:
            self._weights = [
                max(0.0, w * (1.0 + r) / denom)
                for w, r in zip(self._weights, rets, strict=True)
            ]
            self._cash_weight = max(0.0, min(1.0, self._cash_weight * one_plus_rf / denom))
        else:
            self._weights = [0.0] * self._n_assets
            self._cash_weight = 1.0

        self._step += 1

        if self._step < self.min_obs or self._step < self.horizons[0]:
            self._weights = [1.0 / float(self._n_assets)] * self._n_assets
            self._cash_weight = 0.0
            return

        if self._step == self.min_obs or (self._step - self.min_obs) % self.rebalance_every == 0:
            target_w, _ = self._compute_target_weights()
            alpha = self.trade_smoothing
            one_minus_alpha = 1.0 - alpha
            blended = [
                max(0.0, one_minus_alpha * w_old + alpha * w_tgt)
                for w_old, w_tgt in zip(self._weights, target_w, strict=True)
            ]
            total_w = sum(blended)
            if total_w > 1.0:
                blended = [w / total_w for w in blended]
                total_w = 1.0
            self._weights = blended
            self._cash_weight = max(0.0, 1.0 - total_w)
