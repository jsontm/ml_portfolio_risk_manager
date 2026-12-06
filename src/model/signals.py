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


class LongShortTSMOMPortfolio:
    """Strictly causal asymmetric slow-short CTA (cash-collateralized, ``gross <= 1.0``).

    Extends :class:`OnlineTSMOMPortfolio` into bounded long-short cross-asset trend
    following while remaining 100% cash-collateralized (zero net margin debt):

      1. **Asymmetric horizon & dead-zone gating:** Long legs use multi-horizon causal
         excess log-return trends ``long_horizons`` (default ``(21, 63, 126, 252)``);
         short legs require slower sustained downtrend confirmation over
         ``short_horizons`` (default ``(63, 126, 252)``) exceeding ``-short_deadzone``
         so brief bull-market pullbacks do not whipsaw shorts.
      2. **Institutional short bounds:** Caps individual short legs at
         ``max_single_short`` (default ``0.20``), total short gross at ``max_short_gross``
         (default ``0.50``), and total gross exposure ``sum_i |w_i| <= max_gross_leverage``
         (default ``1.0``), with self-financing collateralized cash ``c_t = 1 - sum_i w_i``
         earning causal T-bill ``rf_t`` minus ``short_borrow_bps`` carry on shorts.
      3. **Weekly smoothed rebalancing** (``rebalance_every=5``, ``trade_smoothing=0.25``)
         with exact drifted holding on off-days and a strict gross-leverage drift cap.
    """

    def __init__(
        self,
        *,
        long_horizons: Sequence[int] = (21, 63, 126, 252),
        short_horizons: Sequence[int] = (63, 126, 252),
        vol_half_life: float = 63.0,
        vol_floor: float = 1e-4,
        target_annual_vol: float = 0.12,
        long_signal_scale: float = 1.5,
        short_signal_scale: float = 1.25,
        short_deadzone: float = 0.35,
        short_vol_fraction: float = 0.85,
        max_long_weight: float = 0.35,
        max_single_short: float = 0.20,
        max_short_gross: float = 0.50,
        max_gross_leverage: float = 1.0,
        short_borrow_bps: float = 50.0,
        min_obs: int = 21,
        rebalance_every: int = 5,
        trade_smoothing: float = 0.25,
        trading_days: int = 252,
        name: str = "ls_tsmom",
    ) -> None:
        clean_long = tuple(sorted({int(h) for h in long_horizons}))
        clean_short = tuple(sorted({int(h) for h in short_horizons}))
        if not clean_long or any(h < 2 for h in clean_long):
            raise ValueError(f"long_horizons must contain integers >= 2, got {long_horizons!r}.")
        if not clean_short or any(h < 2 for h in clean_short):
            raise ValueError(f"short_horizons must contain integers >= 2, got {short_horizons!r}.")
        if not math.isfinite(vol_half_life) or vol_half_life <= 0.0:
            raise ValueError(f"vol_half_life must be finite and > 0, got {vol_half_life!r}.")
        if not math.isfinite(vol_floor) or vol_floor <= 0.0:
            raise ValueError(f"vol_floor must be finite and > 0, got {vol_floor!r}.")
        if not math.isfinite(target_annual_vol) or target_annual_vol <= 0.0:
            raise ValueError(
                f"target_annual_vol must be finite and > 0, got {target_annual_vol!r}."
            )
        if not math.isfinite(long_signal_scale) or long_signal_scale <= 0.0:
            raise ValueError(
                f"long_signal_scale must be finite and > 0, got {long_signal_scale!r}."
            )
        if not math.isfinite(short_signal_scale) or short_signal_scale <= 0.0:
            raise ValueError(
                f"short_signal_scale must be finite and > 0, got {short_signal_scale!r}."
            )
        if not math.isfinite(short_deadzone) or short_deadzone < 0.0:
            raise ValueError(f"short_deadzone must be finite and >= 0, got {short_deadzone!r}.")
        if not math.isfinite(short_vol_fraction) or not (0.0 < short_vol_fraction <= 1.0):
            raise ValueError(
                f"short_vol_fraction must be in (0, 1], got {short_vol_fraction!r}."
            )
        if not math.isfinite(max_long_weight) or not (0.0 < max_long_weight <= 1.0):
            raise ValueError(f"max_long_weight must be in (0, 1], got {max_long_weight!r}.")
        if not math.isfinite(max_single_short) or not (0.0 <= max_single_short <= 1.0):
            raise ValueError(f"max_single_short must be in [0, 1], got {max_single_short!r}.")
        if not math.isfinite(max_short_gross) or not (0.0 <= max_short_gross <= max_gross_leverage):
            raise ValueError(
                f"max_short_gross must be in [0, max_gross_leverage], got {max_short_gross!r}."
            )
        if not math.isfinite(max_gross_leverage) or max_gross_leverage <= 0.0:
            raise ValueError(
                f"max_gross_leverage must be finite and > 0, got {max_gross_leverage!r}."
            )
        if not math.isfinite(short_borrow_bps) or short_borrow_bps < 0.0:
            raise ValueError(
                f"short_borrow_bps must be finite and >= 0, got {short_borrow_bps!r}."
            )
        if min_obs < 2:
            raise ValueError(f"min_obs must be >= 2, got {min_obs!r}.")
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}.")
        if not math.isfinite(trade_smoothing) or not (0.0 < trade_smoothing <= 1.0):
            raise ValueError(f"trade_smoothing must be in (0, 1], got {trade_smoothing!r}.")
        if trading_days < 1:
            raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

        self.long_horizons: tuple[int, ...] = clean_long
        self._sqrt_long: tuple[float, ...] = tuple(math.sqrt(float(h)) for h in clean_long)
        self.short_horizons: tuple[int, ...] = clean_short
        self._sqrt_short: tuple[float, ...] = tuple(math.sqrt(float(h)) for h in clean_short)
        self.vol_half_life: float = float(vol_half_life)
        self._ewma_decay: float = 0.5 ** (1.0 / self.vol_half_life)
        self.vol_floor: float = float(vol_floor)
        self.target_annual_vol: float = float(target_annual_vol)
        self._target_daily_vol: float = self.target_annual_vol / math.sqrt(float(trading_days))
        self.long_signal_scale: float = float(long_signal_scale)
        self.short_signal_scale: float = float(short_signal_scale)
        self.short_deadzone: float = float(short_deadzone)
        self.short_vol_fraction: float = float(short_vol_fraction)
        self.max_long_weight: float = float(max_long_weight)
        self.max_single_short: float = float(max_single_short)
        self.max_short_gross: float = float(max_short_gross)
        self._max_gross_leverage: float = float(max_gross_leverage)
        self.short_borrow_bps: float = float(short_borrow_bps)
        self._borrow_daily_rate: float = self.short_borrow_bps / (10_000.0 * float(trading_days))
        self.min_obs: int = int(min_obs)
        self.rebalance_every: int = int(rebalance_every)
        self.trade_smoothing: float = float(trade_smoothing)
        self.trading_days: int = int(trading_days)
        self._name: str = name

        self._n_assets: int = 0
        self._step: int = 0
        self._last_cash_return: float = 0.0
        self._excess_log_rets: list[list[float]] = []
        self._ewma_var: list[float] = []
        self._weights: list[float] = []
        self._cash_weight: float = 1.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def supports_short(self) -> bool:
        return True

    @property
    def max_gross_leverage(self) -> float:
        return self._max_gross_leverage

    @property
    def is_cost_aware(self) -> bool:
        return False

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
        self._weights = [0.0] * n_assets
        self._cash_weight = 1.0

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def _enforce_bounds(self, raw: Sequence[float]) -> list[float]:
        """Enforce single-name, short-gross, and total-gross caps deterministically."""
        weights = [
            max(-self.max_single_short, min(self.max_long_weight, float(w))) for w in raw
        ]
        short_gross = sum(-w for w in weights if w < 0.0)
        if short_gross > self.max_short_gross and short_gross > 0.0:
            s_scale = self.max_short_gross / short_gross
            weights = [w * s_scale if w < 0.0 else w for w in weights]

        total_gross = sum(abs(w) for w in weights)
        if total_gross > self._max_gross_leverage and total_gross > 0.0:
            g_scale = self._max_gross_leverage / total_gross
            weights = [w * g_scale for w in weights]
        return weights

    def _compute_target_weights(self) -> list[float]:
        active_long = [
            (h, sqrt_h)
            for h, sqrt_h in zip(self.long_horizons, self._sqrt_long, strict=True)
            if self._step >= h
        ]
        if not active_long:
            return [0.0] * self._n_assets

        active_short = [
            (h, sqrt_h)
            for h, sqrt_h in zip(self.short_horizons, self._sqrt_short, strict=True)
            if self._step >= h
        ]

        inv_n_long = 1.0 / float(len(active_long))
        inv_n_short = (1.0 / float(len(active_short))) if active_short else 0.0
        inv_sqrt_d = 1.0 / math.sqrt(float(self._n_assets))
        target_daily = self._target_daily_vol

        raw_weights: list[float] = []
        for i in range(self._n_assets):
            sig_i = max(self.vol_floor, math.sqrt(max(0.0, self._ewma_var[i])))
            hist_i = self._excess_log_rets[i]

            z_long = (
                sum(sum(hist_i[-h:]) / (sig_i * sqrt_h) for h, sqrt_h in active_long)
                * inv_n_long
            )
            if z_long > 0.0:
                conviction = math.tanh(self.long_signal_scale * z_long)
                w_i = conviction * (target_daily / sig_i) * inv_sqrt_d
            elif active_short and self.max_single_short > 0.0 and self.max_short_gross > 0.0:
                z_short = (
                    sum(sum(hist_i[-h:]) / (sig_i * sqrt_h) for h, sqrt_h in active_short)
                    * inv_n_short
                )
                if z_short < -self.short_deadzone:
                    excess_neg = -z_short - self.short_deadzone
                    conviction = -math.tanh(self.short_signal_scale * excess_neg)
                    w_i = (
                        conviction
                        * self.short_vol_fraction
                        * (target_daily / sig_i)
                        * inv_sqrt_d
                    )
                else:
                    w_i = 0.0
            else:
                w_i = 0.0
            raw_weights.append(w_i)

        return self._enforce_bounds(raw_weights)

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

        # Exact self-financing drift including short borrow carry.
        short_gross = sum(-w for w in self._weights if w < 0.0)
        borrow = short_gross * self._borrow_daily_rate
        gross = (
            sum(w * r for w, r in zip(self._weights, rets, strict=True))
            + self._cash_weight * rf_t
            - borrow
        )
        denom = 1.0 + gross
        if denom > _MIN_PRICE_RELATIVE:
            drifted = [w * (1.0 + r) / denom for w, r in zip(self._weights, rets, strict=True)]
            drifted_gross = sum(abs(w) for w in drifted)
            if drifted_gross > self._max_gross_leverage and drifted_gross > 0.0:
                scale = self._max_gross_leverage / drifted_gross
                drifted = [w * scale for w in drifted]
            self._weights = drifted
            self._cash_weight = 1.0 - sum(self._weights)
        else:
            self._weights = [0.0] * self._n_assets
            self._cash_weight = 1.0

        self._step += 1

        if self._step < self.min_obs or self._step < self.long_horizons[0]:
            self._weights = [0.0] * self._n_assets
            self._cash_weight = 1.0
            return

        if self._step == self.min_obs or (self._step - self.min_obs) % self.rebalance_every == 0:
            target_w = self._compute_target_weights()
            alpha = self.trade_smoothing
            one_minus_alpha = 1.0 - alpha
            blended = [
                one_minus_alpha * w_old + alpha * w_tgt
                for w_old, w_tgt in zip(self._weights, target_w, strict=True)
            ]
            self._weights = self._enforce_bounds(blended)
            self._cash_weight = 1.0 - sum(self._weights)
