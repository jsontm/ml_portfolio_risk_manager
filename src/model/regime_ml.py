"""Regime-aware online ML portfolio strategies (pure Python stdlib).

Implements:
  1. :class:`BOCPDDetector`: Adams & MacKay (2007) Student-t Normal-Inverse-Gamma
     Bayesian Online Changepoint Detector with precomputed log-gamma normalizers,
     absorbing tail mass at ``max_run_length`` (strict simplex sum 1.0), O(K) active
     hypothesis pruning, and directional upward-stress gating (never flagging downward
     volatility calming jumps as risk-off stress).
  2. :class:`BOCPDAdaptiveSchurPortfolio`: Drives adaptive EWMA covariance forgetting
     and bounded directional risk-off scaling on Ward Correlation-Space Schur
     allocation using strictly non-overlapping daily return observables.
  3. :class:`ContextualMetaPortfolio`: Full-information L2-penalized contextual
     softmax log-wealth meta-allocator combining orthogonal child experts via
     strictly causal EWMA z-scored market-state features and L1-KL meta smoothing.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.model.hierarchical import solve_schur_allocation
from src.model.overlays import project_l1_kl_no_trade
from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    PortfolioStrategy,
    _validate_asset_returns,
)

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class BOCPDState:
    """Diagnostic snapshot emitted by :class:`BOCPDDetector` after each observation."""

    step: int
    short_run_prob: float
    upward_stress_prob: float
    regime_mean: float
    baseline_mean: float
    map_run_length: int


class BOCPDDetector:
    """Adams & MacKay (2007) Student-t NIG Bayesian Online Changepoint Detector.

    Key engineering guarantees:
      - **Zero probability mass leak:** run lengths exceeding ``max_run_length`` are
        absorbed into the boundary bin ``r = max_run_length`` with capped effective
        sample size so ``sum(run_length_probs) == 1.0`` strictly on every step.
      - **Fast O(1) Student-t evaluation & O(K) pruning:** ``lgamma`` normalizers are
        precomputed once on initialization for ``r = 0 .. max_run_length``; optional
        ``max_active_bins`` retains ``r = 0``, absorbing ``r = max_run_length``, and the
        highest-posterior active run-length hypotheses with exact renormalization.
      - **Directional upward-stress gating:** compares the BOCPD Bayesian model-averaged
        current-regime mean against a slow causal structural baseline while explicitly
        suppressing fresh downward-calming changepoints so calm -> crisis triggers rapidly,
        multi-month crises stay protected, and crisis -> recovery returns immediately to
        ``upward_stress_prob == 0.0``.
    """

    def __init__(
        self,
        *,
        mu0: float = 0.0,
        kappa0: float = 0.5,
        alpha0: float = 2.0,
        beta0: float = 1.0,
        hazard_rate: float = 1.0 / 126.0,
        max_run_length: int = 250,
        short_run_window: int = 21,
        baseline_half_life: float = 252.0,
        upward_scale: float = 1.25,
        upward_margin: float = 0.40,
        max_active_bins: int | None = 24,
    ) -> None:
        if not math.isfinite(mu0):
            raise ValueError(f"mu0 must be finite, got {mu0!r}.")
        if not math.isfinite(kappa0) or kappa0 <= 0.0:
            raise ValueError(f"kappa0 must be finite and > 0, got {kappa0!r}.")
        if not math.isfinite(alpha0) or alpha0 <= 0.5:
            raise ValueError(f"alpha0 must be finite and > 0.5, got {alpha0!r}.")
        if not math.isfinite(beta0) or beta0 <= 0.0:
            raise ValueError(f"beta0 must be finite and > 0, got {beta0!r}.")
        if not math.isfinite(hazard_rate) or not (0.0 < hazard_rate < 1.0):
            raise ValueError(f"hazard_rate must be in (0, 1), got {hazard_rate!r}.")
        if max_run_length < 4:
            raise ValueError(f"max_run_length must be >= 4, got {max_run_length!r}.")
        if short_run_window < 1 or short_run_window >= max_run_length:
            raise ValueError(
                f"short_run_window must be in [1, max_run_length - 1], got {short_run_window!r}."
            )
        if not math.isfinite(baseline_half_life) or baseline_half_life <= 0.0:
            raise ValueError(
                f"baseline_half_life must be finite and > 0, got {baseline_half_life!r}."
            )
        if not math.isfinite(upward_scale) or upward_scale <= 0.0:
            raise ValueError(f"upward_scale must be finite and > 0, got {upward_scale!r}.")
        if not math.isfinite(upward_margin) or upward_margin < 0.0:
            raise ValueError(f"upward_margin must be finite and >= 0, got {upward_margin!r}.")
        if max_active_bins is not None and max_active_bins < 4:
            raise ValueError(
                f"max_active_bins must be None or >= 4, got {max_active_bins!r}."
            )

        self.mu0: float = float(mu0)
        self.kappa0: float = float(kappa0)
        self.alpha0: float = float(alpha0)
        self.beta0: float = float(beta0)
        self.hazard_rate: float = float(hazard_rate)
        self.max_run_length: int = int(max_run_length)
        self.short_run_window: int = int(short_run_window)
        self.baseline_decay: float = 0.5 ** (1.0 / float(baseline_half_life))
        self.upward_scale: float = float(upward_scale)
        self.upward_margin: float = float(upward_margin)
        self.max_active_bins: int | None = (
            None if max_active_bins is None else int(max_active_bins)
        )

        # Precompute static Student-t NIG tables once for r = 0 .. max_run_length.
        n_bins = self.max_run_length + 1
        self._const_r: list[float] = [
            math.lgamma(self.alpha0 + 0.5 * r + 0.5)
            - math.lgamma(self.alpha0 + 0.5 * r)
            - 0.5 * _LOG_2PI
            - 0.5 * math.log((self.kappa0 + float(r) + 1.0) / (self.kappa0 + float(r)))
            for r in range(n_bins)
        ]
        self._alpha_plus_half: list[float] = [
            self.alpha0 + 0.5 * r + 0.5 for r in range(n_bins)
        ]
        self._kappa_r: list[float] = [self.kappa0 + float(r) for r in range(n_bins)]
        self._inv_kp1: list[float] = [1.0 / (self.kappa0 + float(r) + 1.0) for r in range(n_bins)]
        self._half_k_over_kp1: list[float] = [
            0.5 * (self.kappa0 + float(r)) / (self.kappa0 + float(r) + 1.0)
            for r in range(n_bins)
        ]
        self._decay_cap: float = float(self.max_run_length) / float(self.max_run_length + 1)
        self._om_decay_cap: float = 1.0 - self._decay_cap
        self._half_decay_cap: float = 0.5 * self._decay_cap

        self._step: int = 0
        self._runs: list[int] = [0]
        self._probs: list[float] = [1.0]
        self._mu: list[float] = [self.mu0]
        self._beta: list[float] = [self.beta0]
        self._baseline_mean: float = self.mu0
        self._last_state: BOCPDState = BOCPDState(0, 0.0, 0.0, self.mu0, self.mu0, 0)

    def reset(self) -> None:
        self._step = 0
        self._runs = [0]
        self._probs = [1.0]
        self._mu = [self.mu0]
        self._beta = [self.beta0]
        self._baseline_mean = self.mu0
        self._last_state = BOCPDState(0, 0.0, 0.0, self.mu0, self.mu0, 0)

    @property
    def run_length_probs(self) -> tuple[float, ...]:
        """Dense normalized run-length posterior ``P(r_t = r)`` for ``r = 0 .. max_r``."""
        max_r = self._runs[-1] if self._runs else 0
        dense = [0.0] * (max_r + 1)
        for r, p in zip(self._runs, self._probs, strict=True):
            dense[r] = p
        return tuple(dense)

    @property
    def last_state(self) -> BOCPDState:
        return self._last_state

    def update(self, obs: float) -> BOCPDState:
        """Ingest one scalar non-overlapping observation and return updated regime diagnostics."""
        x = float(obs)
        if not math.isfinite(x):
            raise ValueError(f"BOCPD observation must be finite, got {obs!r}.")

        runs = self._runs
        probs = self._probs
        mus = self._mu
        betas = self._beta
        const_r = self._const_r
        aph = self._alpha_plus_half
        hk_kp1 = self._half_k_over_kp1
        kappa_r = self._kappa_r
        inv_kp1 = self._inv_kp1
        n_active = len(runs)
        log_fn = math.log
        exp_fn = math.exp

        # 1. Evaluate Student-t log predictive density over active run-length hypotheses.
        log_pred = [0.0] * n_active
        max_lp = -1e300
        for i in range(n_active):
            r = runs[i]
            diff = x - mus[i]
            b_r = betas[i]
            lp = (
                const_r[r]
                - 0.5 * log_fn(b_r)
                - aph[r] * log_fn(1.0 + hk_kp1[r] * (diff * diff) / b_r)
            )
            log_pred[i] = lp
            if lp > max_lp:
                max_lp = lp

        weighted = [0.0] * n_active
        evidence = 0.0
        for i in range(n_active):
            dl = log_pred[i] - max_lp
            w_i = probs[i] * exp_fn(dl) if dl > -700.0 else 0.0
            weighted[i] = w_i
            evidence += w_i
        if evidence <= 0.0 or not math.isfinite(evidence):
            weighted = probs[:]
            evidence = sum(weighted)

        # 2. Propagate changepoint bin r=0 and grown bins with absorbing boundary R_max.
        h_rate = self.hazard_rate
        one_minus_h = 1.0 - h_rate
        r_max = self.max_run_length
        next_runs = [0]
        next_probs = [h_rate * evidence]
        next_mus = [self.mu0]
        next_betas = [self.beta0]

        cap_w_prev = 0.0
        cap_mu_prev = self.mu0
        cap_b_prev = self.beta0
        cap_w_cur = 0.0
        cap_mu_cur = self.mu0
        cap_b_cur = self.beta0
        has_cap = False
        dc = self._decay_cap
        omdc = self._om_decay_cap
        hdc = self._half_decay_cap

        for i in range(n_active):
            r = runs[i]
            w_i = weighted[i]
            diff = x - mus[i]
            if r < r_max - 1:
                next_runs.append(r + 1)
                next_probs.append(one_minus_h * w_i)
                next_mus.append((kappa_r[r] * mus[i] + x) * inv_kp1[r])
                b_new = betas[i] + hk_kp1[r] * (diff * diff)
                next_betas.append(b_new if b_new > 1e-8 else 1e-8)
            elif r == r_max - 1:
                has_cap = True
                cap_w_prev = w_i
                cap_mu_prev = (kappa_r[r] * mus[i] + x) * inv_kp1[r]
                b_new = betas[i] + hk_kp1[r] * (diff * diff)
                cap_b_prev = b_new if b_new > 1e-8 else 1e-8
            else:
                has_cap = True
                cap_w_cur = w_i
                cap_mu_cur = dc * mus[i] + omdc * x
                b_new = dc * betas[i] + hdc * (diff * diff)
                cap_b_cur = b_new if b_new > 1e-8 else 1e-8

        if has_cap:
            w_sum = cap_w_prev + cap_w_cur
            next_runs.append(r_max)
            next_probs.append(one_minus_h * w_sum)
            if w_sum > 0.0:
                a_p = cap_w_prev / w_sum
                a_c = 1.0 - a_p
                next_mus.append(a_p * cap_mu_prev + a_c * cap_mu_cur)
                b_m = a_p * cap_b_prev + a_c * cap_b_cur
                next_betas.append(b_m if b_m > 1e-8 else 1e-8)
            else:
                next_mus.append(cap_mu_cur)
                next_betas.append(cap_b_cur)

        # 3. O(K) single-bin interior pruning when active count exceeds max_active_bins.
        max_act = self.max_active_bins
        if max_act is not None and len(next_probs) > max_act:
            hi = len(next_probs) - 1 if has_cap else len(next_probs)
            min_idx = 1
            min_val = next_probs[1]
            for idx in range(2, hi):
                if next_probs[idx] < min_val:
                    min_val = next_probs[idx]
                    min_idx = idx
            next_runs.pop(min_idx)
            next_probs.pop(min_idx)
            next_mus.pop(min_idx)
            next_betas.pop(min_idx)

        norm = sum(next_probs)
        inv_norm = 1.0 / norm if norm > 0.0 else 1.0
        norm_probs = [p * inv_norm for p in next_probs]

        self._runs = next_runs
        self._probs = norm_probs
        self._mu = next_mus
        self._beta = next_betas
        if self._step == 0:
            self._baseline_mean = x
        else:
            b_lam = self.baseline_decay
            self._baseline_mean = b_lam * self._baseline_mean + (1.0 - b_lam) * x
        self._step += 1

        # 4. Compute regime posterior mean, short-run mass, and directional upward stress.
        w_cut = self.short_run_window
        short_prob = 0.0
        short_num = 0.0
        long_prob = 0.0
        long_num = 0.0
        regime_mean = 0.0
        map_r = next_runs[0]
        map_p = -1.0
        for i in range(len(next_runs)):
            r_i = next_runs[i]
            p_i = norm_probs[i]
            m_i = next_mus[i]
            regime_mean += p_i * m_i
            if p_i > map_p:
                map_p = p_i
                map_r = r_i
            if r_i <= w_cut:
                short_prob += p_i
                short_num += p_i * m_i
            else:
                long_prob += p_i
                long_num += p_i * m_i

        if self._step <= w_cut:
            eff_short = 0.0
            upward_stress = 0.0
        else:
            eff_short = short_prob
            short_mean = short_num / short_prob if short_prob > 1e-12 else regime_mean
            long_mean = long_num / long_prob if long_prob > 1e-12 else self._baseline_mean
            # Explicit downward-calming gate: fresh recovery jump never triggers stress.
            if short_prob >= 0.5 and short_mean < long_mean - 0.1 * self.upward_margin:
                upward_stress = 0.0
            else:
                delta_up = regime_mean - self._baseline_mean - self.upward_margin
                if delta_up <= 0.0:
                    upward_stress = 0.0
                else:
                    upward_stress = min(1.0, math.tanh(delta_up / self.upward_scale))

        state = BOCPDState(
            step=self._step,
            short_run_prob=eff_short,
            upward_stress_prob=upward_stress,
            regime_mean=regime_mean,
            baseline_mean=self._baseline_mean,
            map_run_length=map_r,
        )
        self._last_state = state
        return state


class BOCPDAdaptiveSchurPortfolio:
    """Directional BOCPD-adaptive Ward Correlation-Space Schur allocation strategy.

    Combines Adams & MacKay Bayesian Online Changepoint Detection on non-overlapping
    daily cross-asset variance energy and co-movement with hierarchical Schur allocation:
      - Bidirectional changepoint posterior ``p_cp`` accelerates EWMA covariance
        forgetting (``slow_half_life`` -> ``fast_half_life``) during BOTH crisis onset
        and post-crisis normalization.
      - Strictly directional upward-stress score ``p_up`` smoothly scales risky
        exposure down toward ``min_exposure`` (parking residual capital in causal T-bills
        via :meth:`set_cash_daily_return`) ONLY during elevated stress regimes, snapping
        immediately back toward full exposure when crisis volatility subsides.
    """

    def __init__(
        self,
        *,
        gamma: float = 0.5,
        space: Literal["corr", "cov"] = "corr",
        slow_half_life: float = 63.0,
        fast_half_life: float = 15.0,
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 21,
        stress_cooldown: int = 5,
        min_exposure: float = 0.35,
        stress_ewma_alpha: float = 0.25,
        hazard_rate: float = 1.0 / 126.0,
        max_run_length: int = 250,
        short_run_window: int = 21,
        max_active_bins: int | None = 24,
        min_obs: int | None = None,
        name: str = "bocpd_schur",
    ) -> None:
        if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma!r}.")
        if space not in {"corr", "cov"}:
            raise ValueError(f"space must be 'corr' or 'cov', got {space!r}.")
        if not math.isfinite(slow_half_life) or slow_half_life <= 0.0:
            raise ValueError(f"slow_half_life must be > 0, got {slow_half_life!r}.")
        if not math.isfinite(fast_half_life) or not (0.0 < fast_half_life <= slow_half_life):
            raise ValueError(
                f"fast_half_life must be in (0, slow_half_life], got {fast_half_life!r}."
            )
        if not math.isfinite(shrinkage) or not (0.0 <= shrinkage <= 1.0):
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage!r}.")
        if not math.isfinite(min_exposure) or not (0.0 < min_exposure <= 1.0):
            raise ValueError(f"min_exposure must be in (0, 1], got {min_exposure!r}.")
        if not math.isfinite(stress_ewma_alpha) or not (0.0 < stress_ewma_alpha <= 1.0):
            raise ValueError(f"stress_ewma_alpha must be in (0, 1], got {stress_ewma_alpha!r}.")
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}.")
        if stress_cooldown < 1:
            raise ValueError(f"stress_cooldown must be >= 1, got {stress_cooldown!r}.")

        self.gamma: float = float(gamma)
        self.space: Literal["corr", "cov"] = space
        self.slow_decay: float = 0.5 ** (1.0 / float(slow_half_life))
        self.fast_decay: float = 0.5 ** (1.0 / float(fast_half_life))
        self.shrinkage: float = float(shrinkage)
        self.diag_floor: float = float(diag_floor)
        self.trading_days: int = int(trading_days)
        self.rebalance_every: int = int(rebalance_every)
        self.stress_cooldown: int = int(stress_cooldown)
        self.min_exposure: float = float(min_exposure)
        self.stress_ewma_alpha: float = float(stress_ewma_alpha)
        self.min_obs: int | None = min_obs
        self._name: str = name

        self._vol_detector = BOCPDDetector(
            mu0=-9.5,
            kappa0=0.5,
            alpha0=2.0,
            beta0=2.0,
            hazard_rate=hazard_rate,
            max_run_length=max_run_length,
            short_run_window=short_run_window,
            baseline_half_life=252.0,
            upward_scale=1.25,
            upward_margin=0.40,
            max_active_bins=max_active_bins,
        )
        self._corr_detector = BOCPDDetector(
            mu0=0.30,
            kappa0=0.5,
            alpha0=2.0,
            beta0=0.15,
            hazard_rate=hazard_rate,
            max_run_length=max_run_length,
            short_run_window=short_run_window,
            baseline_half_life=252.0,
            upward_scale=0.20,
            upward_margin=0.06,
            max_active_bins=max_active_bins,
        )

        self._n_assets: int = 0
        self._step: int = 0
        self._eff_min_obs: int = 20
        self._last_cash_return: float = 0.0
        self._ewma_cov: list[list[float]] = []
        self._weights: list[float] = []
        self._cash_weight: float = 0.0
        self._smoothed_stress: float = 0.0
        self._last_rebal_step: int = 0
        self._last_rebal_stress: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def last_vol_state(self) -> BOCPDState:
        return self._vol_detector.last_state

    @property
    def last_corr_state(self) -> BOCPDState:
        return self._corr_detector.last_state

    def set_cash_daily_return(self, rf_daily: float) -> None:
        val = float(rf_daily)
        if not math.isfinite(val):
            raise ValueError(f"rf_daily must be finite, got {rf_daily!r}.")
        self._last_cash_return = val

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._eff_min_obs = self.min_obs if self.min_obs is not None else max(20, n_assets)
        self._last_cash_return = 0.0
        self._ewma_cov = [[0.0] * n_assets for _ in range(n_assets)]
        self._weights = [1.0 / float(n_assets)] * n_assets
        self._cash_weight = 0.0
        self._smoothed_stress = 0.0
        self._last_rebal_step = 0
        self._last_rebal_stress = 0.0
        self._vol_detector.reset()
        self._corr_detector.reset()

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

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        d = self._n_assets
        rf_t = self._last_cash_return
        one_plus_rf = max(_MIN_PRICE_RELATIVE, 1.0 + rf_t)

        # 1. Drift current risky + cash weights through day t's realized returns.
        gross = sum(map(operator.mul, self._weights, rets)) + self._cash_weight * rf_t
        denom = 1.0 + gross
        if denom > _MIN_PRICE_RELATIVE:
            self._weights = [
                max(0.0, w * (1.0 + r) / denom)
                for w, r in zip(self._weights, rets, strict=True)
            ]
            self._cash_weight = max(0.0, min(1.0, self._cash_weight * one_plus_rf / denom))
        else:
            self._weights = [0.0] * d
            self._cash_weight = 1.0

        # 2. Strictly non-overlapping daily observables for BOCPD.
        mean_sq = sum(r * r for r in rets) / float(d)
        mean_r = sum(rets) / float(d)
        y_vol = math.log(mean_sq + 1e-6)
        y_corr = (mean_r * mean_r) / (mean_sq + 1e-8)

        vol_state = self._vol_detector.update(y_vol)
        corr_state = self._corr_detector.update(y_corr)

        # Bidirectional changepoint probability accelerates covariance forgetting both ways.
        cp_prob = min(1.0, max(vol_state.short_run_prob, 0.5 * corr_state.short_run_prob))
        # Directional upward-stress score drives bounded defensive risk scaling ONLY on stress.
        up_stress = min(
            1.0,
            0.75 * vol_state.upward_stress_prob + 0.25 * corr_state.upward_stress_prob,
        )
        alpha_s = self.stress_ewma_alpha
        self._smoothed_stress = (1.0 - alpha_s) * self._smoothed_stress + alpha_s * up_stress

        # 3. Update upper-triangle causal EWMA covariance with adaptive BOCPD forgetting rate.
        ewma_cov = self._ewma_cov
        if self._step == 0:
            for i in range(d):
                ri = rets[i]
                row_i = ewma_cov[i]
                for j in range(i, d):
                    row_i[j] = ri * rets[j]
        else:
            lam = self.slow_decay - (self.slow_decay - self.fast_decay) * cp_prob
            one_minus = 1.0 - lam
            for i in range(d):
                om_ri = one_minus * rets[i]
                row_i = ewma_cov[i]
                for j in range(i, d):
                    row_i[j] = lam * row_i[j] + om_ri * rets[j]

        self._step += 1
        if self._step < self._eff_min_obs:
            return

        # 4. Rebalance on cadence OR on a material stress regime jump/recovery after cooldown.
        since_rebal = self._step - self._last_rebal_step
        stress_shift = abs(self._smoothed_stress - self._last_rebal_stress)
        scheduled = (
            self._step == self._eff_min_obs
            or (self._step - self._eff_min_obs) % self.rebalance_every == 0
        )
        stress_triggered = since_rebal >= self.stress_cooldown and stress_shift >= 0.12

        if scheduled or stress_triggered:
            shrunk_cov = self._shrunk_annualized_cov()
            base_w = solve_schur_allocation(
                shrunk_cov,
                gamma=self.gamma,
                space=self.space,
            )
            exposure = 1.0 - (1.0 - self.min_exposure) * self._smoothed_stress
            exposure = min(1.0, max(self.min_exposure, exposure))
            self._weights = [exposure * w for w in base_w]
            self._cash_weight = max(0.0, 1.0 - sum(self._weights))
            self._last_rebal_step = self._step
            self._last_rebal_stress = self._smoothed_stress


class ContextualMetaPortfolio:
    """Full-information penalized contextual softmax log-wealth meta-allocator.

    Combines ``K`` orthogonal child experts using strictly causal 5D market-state
    context ``x_t = [1.0, vol_ratio_z, mean_corr_z, trend_breadth_z, mkt_dd_z]``
    where all non-bias features are causal EWMA z-scores clipped to ``[-3, 3]``.

    Parameterizes ``q_t = softmax(Theta @ x_t)`` (``Theta`` zero-initialized -> uniform
    ``1/K``), observes every expert's realized net-of-cost return ``r_{t,k}^{net}``
    (including causal T-bill yield ``rf_t``), and minimizes L2-regularized log-wealth
    loss via scale-invariant self-normalized per-coordinate FTRL-Proximal/AdaGrad:
        ``grad_{k,j} = (q_k - p_k) * x_{t,j}``, ``p_k = q_k R_{t,k} / sum_m q_m R_{t,m}``,
        ``Theta_{k,j} = clip((-z_{k,j} / (sqrt(G_{k,j}) + beta)) / (l2 * [j>0] + 1/lr), -4, 4)``,
    with weekly + L1-KL meta-weight smoothing to prevent meta-churn.
    """

    CONTEXT_DIM: int = 5

    def __init__(
        self,
        experts: Sequence[PortfolioStrategy],
        *,
        cost_bps_hint: float = 10.0,
        learning_rate: float = 0.30,
        adagrad_beta: float = 0.05,
        l2_reg: float = 2.5,
        context_z_half_life: float = 126.0,
        min_context_obs: int = 21,
        rebalance_every: int = 5,
        meta_l1_penalty: float = 0.06,
        min_expert_weight: float = 0.05,
        cash_daily_return: float = 0.0,
        name: str = "contextual_meta",
    ) -> None:
        expert_tuple = tuple(experts)
        if len(expert_tuple) < 2:
            raise ValueError(
                f"ContextualMetaPortfolio requires >= 2 child experts, got {len(expert_tuple)}."
            )
        if not math.isfinite(cost_bps_hint) or cost_bps_hint < 0.0:
            raise ValueError(f"cost_bps_hint must be finite and >= 0, got {cost_bps_hint!r}.")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate!r}.")
        if not math.isfinite(adagrad_beta) or adagrad_beta <= 0.0:
            raise ValueError(f"adagrad_beta must be > 0, got {adagrad_beta!r}.")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError(f"l2_reg must be >= 0, got {l2_reg!r}.")
        if not math.isfinite(context_z_half_life) or context_z_half_life <= 0.0:
            raise ValueError(f"context_z_half_life must be > 0, got {context_z_half_life!r}.")
        if min_context_obs < 2:
            raise ValueError(f"min_context_obs must be >= 2, got {min_context_obs!r}.")
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}.")
        if not math.isfinite(meta_l1_penalty) or meta_l1_penalty < 0.0:
            raise ValueError(f"meta_l1_penalty must be >= 0, got {meta_l1_penalty!r}.")
        max_floor = 1.0 / float(len(expert_tuple))
        if not math.isfinite(min_expert_weight) or not (0.0 <= min_expert_weight <= max_floor):
            raise ValueError(
                f"min_expert_weight must be in [0, 1/K={max_floor:.3f}], got {min_expert_weight!r}."
            )

        self.experts: tuple[PortfolioStrategy, ...] = expert_tuple
        self.cost_bps_hint: float = float(cost_bps_hint)
        self.learning_rate: float = float(learning_rate)
        self.adagrad_beta: float = float(adagrad_beta)
        self.l2_reg: float = float(l2_reg)
        self.min_context_obs: int = int(min_context_obs)
        self.rebalance_every: int = int(rebalance_every)
        self.meta_l1_penalty: float = float(meta_l1_penalty)
        self.min_expert_weight: float = float(min_expert_weight)
        self.cash_daily_return: float = float(cash_daily_return)
        self._name: str = name

        self._z_decay: float = 0.5 ** (1.0 / float(context_z_half_life))
        self._short_vol_decay: float = 0.5 ** (1.0 / 21.0)
        self._long_vol_decay: float = 0.5 ** (1.0 / 126.0)
        self._corr_decay: float = 0.5 ** (1.0 / 21.0)
        self._trend_decay: float = 0.5 ** (1.0 / 63.0)

        self._n_assets: int = 0
        self._step: int = 0
        self._active_cash_daily_return: float = self.cash_daily_return
        self._theta: list[list[float]] = []
        self._z_accum: list[list[float]] = []
        self._g_sq: list[list[float]] = []
        self._meta_weights: list[float] = []
        self._last_child_allocs: list[list[float]] = []
        self._child_drifted: list[list[float] | None] = []
        self._child_drifted_cash: list[float] = []

        # Strictly causal market-state trackers.
        self._ewma_var_short: float = 1e-4
        self._ewma_var_long: float = 1e-4
        self._ewma_corr: float = 0.35
        self._ewma_asset_excess: list[float] = []
        self._ew_wealth: float = 1.0
        self._ew_peak: float = 1.0
        self._feat_mean: list[float] = [0.0] * 4
        self._feat_var: list[float] = [1.0] * 4
        self._current_context: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0]

    @property
    def name(self) -> str:
        return self._name

    @property
    def expert_weights(self) -> list[float]:
        """Current smoothed meta-weights over child experts."""
        return list(self._meta_weights)

    @property
    def theta_matrix(self) -> tuple[tuple[float, ...], ...]:
        """Current ``K x 5`` contextual softmax parameter matrix."""
        return tuple(tuple(row) for row in self._theta)

    def set_cash_daily_return(self, cash_daily_return: float) -> None:
        if not math.isfinite(cash_daily_return):
            raise ValueError(f"cash_daily_return must be finite, got {cash_daily_return!r}.")
        self._active_cash_daily_return = float(cash_daily_return)
        for expert in self.experts:
            child_hook = getattr(expert, "set_cash_daily_return", None)
            if callable(child_hook):
                child_hook(self._active_cash_daily_return)

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._active_cash_daily_return = self.cash_daily_return
        k = len(self.experts)
        for expert in self.experts:
            expert.reset(n_assets)

        self._theta = [[0.0] * self.CONTEXT_DIM for _ in range(k)]
        self._z_accum = [[0.0] * self.CONTEXT_DIM for _ in range(k)]
        self._g_sq = [[0.0] * self.CONTEXT_DIM for _ in range(k)]
        self._meta_weights = [1.0 / float(k)] * k
        self._last_child_allocs = [[1.0 / float(n_assets)] * n_assets for _ in range(k)]
        self._child_drifted = [None for _ in range(k)]
        self._child_drifted_cash = [1.0] * k

        self._ewma_var_short = 1e-4
        self._ewma_var_long = 1e-4
        self._ewma_corr = 0.35
        self._ewma_asset_excess = [0.0] * n_assets
        self._ew_wealth = 1.0
        self._ew_peak = 1.0
        self._feat_mean = [0.0] * 4
        self._feat_var = [1.0] * 4
        self._current_context = [1.0, 0.0, 0.0, 0.0, 0.0]

    def _softmax_for_context(self, ctx: Sequence[float]) -> list[float]:
        k = len(self.experts)
        logits = [sum(map(operator.mul, self._theta[idx], ctx)) for idx in range(k)]
        max_l = max(logits)
        exps = [math.exp(max(-700.0, val - max_l)) for val in logits]
        tot = sum(exps)
        raw = [e / tot for e in exps] if tot > 0.0 else [1.0 / float(k)] * k
        floor = self.min_expert_weight
        if floor <= 0.0:
            return raw
        slack = 1.0 - floor * float(k)
        return [floor + slack * p for p in raw]

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")

        q_weights = self._meta_weights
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

    def _advance_causal_context(self, rets: Sequence[float], rf_t: float) -> list[float]:
        d = self._n_assets
        mean_r = sum(rets) / float(d)
        mean_sq = sum(r * r for r in rets) / float(d)
        corr_obs = (mean_r * mean_r) / (mean_sq + 1e-8)

        if self._step == 0:
            self._ewma_var_short = max(1e-7, mean_sq)
            self._ewma_var_long = max(1e-7, mean_sq)
            self._ewma_corr = corr_obs
            self._ewma_asset_excess = [r - rf_t for r in rets]
        else:
            sv = self._short_vol_decay
            lv = self._long_vol_decay
            cd = self._corr_decay
            td = self._trend_decay
            omt = 1.0 - td
            self._ewma_var_short = sv * self._ewma_var_short + (1.0 - sv) * mean_sq
            self._ewma_var_long = lv * self._ewma_var_long + (1.0 - lv) * mean_sq
            self._ewma_corr = cd * self._ewma_corr + (1.0 - cd) * corr_obs
            self._ewma_asset_excess = [
                td * prev + omt * (r - rf_t)
                for prev, r in zip(self._ewma_asset_excess, rets, strict=True)
            ]

        self._ew_wealth = max(_MIN_PRICE_RELATIVE, self._ew_wealth * (1.0 + mean_r))
        if self._ew_wealth > self._ew_peak:
            self._ew_peak = self._ew_wealth

        raw_feats = (
            0.5 * math.log(max(1e-8, self._ewma_var_short) / max(1e-8, self._ewma_var_long)),
            self._ewma_corr,
            sum(1.0 for v in self._ewma_asset_excess if v > 0.0) / float(d),
            max(0.0, 1.0 - self._ew_wealth / max(_MIN_PRICE_RELATIVE, self._ew_peak)),
        )

        # Update causal EWMA z-score moments (never expanding Welford).
        z_lam = self._z_decay
        omz = 1.0 - z_lam
        z_vals: list[float] = [1.0]
        feat_mean = self._feat_mean
        feat_var = self._feat_var
        warm = self._step + 1 >= self.min_context_obs
        for j in range(4):
            f_val = raw_feats[j]
            if self._step == 0:
                feat_mean[j] = f_val
                feat_var[j] = 1e-4
            else:
                prev_m = feat_mean[j]
                diff = f_val - prev_m
                feat_mean[j] = z_lam * prev_m + omz * f_val
                v_new = z_lam * feat_var[j] + omz * (diff * diff)
                feat_var[j] = v_new if v_new > 1e-8 else 1e-8
            if not warm:
                z_vals.append(0.0)
            else:
                z_raw = (f_val - feat_mean[j]) / math.sqrt(feat_var[j])
                z_vals.append(-3.0 if z_raw < -3.0 else (3.0 if z_raw > 3.0 else z_raw))
        return z_vals

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        cost_rate = self.cost_bps_hint / 10_000.0
        cash_ret = self._active_cash_daily_return
        k = len(self.experts)
        ctx = self._current_context

        # 1. Evaluate every child expert's realized net-of-cost wealth relative R_{t,k}.
        wealth_rels: list[float] = []
        for k_idx, (expert, alloc) in enumerate(
            zip(self.experts, self._last_child_allocs, strict=True)
        ):
            cash_w = max(0.0, 1.0 - sum(alloc))
            gross_ret = sum(map(operator.mul, alloc, rets)) + cash_w * cash_ret

            prev_drift = self._child_drifted[k_idx]
            if prev_drift is None:
                turnover = 0.0
            else:
                asset_diff = sum(
                    abs(w - dw) for w, dw in zip(alloc, prev_drift, strict=True)
                )
                turnover = 0.5 * (asset_diff + abs(cash_w - self._child_drifted_cash[k_idx]))

            net_ret = (1.0 + gross_ret) * (1.0 - turnover * cost_rate) - 1.0
            wealth_rels.append(max(_MIN_PRICE_RELATIVE, 1.0 + net_ret))

            denom = 1.0 + gross_ret
            if denom > _MIN_PRICE_RELATIVE:
                self._child_drifted[k_idx] = [
                    w * (1.0 + r) / denom for w, r in zip(alloc, rets, strict=True)
                ]
                self._child_drifted_cash[k_idx] = cash_w * (1.0 + cash_ret) / denom
            else:
                self._child_drifted[k_idx] = [0.0] * self._n_assets
                self._child_drifted_cash[k_idx] = 1.0

            expert.update(rets)

        # 2. Exact full-information log-wealth gradient wrt Theta on pre-trade context ctx:
        #    d(-ln(sum_m q_m R_m)) / d(Theta_{k,j}) = (q_k - p_k) * ctx_j.
        q_model = self._softmax_for_context(ctx)
        mix_rel = max(_MIN_PRICE_RELATIVE, sum(map(operator.mul, q_model, wealth_rels)))
        post = [(q_k * r_k) / mix_rel for q_k, r_k in zip(q_model, wealth_rels, strict=True)]

        inv_lr = 1.0 / self.learning_rate
        beta = self.adagrad_beta
        shrink_nonbias = self.l2_reg + inv_lr
        sqrt_fn = math.sqrt
        for k_idx in range(k):
            err_k = q_model[k_idx] - post[k_idx]
            z_row = self._z_accum[k_idx]
            g_row = self._g_sq[k_idx]
            th_row = self._theta[k_idx]
            for j in range(self.CONTEXT_DIM):
                grad_kj = err_k * ctx[j]
                z_new = z_row[j] + grad_kj
                g_new = g_row[j] + grad_kj * grad_kj
                z_row[j] = z_new
                g_row[j] = g_new
                t_stat = -z_new / (sqrt_fn(g_new) + beta)
                shrink = shrink_nonbias if j > 0 else inv_lr
                val = t_stat / shrink
                th_row[j] = -4.0 if val < -4.0 else (4.0 if val > 4.0 else val)

        # 3. Advance causal market-state context for day t + 1 and smooth meta-weights weekly.
        self._current_context = self._advance_causal_context(rets, cash_ret)
        self._step += 1

        if self._step % self.rebalance_every == 0:
            target_q = self._softmax_for_context(self._current_context)
            self._meta_weights = project_l1_kl_no_trade(
                target_q,
                self._meta_weights,
                penalty=self.meta_l1_penalty,
                total=1.0,
            )
