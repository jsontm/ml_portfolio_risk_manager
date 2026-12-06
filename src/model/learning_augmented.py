"""Learning-augmented online portfolio selection with provable adversarial floors.

Implements :class:`BlockRAMPortfolio` based on Zhang, Zhao & Zomaya (NeurIPS 2025,
*Learning-Augmented Online Portfolio Selection*), adapted for daily financial markets
with three production refinements:

1. **Multi-day holding blocks** (``block_days``, default 10): rebalances bucket-to-asset
   assignments strictly at block boundaries and holds drifted asset shares intra-block
   for exact zero intra-block turnover.
2. **Causal cross-sectional risk-adjusted ranker with exact-bijection lazy-permutation
   hysteresis**: ranks assets using strictly causal trailing excess log-return
   Sharpe-like z-scores and swaps adjacent buckets only when the scale-free
   cross-sectional z-score gap exceeds ``hysteresis_z``, cutting turnover while
   preserving a strict permutation bijection ``pi_b in S_d``.
3. **Consistency-robustness calibration + Schur-concave capped-simplex contraction**:
   initializes bucket shares ``W_{0,k}`` to the unique maximum-entropy geometric profile
   achieving exact robustness factor ``c_0 = d * (prod_k W_{0,k})^(1/d) = robustness_floor``
   (``1.0`` recovers uniform ``1/d``; ``0.90`` gives strong active rank conviction with a
   provable ``0.90 * S_T^{GM}`` adversarial floor). At each block boundary, any bucket
   exceeding ``max_bucket_share`` is projected onto the capped simplex (and optionally
   mixed by ``contraction_gamma``). Both maps satisfy exact Hardy-Littlewood-Polya
   majorization ``W' <=_maj W``, so ``prod_k W'_k >= prod_k W_k`` holds deterministically
   and **Theorem 2.1's exact adversarial AM-GM gross wealth floor**
   ``S_T >= robustness_floor * (prod_i W_{T,i}^{asset})^(1/d)`` is preserved on every path.

All routines use Python 3.10+ standard library only (zero external runtime dependencies).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.model.portfolio_oco import (
    _MIN_PRICE_RELATIVE,
    _validate_asset_returns,
    project_capped_simplex,
)


def _solve_geometric_bucket_profile(n_assets: int, robustness_floor: float) -> list[float]:
    """Return descending positive shares summing to 1 with ``d * (prod w)^(1/d) == rho``."""
    if n_assets <= 1 or robustness_floor >= 1.0 - 1e-12:
        return [1.0 / float(n_assets)] * n_assets

    inv_d = 1.0 / float(n_assets)
    inv_span = 1.0 / float(n_assets - 1)
    lo = 0.0
    hi = 1.0

    def _floor_factor(beta: float) -> float:
        raw = [math.exp(-beta * float(k) * inv_span) for k in range(n_assets)]
        total = sum(raw)
        log_prod = sum(math.log(max(1e-300, v / total)) for v in raw)
        return float(n_assets) * math.exp(log_prod * inv_d)

    # Expand upper bracket until floor factor drops below target robustness_floor.
    while _floor_factor(hi) > robustness_floor and hi < 200.0:
        hi *= 2.0

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _floor_factor(mid) > robustness_floor:
            lo = mid
        else:
            hi = mid

    beta_star = 0.5 * (lo + hi)
    raw = [math.exp(-beta_star * float(k) * inv_span) for k in range(n_assets)]
    total = sum(raw)
    return [v / total for v in raw]


class BlockRAMPortfolio:
    """Learning-augmented Rank-and-Allocate Method (Block-RAM) with exact AM-GM floor.

    Maintains ``d`` internal rank buckets whose wealths ``W_{t,0}, ..., W_{t,d-1}``
    start at the calibrated geometric profile with exact AM-GM factor
    ``c_0 = robustness_floor in (0, 1]``. At every block boundary ``t = b * block_days``:

      1. Applies Schur-concave capped-simplex projection (if ``max_k W_k / S > max_bucket_share``)
         and optional uniform mixing ``W'_k = (1 - gamma) * W_k + (gamma / d) * S``
         (preserving total wealth ``S = sum_k W_k`` and non-decreasing ``prod_k W_k``).
      2. Orders buckets descending by wealth ``W'_{sigma(0)} >= ... >= W'_{sigma(d-1)}``.
      3. Computes strictly causal cross-sectional standardized risk-adjusted scores
         ``z_i`` from returns observed on days ``0..t-1`` and updates the bijection
         ``pi_b in S_d`` via lazy adjacent-swap hysteresis (swapping adjacent ranks
         ``r, r+1`` iff ``z_{pi(r+1)} > z_{pi(r)} + hysteresis_z``).
      4. Assigns asset ``i = pi_b(r)`` the exact weight share ``W'_{sigma(r)} / S``.

    Inside each block, assets are held buy-and-hold so bucket wealths compound with their
    assigned asset's realized returns and intra-block turnover is strictly zero.
    """

    def __init__(
        self,
        *,
        block_days: int = 10,
        hysteresis_z: float = 0.20,
        robustness_floor: float = 0.90,
        max_bucket_share: float = 0.35,
        contraction_gamma: float = 0.0,
        horizons: Sequence[int] = (21, 63, 126),
        vol_half_life: float = 63.0,
        vol_floor: float = 1e-4,
        min_obs: int = 21,
        name: str = "block_ram",
    ) -> None:
        if block_days < 1:
            raise ValueError(f"block_days must be >= 1, got {block_days!r}.")
        if not math.isfinite(hysteresis_z) or hysteresis_z < 0.0:
            raise ValueError(f"hysteresis_z must be finite and >= 0, got {hysteresis_z!r}.")
        if not math.isfinite(robustness_floor) or not (0.0 < robustness_floor <= 1.0):
            raise ValueError(
                f"robustness_floor must be finite and in (0, 1], got {robustness_floor!r}."
            )
        if not math.isfinite(max_bucket_share) or not (0.0 < max_bucket_share <= 1.0):
            raise ValueError(
                f"max_bucket_share must be finite and in (0, 1], got {max_bucket_share!r}."
            )
        if not math.isfinite(contraction_gamma) or not (0.0 <= contraction_gamma < 1.0):
            raise ValueError(
                f"contraction_gamma must be finite and in [0, 1), got {contraction_gamma!r}."
            )
        clean_horizons = tuple(sorted({int(h) for h in horizons}))
        if not clean_horizons or any(h < 2 for h in clean_horizons):
            raise ValueError(f"horizons must contain integers >= 2, got {horizons!r}.")
        if not math.isfinite(vol_half_life) or vol_half_life <= 0.0:
            raise ValueError(f"vol_half_life must be finite and > 0, got {vol_half_life!r}.")
        if not math.isfinite(vol_floor) or vol_floor <= 0.0:
            raise ValueError(f"vol_floor must be finite and > 0, got {vol_floor!r}.")
        if min_obs < 2:
            raise ValueError(f"min_obs must be >= 2, got {min_obs!r}.")

        self.block_days: int = int(block_days)
        self.hysteresis_z: float = float(hysteresis_z)
        self.robustness_floor: float = float(robustness_floor)
        self.max_bucket_share: float = float(max_bucket_share)
        self.contraction_gamma: float = float(contraction_gamma)
        self.horizons: tuple[int, ...] = clean_horizons
        self._sqrt_horizons: tuple[float, ...] = tuple(math.sqrt(float(h)) for h in clean_horizons)
        self.vol_half_life: float = float(vol_half_life)
        self._ewma_decay: float = 0.5 ** (1.0 / self.vol_half_life)
        self.vol_floor: float = float(vol_floor)
        self.min_obs: int = int(min_obs)
        self._name: str = name

        self._n_assets: int = 0
        self._step: int = 0
        self._last_cash_return: float = 0.0
        self._excess_log_rets: list[list[float]] = []
        self._ewma_var: list[float] = []
        self._bucket_wealths: list[float] = []
        self._bucket_order: list[int] = []  # rank r -> bucket index sigma(r)
        self._rank_to_asset: list[int] = []  # rank r -> asset index pi(r)
        self._asset_log_wealth: list[float] = []
        self._weights: list[float] = []
        self._activated: bool = False
        self._initial_floor_factor: float = 1.0
        self._last_am_gm_floor_ratio: float = 1.0

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_cost_aware(self) -> bool:
        return False

    @property
    def initial_floor_factor(self) -> float:
        """Exact Theorem 2.1 adversarial floor constant ``c_0 = d * (prod_k W_{0,k})^(1/d)``."""
        return self._initial_floor_factor

    @property
    def last_am_gm_floor_ratio(self) -> float:
        """Latest gross wealth divided by exact geometric-mean asset wealth ``S_t / S_t^{GM}``."""
        return self._last_am_gm_floor_ratio

    @property
    def bucket_wealths(self) -> tuple[float, ...]:
        """Current internal bucket wealth vector ``(W_{t,0}, ..., W_{t,d-1})``."""
        return tuple(self._bucket_wealths)

    def set_cash_daily_return(self, rf_daily: float) -> None:
        """Record realized cash/T-bill daily return for the day being updated."""
        val = float(rf_daily)
        if not math.isfinite(val):
            raise ValueError(f"rf_daily must be finite, got {rf_daily!r}.")
        self._last_cash_return = val

    def _calibrated_profile(self, n_assets: int) -> list[float]:
        profile = _solve_geometric_bucket_profile(n_assets, self.robustness_floor)
        eff_cap = max(self.max_bucket_share, 1.0 / float(n_assets))
        if max(profile) > eff_cap:
            profile = project_capped_simplex(profile, cap=eff_cap, total=1.0)
        return profile

    def reset(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError(f"n_assets must be >= 1, got {n_assets!r}.")
        self._n_assets = n_assets
        self._step = 0
        self._last_cash_return = 0.0
        self._excess_log_rets = [[] for _ in range(n_assets)]
        self._ewma_var = [0.0] * n_assets

        # Start strictly uniform (100% ticker-order symmetric) during warmup; the
        # calibrated geometric profile activates once at the first post-warmup boundary.
        inv_d = 1.0 / float(n_assets)
        self._bucket_wealths = [inv_d] * n_assets
        self._bucket_order = list(range(n_assets))
        self._rank_to_asset = list(range(n_assets))
        self._asset_log_wealth = [0.0] * n_assets
        self._activated = False

        profile = self._calibrated_profile(n_assets)
        log_prod = sum(math.log(max(1e-300, w)) for w in profile)
        self._initial_floor_factor = float(n_assets) * math.exp(log_prod / float(n_assets))
        self._last_am_gm_floor_ratio = 1.0
        self._rebuild_weights_from_buckets()

    def select_weights(self) -> list[float]:
        if self._n_assets < 1:
            raise ValueError("Strategy not initialized; call reset(n_assets) first.")
        return list(self._weights)

    def _compute_cross_sectional_z_scores(self) -> list[float] | None:
        """Compute strictly causal cross-sectional standardized risk-adjusted scores."""
        d = self._n_assets
        if d <= 1 or self._step < self.min_obs:
            return None
        active = [
            (h, sqrt_h)
            for h, sqrt_h in zip(self.horizons, self._sqrt_horizons, strict=True)
            if self._step >= h
        ]
        if not active:
            return None

        inv_n_h = 1.0 / float(len(active))
        raw_scores: list[float] = []
        for i in range(d):
            sig_i = max(self.vol_floor, math.sqrt(max(0.0, self._ewma_var[i])))
            hist_i = self._excess_log_rets[i]
            s_val = 0.0
            for h, sqrt_h in active:
                s_val += sum(hist_i[-h:]) / (sig_i * sqrt_h)
            raw_scores.append(s_val * inv_n_h)

        mean_s = sum(raw_scores) / float(d)
        var_s = sum((v - mean_s) ** 2 for v in raw_scores) / float(d)
        if var_s <= 1e-18:
            return [0.0] * d
        inv_std = 1.0 / math.sqrt(var_s)
        return [(v - mean_s) * inv_std for v in raw_scores]

    def _update_bijection_with_hysteresis(
        self, z_scores: Sequence[float], *, force_sort: bool = False
    ) -> None:
        """Update rank->asset bijection via lazy adjacent-swap hysteresis.

        Swaps adjacent ranks ``(r, r+1)`` strictly when
        ``z[pi(r+1)] > z[pi(r)] + hysteresis_z``. Because each swap strictly raises
        ``sum_r (d - r) * z[pi(r)]`` by more than ``hysteresis_z``, termination is
        guaranteed and ``self._rank_to_asset`` remains an exact bijection in ``S_d``.
        """
        d = self._n_assets
        perm = list(self._rank_to_asset)
        h = self.hysteresis_z

        if force_sort or h == 0.0:
            perm.sort(key=lambda idx: (-z_scores[idx], idx))
            self._rank_to_asset = perm
            return

        for _ in range(d):
            swapped = False
            for r in range(d - 1):
                a_hi = perm[r]
                a_lo = perm[r + 1]
                if z_scores[a_lo] > z_scores[a_hi] + h:
                    perm[r], perm[r + 1] = a_lo, a_hi
                    swapped = True
            if not swapped:
                break
        self._rank_to_asset = perm

    def _rebuild_weights_from_buckets(self) -> None:
        """Map current bucket wealths via (bucket_order, rank_to_asset) to simplex weights."""
        d = self._n_assets
        if d == 1:
            self._weights = [1.0]
            return
        total_w = sum(self._bucket_wealths)
        if total_w <= _MIN_PRICE_RELATIVE:
            inv_d = 1.0 / float(d)
            self._weights = [inv_d] * d
            return
        inv_total = 1.0 / total_w
        weights = [0.0] * d
        for rank in range(d):
            bucket_idx = self._bucket_order[rank]
            asset_idx = self._rank_to_asset[rank]
            weights[asset_idx] = self._bucket_wealths[bucket_idx] * inv_total
        self._weights = weights

    def update(self, asset_returns: Sequence[float]) -> None:
        rets = _validate_asset_returns(asset_returns, self._n_assets)
        d = self._n_assets
        rf_t = self._last_cash_return
        log_rf = math.log(max(_MIN_PRICE_RELATIVE, 1.0 + rf_t))

        lam = self._ewma_decay
        one_minus_lam = 1.0 - lam
        is_first = self._step == 0

        # 1. Compound each bucket with its assigned asset's realized gross price relative.
        for rank in range(d):
            bucket_idx = self._bucket_order[rank]
            asset_idx = self._rank_to_asset[rank]
            rel = max(_MIN_PRICE_RELATIVE, 1.0 + rets[asset_idx])
            self._bucket_wealths[bucket_idx] *= rel

        # 2. Update causal ranker histories and exact geometric-mean benchmark diagnostic.
        for i, r_i in enumerate(rets):
            rel_i = max(_MIN_PRICE_RELATIVE, 1.0 + r_i)
            log_rel = math.log(rel_i)
            self._asset_log_wealth[i] += log_rel
            e_i = log_rel - log_rf
            self._excess_log_rets[i].append(e_i)
            sq = e_i * e_i
            if is_first:
                self._ewma_var[i] = sq
            else:
                self._ewma_var[i] = lam * self._ewma_var[i] + one_minus_lam * sq

        total_wealth = sum(self._bucket_wealths)
        mean_asset_log_w = sum(self._asset_log_wealth) / float(d)
        gm_wealth = math.exp(min(700.0, max(-700.0, mean_asset_log_w)))
        if gm_wealth > _MIN_PRICE_RELATIVE:
            self._last_am_gm_floor_ratio = total_wealth / gm_wealth

        self._step += 1

        # 3. At block boundaries, apply Schur-concave contraction and re-assign bijection.
        #    Intra-block days strictly hold drifted bucket shares (exact zero turnover).
        if self._step % self.block_days == 0 and d > 1 and total_wealth > _MIN_PRICE_RELATIVE:
            z_scores = self._compute_cross_sectional_z_scores()
            if not self._activated:
                if z_scores is not None:
                    # Single activation step: calibrate descending bucket wealths from S_t0
                    # (preserving S_t0 >= S_t0^GM => d*(prod W'_t0)^(1/d) >= rho * S_t0^GM)
                    # and sort rank->asset strictly by causal z_scores (permutation-invariant).
                    profile = self._calibrated_profile(d)
                    self._bucket_wealths = [total_wealth * p_k for p_k in profile]
                    self._bucket_order = list(range(d))
                    self._update_bijection_with_hysteresis(z_scores, force_sort=True)
                    self._activated = True
            else:
                # (a) Capped-simplex Schur-concave projection (exact majorization W' <=_maj W).
                eff_cap = max(self.max_bucket_share, 1.0 / float(d))
                shares = [w_k / total_wealth for w_k in self._bucket_wealths]
                if max(shares) > eff_cap:
                    capped = project_capped_simplex(shares, cap=eff_cap, total=1.0)
                    self._bucket_wealths = [s_k * total_wealth for s_k in capped]

                # (b) Optional smooth doubly-stochastic contraction toward uniform.
                gamma = self.contraction_gamma
                if gamma > 0.0:
                    uniform_share = total_wealth / float(d)
                    one_minus_g = 1.0 - gamma
                    self._bucket_wealths = [
                        one_minus_g * w_k + gamma * uniform_share for w_k in self._bucket_wealths
                    ]

                # Order buckets descending by wealth (deterministic index tie-breaker).
                self._bucket_order = sorted(
                    range(d),
                    key=lambda k: (-self._bucket_wealths[k], k),
                )

                if z_scores is not None:
                    self._update_bijection_with_hysteresis(z_scores)

        # 4. Update weights (either exact drifted shares intra-block or new block allocation).
        self._rebuild_weights_from_buckets()
