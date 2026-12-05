"""Hierarchical risk geometry & diversification portfolio allocators.

Implements pure-stdlib (Python 3.10+, zero external runtime dependencies) solvers and
strictly causal :class:`PortfolioStrategy` classes:

  - :func:`ward_seriation_order`: Lance-Williams Ward minimum-variance agglomerative
    clustering on exact Euclidean correlation distances ``d_ij = sqrt(0.5 * (1 - rho_ij))``.
  - :func:`solve_schur_allocation`: Schur Complementary Allocation (Cotton 2024) with
    Correlation-Space default (``space="corr"``) that runs Ward + Schur-complement
    recursive bisection on the correlation matrix ``R`` followed by ``1 / sigma_i`` leaf
    rescaling (preventing cross-asset ``1 / sigma_i^2`` bond collapse), plus canonical
    covariance-space mode (``space="cov"``) for research ablations.
  - :func:`solve_mdp`: Most Diversified Portfolio (Choueifaty & Coignard 2008) solved to
    certified Frank-Wolfe optimality via adaptive-restart FISTA on ``min_{z in Delta} 0.5 z^T R z``.
  - :class:`OnlineSchurPortfolio` (registered as ``online_schur`` in the default suite),
    :class:`OnlineHRPPortfolio` (library/CLI ablation), and :class:`OnlineMDPPortfolio`
    (library/CLI ablation).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Literal

from src.model.modern_ops import _cholesky_factor, _cholesky_solve_with_factor, _matvec
from src.model.portfolio_oco import _MIN_PRICE_RELATIVE, _validate_asset_returns, project_simplex


def _symmetrize_square(
    matrix: Sequence[Sequence[float]],
    *,
    name: str = "matrix",
) -> list[list[float]]:
    d = len(matrix)
    if d < 1:
        raise ValueError(f"{name} must be non-empty.")
    if any(len(row) != d for row in matrix):
        raise ValueError(f"{name} must be square.")
    sym = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            v_ij = float(matrix[i][j])
            v_ji = float(matrix[j][i])
            if not (math.isfinite(v_ij) and math.isfinite(v_ji)):
                raise ValueError(f"{name} contains non-finite entries at ({i}, {j}).")
            avg = 0.5 * (v_ij + v_ji)
            sym[i][j] = avg
            sym[j][i] = avg
    return sym


def _cov_to_corr_and_vols(
    cov_matrix: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[list[float]], list[float]]:
    """Symmetrize covariance matrix and extract correlation matrix ``R`` and volatilities."""
    sigma = _symmetrize_square(cov_matrix, name="cov_matrix")
    d = len(sigma)
    vols = [math.sqrt(max(1e-15, sigma[i][i])) for i in range(d)]
    corr = [[0.0] * d for _ in range(d)]
    for i in range(d):
        corr[i][i] = 1.0
        vi = vols[i]
        for j in range(i + 1, d):
            rho = sigma[i][j] / (vi * vols[j])
            rho = max(-1.0, min(1.0, rho))
            corr[i][j] = rho
            corr[j][i] = rho
    return sigma, corr, vols


def ward_seriation_order(corr_matrix: Sequence[Sequence[float]]) -> list[int]:
    """Return deterministic Ward-linkage leaf seriation on Euclidean correlation distances.

    Uses exact Lance-Williams Ward updates on squared correlation distances
    ``d_ij^2 = 0.5 * (1 - rho_ij)`` (Lopez de Prado 2016), with deterministic tie-breaking
    on minimum leaf indices so ordering is reproducible across platforms.
    """
    corr = _symmetrize_square(corr_matrix, name="corr_matrix")
    d = len(corr)
    if d <= 2:
        return list(range(d))

    # Active cluster maps: cluster_id -> ordered leaf list, size, min leaf index.
    members: dict[int, list[int]] = {i: [i] for i in range(d)}
    sizes: dict[int, int] = {i: 1 for i in range(d)}
    min_leaf: dict[int, int] = {i: i for i in range(d)}

    # Pairwise Ward dissimilarity W(A, B) = 2 * Delta_SSE(A, B); for singletons W(i, j) = d_ij^2.
    ward_sq: dict[tuple[int, int], float] = {}
    for i in range(d):
        for j in range(i + 1, d):
            rho = max(-1.0, min(1.0, corr[i][j]))
            ward_sq[(i, j)] = max(0.0, 0.5 * (1.0 - rho))

    active: list[int] = list(range(d))
    next_id = d

    while len(active) > 1:
        best_a = -1
        best_b = -1
        best_w = math.inf
        best_tie = (d, d)

        n_act = len(active)
        for idx_a in range(n_act):
            a = active[idx_a]
            min_a = min_leaf[a]
            for idx_b in range(idx_a + 1, n_act):
                b = active[idx_b]
                key = (a, b) if a < b else (b, a)
                w_ab = ward_sq[key]
                min_b = min_leaf[b]
                tie = (min_a, min_b) if min_a < min_b else (min_b, min_a)
                if w_ab < best_w - 1e-14 or (abs(w_ab - best_w) <= 1e-14 and tie < best_tie):
                    best_w = w_ab
                    best_a = a
                    best_b = b
                    best_tie = tie

        # Order child subtrees deterministically by smallest leaf index.
        if min_leaf[best_a] > min_leaf[best_b]:
            best_a, best_b = best_b, best_a

        n_a = sizes[best_a]
        n_b = sizes[best_b]
        n_u = n_a + n_b
        w_ab = best_w

        u_id = next_id
        next_id += 1
        members[u_id] = members[best_a] + members[best_b]
        sizes[u_id] = n_u
        min_leaf[u_id] = min(min_leaf[best_a], min_leaf[best_b])

        remaining = [c for c in active if c != best_a and c != best_b]
        for c in remaining:
            n_c = sizes[c]
            k_ac = (best_a, c) if best_a < c else (c, best_a)
            k_bc = (best_b, c) if best_b < c else (c, best_b)
            w_ac = ward_sq[k_ac]
            w_bc = ward_sq[k_bc]
            denom = float(n_u + n_c)
            w_uc = ((n_a + n_c) * w_ac + (n_b + n_c) * w_bc - n_c * w_ab) / denom
            ward_sq[(c, u_id)] = max(0.0, w_uc)

        # Clean up retired clusters and activate merged node.
        del members[best_a], members[best_b]
        del sizes[best_a], sizes[best_b]
        del min_leaf[best_a], min_leaf[best_b]
        remaining.append(u_id)
        active = remaining

    return list(members[active[0]])


def _submatrix(
    mat: Sequence[Sequence[float]],
    rows: Sequence[int],
    cols: Sequence[int],
) -> list[list[float]]:
    return [[mat[r][c] for c in cols] for r in rows]


def _is_strictly_spd(mat: Sequence[Sequence[float]], *, min_diag_ratio: float = 1e-10) -> bool:
    """Verify positive diagonal and exact Cholesky factorization without exceptions."""
    n = len(mat)
    if n == 0:
        return False
    diags = [mat[i][i] for i in range(n)]
    if any(not math.isfinite(v) or v <= 0.0 for v in diags):
        return False
    mean_diag = sum(diags) / float(n)
    if min(diags) <= min_diag_ratio * max(1e-12, mean_diag):
        return False
    # Exact Cholesky check without ridge fallback to confirm strict SPD.
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                diag_rem = mat[i][i] - s
                if not math.isfinite(diag_rem) or diag_rem <= 1e-14:
                    return False
                chol[i][j] = math.sqrt(diag_rem)
            else:
                chol[i][j] = (mat[i][j] - s) / chol[j][j]
    return True


def _schur_complement(
    block_a: Sequence[Sequence[float]],
    block_b: Sequence[Sequence[float]],
    block_d: Sequence[Sequence[float]],
    gamma: float,
) -> list[list[float]]:
    """Compute symmetrized ``S_A = A - gamma * B D^{-1} B^T`` with SPD safety fallback."""
    m = len(block_a)
    k = len(block_d)
    if gamma <= 0.0 or m == 0 or k == 0:
        return [list(row) for row in block_a]

    if not _is_strictly_spd(block_d):
        return [list(row) for row in block_a]

    chol_d = _cholesky_factor(block_d)
    # Solve D * X = B^T column-by-column; column i of B^T is row i of B.
    d_inv_bt: list[list[float]] = [
        _cholesky_solve_with_factor(chol_d, block_b[i]) for i in range(m)
    ]

    schur = [[0.0] * m for _ in range(m)]
    for i in range(m):
        b_i = block_b[i]
        for j in range(i, m):
            # (B D^{-1} B^T)_{ij} = dot(B_i, (D^{-1} B^T)_j)
            quad = sum(map(operator.mul, b_i, d_inv_bt[j]))
            val = 0.5 * (block_a[i][j] + block_a[j][i]) - gamma * quad
            schur[i][j] = val
            schur[j][i] = val

    if not _is_strictly_spd(schur):
        return [list(row) for row in block_a]
    return schur


def _quad_form(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> float:
    mv = _matvec(mat, vec)
    return float(sum(map(operator.mul, vec, mv)))


def solve_schur_allocation(
    cov_matrix: Sequence[Sequence[float]],
    *,
    gamma: float = 0.5,
    space: Literal["corr", "cov"] = "corr",
    min_split: float = 0.05,
) -> list[float]:
    """Compute Schur Complementary Allocation weights on the long-only simplex.

    Parameters
    ----------
    cov_matrix:
        Symmetric ``d x d`` covariance matrix.
    gamma:
        Schur augmentation factor in ``[0, 1]``. ``gamma=0.0`` recovers Hierarchical Risk
        Parity (HRP); ``gamma=0.5`` (default) smoothly blends hierarchical stability with
        cross-cluster Schur-complement conditioning; ``gamma=1.0`` applies full Schur
        complements at each split.
    space:
        ``"corr"`` (default): runs Ward seriation + bottom-up Schur-complement recursive
        bisection on the correlation matrix ``R``, then rescales leaf weights by ``1 / sigma_i``
        and normalizes to the simplex (preserving exact Equal Risk Contribution on uncorrelated
        assets of any dimension ``d`` while preventing ``1 / sigma_i^2`` bond collapse across
        mixed asset classes). ``"cov"``: runs Cotton (2024) recursion directly on ``Sigma``.
    min_split:
        Lower bound on each recursive split fraction ``alpha in [min_split, 1 - min_split]``,
        guaranteeing strict long-only simplex interiority even under extreme correlations.
    """
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be finite and in [0, 1], got {gamma!r}.")
    if space not in {"corr", "cov"}:
        raise ValueError(f"space must be 'corr' or 'cov', got {space!r}.")
    if not math.isfinite(min_split) or not (0.0 <= min_split <= 0.5):
        raise ValueError(f"min_split must be finite and in [0, 0.5], got {min_split!r}.")

    sigma, corr, vols = _cov_to_corr_and_vols(cov_matrix)
    d = len(sigma)
    if d == 1:
        return [1.0]

    order = ward_seriation_order(corr)
    base_mat = corr if space == "corr" else sigma
    ordered_mat = _submatrix(base_mat, order, order)

    def _recurse(sub_mat: list[list[float]]) -> list[float]:
        n = len(sub_mat)
        if n == 1:
            return [1.0]

        mid = n // 2
        left_pos = list(range(mid))
        right_pos = list(range(mid, n))

        block_a = _submatrix(sub_mat, left_pos, left_pos)
        block_d = _submatrix(sub_mat, right_pos, right_pos)
        block_b = _submatrix(sub_mat, left_pos, right_pos)
        block_bt = _submatrix(sub_mat, right_pos, left_pos)

        s_a = _schur_complement(block_a, block_b, block_d, gamma)
        s_d = _schur_complement(block_d, block_bt, block_a, gamma)

        w_a = _recurse(s_a)
        w_d = _recurse(s_d)

        var_a = max(1e-15, _quad_form(s_a, w_a))
        var_d = max(1e-15, _quad_form(s_d, w_d))
        alpha = var_d / (var_a + var_d)
        alpha = max(min_split, min(1.0 - min_split, alpha))

        return [alpha * w for w in w_a] + [(1.0 - alpha) * w for w in w_d]

    ordered_weights = _recurse(ordered_mat)
    raw_weights = [0.0] * d
    for pos, orig_idx in enumerate(order):
        raw_weights[orig_idx] = ordered_weights[pos]

    rescaled = (
        [raw_weights[i] / vols[i] for i in range(d)] if space == "corr" else raw_weights
    )

    total = sum(rescaled)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / float(d)] * d
    return [w / total for w in rescaled]


def _max_eigenvalue_power(mat: Sequence[Sequence[float]], *, n_iter: int = 25) -> float:
    """Estimate largest eigenvalue of symmetric PSD matrix via power iteration."""
    d = len(mat)
    vec = [1.0 / math.sqrt(float(d))] * d
    lam = float(d)
    for _ in range(n_iter):
        mv = _matvec(mat, vec)
        norm = math.sqrt(sum(v * v for v in mv))
        if norm <= 1e-15:
            return 1.0
        vec = [v / norm for v in mv]
        lam = float(sum(map(operator.mul, vec, _matvec(mat, vec))))
    # Upper-bound safely with Gershgorin cap and 2% safety factor for FISTA descent.
    gersh = max(sum(abs(x) for x in row) for row in mat)
    return min(gersh, max(1e-12, lam * 1.02))


def solve_mdp(
    cov_matrix: Sequence[Sequence[float]],
    *,
    tol: float = 1e-11,
    max_iter: int = 300,
) -> list[float]:
    """Solve the long-only Most Diversified Portfolio (Choueifaty & Coignard 2008).

    Maximizes the Diversification Ratio ``DR(w) = (w^T sigma) / sqrt(w^T Sigma w)`` over
    ``w in Delta_d`` via the exact convex reparameterization
    ``z* = argmin_{z in Delta_d} 0.5 * z^T R z`` solved using adaptive-restart FISTA
    (O'Donoghue & Candes 2015) certified by the exact Frank-Wolfe duality gap, followed by
    ``w_i* proportional to z_i* / sigma_i``.
    """
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")

    _, corr, vols = _cov_to_corr_and_vols(cov_matrix)
    d = len(corr)
    if d == 1:
        return [1.0]

    lip = _max_eigenvalue_power(corr)
    step = 1.0 / lip

    z = [1.0 / float(d)] * d
    y = list(z)
    t_k = 1.0

    for _ in range(max_iter):
        grad_y = _matvec(corr, y)
        z_next = project_simplex([yi - step * gi for yi, gi in zip(y, grad_y, strict=True)])

        # Exact Frank-Wolfe duality gap at z_next: z^T R z - min_i (R z)_i.
        grad_z = _matvec(corr, z_next)
        fw_gap = float(sum(map(operator.mul, z_next, grad_z))) - min(grad_z)
        if fw_gap <= tol:
            z = z_next
            break

        # Adaptive gradient restart (O'Donoghue & Candes 2015) eliminates FISTA ripples.
        restart_dot = sum(
            (yi - zni) * (zni - zi)
            for yi, zni, zi in zip(y, z_next, z, strict=True)
        )
        if restart_dot > 0.0:
            t_k = 1.0
            y = list(z_next)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            beta = (t_k - 1.0) / t_next
            y = [
                zni + beta * (zni - zi)
                for zni, zi in zip(z_next, z, strict=True)
            ]
            t_k = t_next
        z = z_next

    raw = [max(0.0, z[i]) / vols[i] for i in range(d)]
    total = sum(raw)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / float(d)] * d
    return [w / total for w in raw]


class _CausalCovariancePortfolio:
    """Shared strictly causal shrunk-EWMA covariance backbone with drifted holding."""

    def __init__(
        self,
        *,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 21,
        min_obs: int | None = None,
        min_vol_obs: int = 5,
        name: str = "causal_cov",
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

        self.ewma_decay: float = float(ewma_decay)
        self.shrinkage: float = float(shrinkage)
        self.diag_floor: float = float(diag_floor)
        self.trading_days: int = trading_days
        self.rebalance_every: int = rebalance_every
        self.min_obs: int | None = min_obs
        self.min_vol_obs: int = min_vol_obs
        self._name: str = name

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

    def _solve_target_weights(self, shrunk_cov: list[list[float]]) -> list[float]:
        raise NotImplementedError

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
            shrunk_cov = self._shrunk_annualized_cov()
            self._weights = self._solve_target_weights(shrunk_cov)
        else:
            self._weights = drifted


class OnlineSchurPortfolio(_CausalCovariancePortfolio):
    """Strictly causal Online Schur Complementary Allocation (Ward + Schur + 1/sigma).

    Defaults to Correlation-Space Schur (``space="corr"``, ``gamma=0.5``, monthly
    ``rebalance_every=21``) to capture hierarchical correlation clustering and cross-cluster
    hedging without collapsing into ultra-low-volatility bond assets under ``1/sigma^2``
    variance weighting.
    """

    def __init__(
        self,
        *,
        gamma: float = 0.5,
        space: Literal["corr", "cov"] = "corr",
        min_split: float = 0.05,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 21,
        min_obs: int | None = None,
        min_vol_obs: int = 5,
        name: str = "online_schur",
    ) -> None:
        if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be finite and in [0, 1], got {gamma!r}.")
        if space not in {"corr", "cov"}:
            raise ValueError(f"space must be 'corr' or 'cov', got {space!r}.")
        if not math.isfinite(min_split) or not (0.0 <= min_split <= 0.5):
            raise ValueError(f"min_split must be finite and in [0, 0.5], got {min_split!r}.")
        super().__init__(
            ewma_decay=ewma_decay,
            shrinkage=shrinkage,
            diag_floor=diag_floor,
            trading_days=trading_days,
            rebalance_every=rebalance_every,
            min_obs=min_obs,
            min_vol_obs=min_vol_obs,
            name=name,
        )
        self.gamma: float = float(gamma)
        self.space: Literal["corr", "cov"] = space
        self.min_split: float = float(min_split)

    def _solve_target_weights(self, shrunk_cov: list[list[float]]) -> list[float]:
        return solve_schur_allocation(
            shrunk_cov,
            gamma=self.gamma,
            space=self.space,
            min_split=self.min_split,
        )


class OnlineHRPPortfolio(OnlineSchurPortfolio):
    """Strictly causal Online Hierarchical Risk Parity (Lopez de Prado 2016) ablation baseline.

    Equivalent to :class:`OnlineSchurPortfolio` with ``gamma=0.0`` (default ``space="cov"``
    for canonical covariance-space HRP, or ``space="corr"`` for correlation-space HRP).
    Provided as a library/CLI research ablation (not registered in the 28-strategy web suite).
    """

    def __init__(
        self,
        *,
        space: Literal["corr", "cov"] = "cov",
        min_split: float = 0.05,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 21,
        min_obs: int | None = None,
        min_vol_obs: int = 5,
        name: str = "online_hrp",
    ) -> None:
        super().__init__(
            gamma=0.0,
            space=space,
            min_split=min_split,
            ewma_decay=ewma_decay,
            shrinkage=shrinkage,
            diag_floor=diag_floor,
            trading_days=trading_days,
            rebalance_every=rebalance_every,
            min_obs=min_obs,
            min_vol_obs=min_vol_obs,
            name=name,
        )


class OnlineMDPPortfolio(_CausalCovariancePortfolio):
    """Strictly causal Online Most Diversified Portfolio (Choueifaty & Coignard 2008) ablation.

    Provided as a library/CLI research ablation (not registered in the 28-strategy web suite).
    """

    def __init__(
        self,
        *,
        ewma_decay: float = 0.5 ** (1.0 / 63.0),
        shrinkage: float = 0.25,
        diag_floor: float = 1e-6,
        trading_days: int = 252,
        rebalance_every: int = 21,
        min_obs: int | None = None,
        min_vol_obs: int = 5,
        tol: float = 1e-11,
        max_iter: int = 300,
        name: str = "online_mdp",
    ) -> None:
        if not math.isfinite(tol) or tol <= 0.0:
            raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")
        super().__init__(
            ewma_decay=ewma_decay,
            shrinkage=shrinkage,
            diag_floor=diag_floor,
            trading_days=trading_days,
            rebalance_every=rebalance_every,
            min_obs=min_obs,
            min_vol_obs=min_vol_obs,
            name=name,
        )
        self.tol: float = float(tol)
        self.max_iter: int = max_iter

    def _solve_target_weights(self, shrunk_cov: list[list[float]]) -> list[float]:
        return solve_mdp(shrunk_cov, tol=self.tol, max_iter=self.max_iter)
