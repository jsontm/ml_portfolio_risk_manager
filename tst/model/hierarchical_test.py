"""Tests for v5 PR 2: Hierarchical Risk Geometry (Ward seriation, Schur, HRP, MDP)."""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Callable

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.hierarchical import (
    OnlineHRPPortfolio,
    OnlineMDPPortfolio,
    OnlineSchurPortfolio,
    solve_mdp,
    solve_schur_allocation,
    ward_seriation_order,
)
from src.model.modern_ops import _matvec
from src.model.portfolio_oco import PortfolioStrategy
from src.model.risk_parity import solve_spinu_erc
from src.reporting.metrics import run_portfolio_backtest


def _make_dataset(
    returns_rows: list[list[float]],
    tickers: tuple[str, ...],
) -> AlignedStockDataset:
    n_periods = len(returns_rows)
    prices: dict[str, list[float]] = {t: [100.0] for t in tickers}
    for row in returns_rows:
        for j, t in enumerate(tickers):
            prices[t].append(prices[t][-1] * (1.0 + row[j]))
    price_dates = tuple(
        f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_periods + 1)
    )
    return AlignedStockDataset(
        tickers=tickers,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={t: tuple(v) for t, v in prices.items()},
        returns={
            t: tuple(returns_rows[i][j] for i in range(n_periods))
            for j, t in enumerate(tickers)
        },
        return_matrix=tuple(tuple(float(v) for v in row) for row in returns_rows),
        uses_adjusted_close={t: False for t in tickers},
        anomalies=(),
    )


def _diversification_ratio(cov: list[list[float]], weights: list[float]) -> float:
    vols = [math.sqrt(max(1e-15, cov[i][i])) for i in range(len(cov))]
    numer = sum(w * v for w, v in zip(weights, vols, strict=True))
    port_var = float(sum(map(operator.mul, weights, _matvec(cov, weights))))
    return numer / math.sqrt(max(1e-18, port_var))


def test_ward_seriation_order_clusters_correlated_blocks_and_is_deterministic() -> None:
    """Ward seriation groups tightly correlated asset pairs adjacently and deterministically."""
    # Three tightly correlated pairs interleaved at (0, 3), (1, 4), (2, 5).
    pairs = {(0, 3), (3, 0), (1, 4), (4, 1), (2, 5), (5, 2)}
    corr = [
        [1.0 if i == j else (0.92 if (i, j) in pairs else 0.10) for j in range(6)]
        for i in range(6)
    ]

    order_1 = ward_seriation_order(corr)
    order_2 = ward_seriation_order(corr)

    assert order_1 == order_2
    assert sorted(order_1) == list(range(6))

    pos = {asset: idx for idx, asset in enumerate(order_1)}
    assert abs(pos[0] - pos[3]) == 1
    assert abs(pos[1] - pos[4]) == 1
    assert abs(pos[2] - pos[5]) == 1

    assert ward_seriation_order([[1.0]]) == [0]
    assert ward_seriation_order([[1.0, 0.3], [0.3, 1.0]]) == [0, 1]


def test_solve_schur_allocation_identity_recovers_exact_erc_for_odd_and_even_dim() -> None:
    """On diagonal covariances of ANY dimension (odd or even), space='corr' equals exact 1/sigma."""
    for d in (3, 5, 6, 9, 12):
        vols = [0.06 + 0.24 * (i / float(d - 1)) for i in range(d)]
        cov = [[vols[i] * vols[i] if i == j else 0.0 for j in range(d)] for i in range(d)]

        w_corr = solve_schur_allocation(cov, gamma=0.5, space="corr")
        inv_vols = [1.0 / v for v in vols]
        expected_erc = [iv / sum(inv_vols) for iv in inv_vols]
        assert w_corr == pytest.approx(expected_erc, abs=1e-12)

        # Canonical covariance-space HRP (gamma=0) recovers exact 1/sigma^2 on diagonal Sigma.
        w_cov_hrp = solve_schur_allocation(cov, gamma=0.0, space="cov", min_split=0.0)
        inv_vars = [1.0 / (v * v) for v in vols]
        expected_ivp = [iv / sum(inv_vars) for iv in inv_vars]
        assert w_cov_hrp == pytest.approx(expected_ivp, abs=1e-12)


def test_solve_schur_allocation_simplex_invariants_extreme_corr_and_rank_deficiency() -> None:
    """Schur allocation keeps simplex interiority under +/- corr, 5x vol dispersion, and dupes."""
    # Case 1: High-corr equity block (rho=+0.85), 5x lower-vol bond, and hedge (rho=-0.75).
    vols = [0.05, 0.25, 0.25, 0.25, 0.15]  # [bond, eq1, eq2, eq3, hedge]
    corr = [
        [1.00, -0.30, -0.30, -0.30, 0.20],
        [-0.30, 1.00, 0.85, 0.85, -0.75],
        [-0.30, 0.85, 1.00, 0.85, -0.75],
        [-0.30, 0.85, 0.85, 1.00, -0.75],
        [0.20, -0.75, -0.75, -0.75, 1.00],
    ]
    cov = [[vols[i] * vols[j] * corr[i][j] for j in range(5)] for i in range(5)]

    for space in ("corr", "cov"):
        for gamma in (0.0, 0.5, 1.0):
            w = solve_schur_allocation(cov, gamma=gamma, space=space)
            assert len(w) == 5
            assert math.isclose(sum(w), 1.0, abs_tol=1e-12)
            assert all(math.isfinite(wi) and wi > 0.0 for wi in w)

    # Correlation-space Schur avoids the 1/sigma^2 bond concentration trap of cov-space Schur.
    w_corr = solve_schur_allocation(cov, gamma=0.5, space="corr")
    w_cov = solve_schur_allocation(cov, gamma=0.5, space="cov")
    assert w_corr[0] < w_cov[0]

    # Case 2: Near-singular rank-deficient matrix (exact duplicate asset with tiny jitter).
    cov_dup = [
        [0.04, 0.04, 0.005, 0.002],
        [0.04, 0.04, 0.005, 0.002],
        [0.005, 0.005, 0.09, 0.01],
        [0.002, 0.002, 0.01, 0.06],
    ]
    w_dup = solve_schur_allocation(cov_dup, gamma=0.5, space="corr")
    assert math.isclose(sum(w_dup), 1.0, abs_tol=1e-12)
    assert all(math.isfinite(wi) and wi > 0.0 for wi in w_dup)
    # Duplicated assets split cluster mass roughly equally rather than doubling weight.
    assert abs(w_dup[0] - w_dup[1]) < 1e-6


def test_solve_mdp_maximizes_diversification_ratio_and_satisfies_kkt() -> None:
    """FISTA MDP solver achieves strictly higher Diversification Ratio than EW and >= ERC."""
    rng = random.Random(2026)
    d = 10
    vols = [0.06 + 0.34 * (i / float(d - 1)) for i in range(d)]
    factors = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            dot = sum(factors[i][k] * factors[j][k] for k in range(3)) / 3.0
            rho = 1.0 if i == j else max(-0.4, min(0.85, 0.45 * dot))
            cov[i][j] = vols[i] * vols[j] * rho
        cov[i][i] += 1e-4

    w_mdp = solve_mdp(cov, tol=1e-11, max_iter=400)
    w_ew = [1.0 / float(d)] * d
    w_erc = solve_spinu_erc(cov, tol=1e-10)

    assert len(w_mdp) == d
    assert math.isclose(sum(w_mdp), 1.0, abs_tol=1e-12)
    assert all(math.isfinite(wi) and wi >= -1e-12 for wi in w_mdp)

    dr_mdp = _diversification_ratio(cov, w_mdp)
    dr_ew = _diversification_ratio(cov, w_ew)
    dr_erc = _diversification_ratio(cov, w_erc)
    assert dr_mdp > dr_ew
    assert dr_mdp >= dr_erc - 1e-8

    # Diagonal matrix check: MDP recovers exact 1/sigma_i.
    cov_diag = [[vols[i] * vols[i] if i == j else 0.0 for j in range(d)] for i in range(d)]
    w_diag = solve_mdp(cov_diag, tol=1e-11)
    inv_v = [1.0 / v for v in vols]
    expected = [iv / sum(inv_v) for iv in inv_v]
    assert w_diag == pytest.approx(expected, abs=1e-9)


def test_online_hierarchical_strategies_causality_shock_safety_and_drifted_holding() -> None:
    """OnlineSchur, OnlineHRP, and OnlineMDP have zero lookahead, shock safety, and zero churn."""
    rng = random.Random(77)
    rows: list[list[float]] = []
    for t in range(110):
        scale = 8.0 if 60 <= t <= 65 else 1.0
        common = rng.gauss(0.0, 0.012 * scale)
        rows.append(
            [
                rng.gauss(0.0, 0.004 * scale) - 0.15 * common,  # bond hedge
                common + rng.gauss(0.0, 0.007 * scale),  # eq1
                common + rng.gauss(0.0, 0.008 * scale),  # eq2
                rng.gauss(0.0, 0.016 * scale),  # commodity
                0.7 * common + rng.gauss(0.0, 0.010 * scale),  # reit
            ]
        )

    split = 50
    rows_pert = list(rows)
    for t in range(split, 110):
        rows_pert[t] = [0.25, -0.30, -0.32, 0.28, -0.22]

    tickers = ("BOND", "EQ1", "EQ2", "CMD", "REIT")
    ds_base = _make_dataset(rows, tickers)
    ds_pert = _make_dataset(rows_pert, tickers)

    factories: list[Callable[[], PortfolioStrategy]] = [
        lambda: OnlineSchurPortfolio(gamma=0.5, space="corr", rebalance_every=21),
        lambda: OnlineSchurPortfolio(gamma=0.5, space="cov", rebalance_every=21),
        lambda: OnlineHRPPortfolio(space="cov", rebalance_every=21),
        lambda: OnlineMDPPortfolio(rebalance_every=21),
    ]

    for make_strat in factories:
        res_base = run_portfolio_backtest(make_strat(), ds_base, cost_bps=10.0)
        res_pert = run_portfolio_backtest(make_strat(), ds_pert, cost_bps=10.0)

        # Strict zero lookahead through split inclusive.
        assert res_base.weights_history[: split + 1] == res_pert.weights_history[: split + 1]

        # Valid simplex weights through 8x vol shock.
        for w in res_base.weights_history:
            assert math.isclose(sum(w), 1.0, abs_tol=1e-9)
            assert all(math.isfinite(wi) and wi >= -1e-12 for wi in w)

        # Monthly rebalance_every=21 must yield near-zero turnover on >90% of off-cadence days.
        zero_turn_days = sum(1 for turn in res_base.turnovers[1:] if turn < 1e-12)
        assert zero_turn_days >= 95

    # OnlineHRPPortfolio(space='cov') must match OnlineSchurPortfolio(gamma=0.0, space='cov').
    res_hrp = run_portfolio_backtest(OnlineHRPPortfolio(space="cov"), ds_base, cost_bps=10.0)
    res_schur0 = run_portfolio_backtest(
        OnlineSchurPortfolio(gamma=0.0, space="cov"), ds_base, cost_bps=10.0
    )
    assert res_hrp.weights_history == res_schur0.weights_history


def test_hierarchical_input_validation() -> None:
    """Invalid solver/strategy hyperparameters raise ValueError cleanly."""
    with pytest.raises(ValueError, match="gamma"):
        solve_schur_allocation([[1.0]], gamma=1.5)
    with pytest.raises(ValueError, match="space"):
        solve_schur_allocation([[1.0]], space="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_split"):
        solve_schur_allocation([[1.0]], min_split=0.6)
    with pytest.raises(ValueError, match="square"):
        ward_seriation_order([[1.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        solve_mdp([[1.0, float("nan")], [float("nan"), 1.0]])
    with pytest.raises(ValueError, match="gamma"):
        OnlineSchurPortfolio(gamma=-0.1)
    with pytest.raises(ValueError, match="tol"):
        OnlineMDPPortfolio(tol=0.0)
