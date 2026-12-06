"""Tests for PR 2: Multi-Scale Discounted LB-FTRL (dynamic_lb_ftrl) & Spinu ERC (online_erc)."""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Sequence

from src.data.json_functions import AlignedStockDataset
from src.model.modern_ops import (
    AdaHedgeMetaPortfolio,
    CompositeCostLBFTRLPortfolio,
    MultiScaleDiscountedLBFTRLPortfolio,
    _matvec,
)
from src.model.portfolio_oco import EqualWeightPortfolio, ExponentiatedGradientPortfolio
from src.model.risk_parity import (
    InverseVolatilityPortfolio,
    OnlineERCPortfolio,
    solve_spinu_erc,
)
from src.reporting.main_report import build_default_strategies
from src.reporting.metrics import run_portfolio_backtest


def _make_dataset(
    rows: Sequence[Sequence[float]],
    tickers: Sequence[str] | None = None,
) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(rows[0])
    syms = tuple(tickers) if tickers is not None else tuple(f"A{i}" for i in range(n_assets))
    price_dates = tuple(
        f"2021-{(idx // 28) + 1:02d}-{(idx % 28) + 1:02d}" for idx in range(n_periods + 1)
    )
    dates = price_dates[1:]

    prices: dict[str, tuple[float, ...]] = {}
    returns: dict[str, tuple[float, ...]] = {}
    for a_idx, sym in enumerate(syms):
        r_seq = tuple(float(row[a_idx]) for row in rows)
        p_list = [100.0]
        for r in r_seq:
            p_list.append(p_list[-1] * max(1e-6, 1.0 + r))
        prices[sym] = tuple(p_list)
        returns[sym] = r_seq

    return AlignedStockDataset(
        tickers=syms,
        price_dates=price_dates,
        dates=dates,
        prices=prices,
        returns=returns,
        return_matrix=tuple(tuple(float(v) for v in row) for row in rows),
        anomalies=(),
        uses_adjusted_close={sym: True for sym in syms},
    )


# ---------------------------------------------------------------------------
# Issue #32: Discounted CompositeCostLBFTRL, AdaHedge delta_decay, dynamic_lb_ftrl
# ---------------------------------------------------------------------------


def test_composite_lb_ftrl_discount_gamma_1_matches_v3_bit_for_bit() -> None:
    """discount_gamma=1.0 must reproduce exact undiscounted behavior."""
    rng = random.Random(7)
    rows = [[rng.gauss(0.0005, 0.015) for _ in range(5)] for _ in range(120)]
    ds = _make_dataset(rows)

    res_default = run_portfolio_backtest(
        CompositeCostLBFTRLPortfolio(eta=1.5, cost_bps_hint=10.0), ds, cost_bps=10.0
    )
    res_explicit = run_portfolio_backtest(
        CompositeCostLBFTRLPortfolio(eta=1.5, cost_bps_hint=10.0, discount_gamma=1.0),
        ds,
        cost_bps=10.0,
    )
    assert res_default == res_explicit


def test_fast_discounted_experts_escape_l1_deadband_at_10_and_25_bps() -> None:
    """Horizon-normalized discounted experts must stay non-degenerate vs 1/N under costs."""
    rng = random.Random(19)
    # 200 days with clear asset leadership so discounted experts must tilt away from 1/N.
    rows: list[list[float]] = []
    for _ in range(200):
        rows.append(
            [
                0.0035 + rng.gauss(0.0, 0.010),
                0.0002 + rng.gauss(0.0, 0.010),
                -0.0020 + rng.gauss(0.0, 0.010),
                0.0010 + rng.gauss(0.0, 0.010),
            ]
        )
    ds = _make_dataset(rows)
    ew = 1.0 / 4.0

    for bps in (10.0, 25.0):
        for hl in (63.0, 189.0, 504.0):
            gamma = 0.5 ** (1.0 / hl)
            strat = CompositeCostLBFTRLPortfolio(
                eta=1.5, cost_bps_hint=bps, discount_gamma=gamma, ref_horizon=252.0
            )
            res = run_portfolio_backtest(strat, ds, cost_bps=bps)
            final_l1 = sum(abs(w - ew) for w in res.weights_history[-1])
            assert final_l1 > 0.10, (
                f"Expert hl={hl} froze near 1/N at {bps} bps (final L1={final_l1:.4f})"
            )


def test_dynamic_lb_ftrl_outperforms_undiscounted_on_regime_flip() -> None:
    """On a sharp multi-year regime flip, dynamic_lb_ftrl adapts faster than undiscounted."""
    rows: list[tuple[float, float, float]] = []
    # Regime 1 (400 days): Asset 0 dominates strongly, Asset 1 lags.
    for t in range(400):
        noise = 0.003 if t % 2 == 0 else -0.003
        rows.append((0.0035 + noise, -0.0010 - noise, 0.0005))
    # Regime 2 (400 days): Winners invert sharply — Asset 1 dominates, Asset 0 crashes.
    for t in range(400):
        noise = 0.003 if t % 2 == 0 else -0.003
        rows.append((-0.0025 - noise, 0.0040 + noise, 0.0005))

    ds = _make_dataset(rows, tickers=("TECH", "ENERGY", "CASH_LIKE"))
    res_undisc = run_portfolio_backtest(
        CompositeCostLBFTRLPortfolio(eta=1.5, cost_bps_hint=10.0), ds, cost_bps=10.0
    )
    res_dyn = run_portfolio_backtest(
        MultiScaleDiscountedLBFTRLPortfolio(eta=1.5, cost_bps_hint=10.0), ds, cost_bps=10.0
    )

    assert res_dyn.cumulative_net_returns[-1] > res_undisc.cumulative_net_returns[-1]
    # Strict simplex interiority and finite weights throughout.
    assert all(abs(sum(w) - 1.0) < 1e-9 and min(w) > 0.0 for w in res_dyn.weights_history)


def test_adahedge_delta_decay_and_dynamic_lb_ftrl_causality() -> None:
    """AdaHedge delta_decay keeps delta bounded and dynamic_lb_ftrl has zero lookahead."""
    rng = random.Random(101)
    rows = [[rng.gauss(0.0004, 0.014) for _ in range(4)] for _ in range(120)]
    split = 60
    rows_pert = list(rows)
    for t in range(split, 120):
        rows_pert[t] = [-0.20, 0.25, -0.15, 0.18]

    ds_base = _make_dataset(rows)
    ds_pert = _make_dataset(rows_pert)

    # Verify delta_decay keeps _delta strictly smaller than undiscounted after shocks.
    meta_undisc = AdaHedgeMetaPortfolio(
        [EqualWeightPortfolio(), ExponentiatedGradientPortfolio(eta=0.5)],
        share_alpha=0.01,
        delta_decay=1.0,
    )
    meta_decay = AdaHedgeMetaPortfolio(
        [EqualWeightPortfolio(), ExponentiatedGradientPortfolio(eta=0.5)],
        share_alpha=0.01,
        delta_decay=0.98,
    )
    run_portfolio_backtest(meta_undisc, ds_base, cost_bps=10.0)
    run_portfolio_backtest(meta_decay, ds_base, cost_bps=10.0)
    assert meta_decay._delta < meta_undisc._delta

    # Verify strict causality for both bayes and adahedge aggregation modes.
    for agg in ("bayes", "adahedge"):
        r_base = run_portfolio_backtest(
            MultiScaleDiscountedLBFTRLPortfolio(cost_bps_hint=10.0, aggregation=agg),
            ds_base,
            cost_bps=10.0,
        )
        r_pert = run_portfolio_backtest(
            MultiScaleDiscountedLBFTRLPortfolio(cost_bps_hint=10.0, aggregation=agg),
            ds_pert,
            cost_bps=10.0,
        )
        assert r_base.weights_history[: split + 1] == r_pert.weights_history[: split + 1]


# ---------------------------------------------------------------------------
# Issue #33: Spinu (2013) ERC solver, OnlineERCPortfolio, InverseVolatilityPortfolio
# ---------------------------------------------------------------------------


def test_solve_spinu_erc_exact_kkt_risk_contributions() -> None:
    """Spinu Newton solver achieves exact equal risk contributions (< 1e-8) on d=15 SPD matrices."""
    rng = random.Random(2026)
    d = 15
    # Generate a correlated, heterogeneous-vol SPD covariance matrix (vols from 5% to 45%).
    vols = [0.05 + 0.40 * (i / float(d - 1)) for i in range(d)]
    factors = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            dot = sum(factors[i][k] * factors[j][k] for k in range(4)) / 4.0
            corr = 1.0 if i == j else max(-0.5, min(0.85, 0.35 * dot))
            cov[i][j] = vols[i] * vols[j] * corr
        cov[i][i] += 1e-4

    w = solve_spinu_erc(cov, tol=1e-11)
    assert len(w) == d
    assert math.isclose(sum(w), 1.0, abs_tol=1e-12)
    assert all(wi > 0.0 for wi in w)

    sw = _matvec(cov, w)
    port_var = sum(map(operator.mul, w, sw))
    rcs = [wi * swi / port_var for wi, swi in zip(w, sw, strict=True)]
    max_err = max(abs(rc - 1.0 / float(d)) for rc in rcs)
    assert max_err < 1e-9

    # Lowest-vol asset must receive strictly higher weight than highest-vol asset.
    assert w[0] > w[-1] * 3.0


def test_online_erc_positive_orthant_shock_safety_causality_and_zero_off_cadence_turnover() -> None:
    """OnlineERCPortfolio survives 10x vol shocks, has zero lookahead, and zero off-day turnover."""
    rng = random.Random(55)
    rows: list[list[float]] = []
    for t in range(100):
        scale = 10.0 if 55 <= t <= 60 else 1.0
        rows.append(
            [
                rng.gauss(0.0, 0.004 * scale),  # bond-like low vol
                rng.gauss(0.0, 0.015 * scale),  # equity-like
                rng.gauss(0.0, 0.025 * scale),  # commodity-like high vol
                rng.gauss(0.0, 0.012 * scale),
            ]
        )

    split = 50
    rows_pert = list(rows)
    for t in range(split, 100):
        rows_pert[t] = [-0.25, 0.30, -0.35, 0.20]

    ds_base = _make_dataset(rows, tickers=("BOND", "EQ", "CMD", "REIT"))
    ds_pert = _make_dataset(rows_pert, tickers=("BOND", "EQ", "CMD", "REIT"))

    erc = OnlineERCPortfolio(rebalance_every=10)
    res_base = run_portfolio_backtest(erc, ds_base, cost_bps=10.0)
    res_pert = run_portfolio_backtest(
        OnlineERCPortfolio(rebalance_every=10), ds_pert, cost_bps=10.0
    )

    # Zero lookahead
    assert res_base.weights_history[: split + 1] == res_pert.weights_history[: split + 1]

    # Strict simplex interiority across sudden 10x vol shock
    for w in res_base.weights_history:
        assert math.isclose(sum(w), 1.0, abs_tol=1e-9)
        assert all(math.isfinite(wi) and wi > 0.0 for wi in w)

    # Low-vol bond asset should get the largest allocation once covariance warms up.
    assert res_base.weights_history[45][0] > res_base.weights_history[45][2] * 2.0

    # Off-rebalance days must have ~0 turnover due to true drifted holding.
    zero_turn_days = sum(1 for turn in res_base.turnovers[1:] if turn < 1e-12)
    assert zero_turn_days >= 80

    # InverseVolatilityPortfolio matches OnlineERCPortfolio(shrinkage=1.0)
    res_iv = run_portfolio_backtest(InverseVolatilityPortfolio(), ds_base, cost_bps=10.0)
    res_erc_diag = run_portfolio_backtest(
        OnlineERCPortfolio(shrinkage=1.0, min_obs=5, min_vol_obs=5), ds_base, cost_bps=10.0
    )
    assert res_iv.weights_history == res_erc_diag.weights_history


def test_default_strategy_suite_hard_capped_at_31() -> None:
    """build_default_strategies(suite='all') must remain hard-capped at 31 strategies in v7."""
    strats = build_default_strategies(seed=42, cost_bps=10.0, suite="all")
    keys = [k for k, _ in strats]
    assert len(keys) == 31
    assert "dynamic_lb_ftrl" in keys
    assert "online_erc" in keys
    assert "online_schur" in keys
    assert "tsmom_vol_scaled" in keys
    assert "bocpd_schur" in keys
    assert "contextual_meta" in keys
    assert "block_ram" in keys
    assert "ls_tsmom" in keys
    assert "adahedge_meta" not in keys  # Retired to library-only ablation in v7 PR 1
    assert "lb_ons" not in keys  # Retired to library-only ablation in v7 PR 2
    assert "inv_vol" not in keys  # Kept strictly as library/ablation class
    assert "online_hrp" not in keys  # Kept strictly as library/ablation class
    assert "online_mdp" not in keys  # Kept strictly as library/ablation class
