"""Tests for composable turnover regularization and adaptive conformal risk overlays."""

from __future__ import annotations

import math

import pytest

from src.data.synthetic import generate_regime_stress_dataset
from src.model.overlays import (
    TurnoverRegularizedPortfolio,
    project_l1_euclidean_no_trade,
    project_l1_kl_no_trade,
)
from src.model.portfolio_oco import FTRLPredictorPortfolio
from src.reporting.metrics import run_portfolio_backtest


def test_l1_euclidean_no_trade_band_kkt_and_invariance() -> None:
    anchor = [0.50, 0.30, 0.20]
    # Small perturbation strictly inside no-trade band (all |u_i - d_i| <= lambda) -> zero trade.
    target_small = [0.51, 0.29, 0.20]
    w_hold = project_l1_euclidean_no_trade(target_small, anchor, penalty=0.02, total=1.0)
    assert w_hold == pytest.approx(anchor, abs=1e-12)

    # Larger shift: verify exact KKT optimality on active coordinates.
    target_big = [0.80, 0.15, 0.05]
    lam = 0.05
    w = project_l1_euclidean_no_trade(target_big, anchor, penalty=lam, total=1.0)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi >= -1e-15 for wi in w)

    # Infer common multiplier nu from strictly moved positive coordinates.
    nus: list[float] = []
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if wi > 1e-12:
            if wi > di + 1e-10:
                nus.append(-(wi - ui + lam))
            elif wi < di - 1e-10:
                nus.append(-(wi - ui - lam))
    assert nus, "Expected at least one moved coordinate"
    nu = sum(nus) / float(len(nus))
    for val in nus:
        assert val == pytest.approx(nu, abs=1e-10)
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if abs(wi - di) <= 1e-10 and wi > 1e-12:
            assert abs(wi - ui + nu) <= lam + 1e-10


def test_l1_kl_no_trade_band_kkt_and_zero_trade() -> None:
    anchor = [0.40, 0.35, 0.25]
    # Multiplicative move within exp(+-lambda) holds anchor exactly.
    lam = 0.15
    target_small = [0.42, 0.34, 0.24]
    w_hold = project_l1_kl_no_trade(target_small, anchor, penalty=lam, total=1.0)
    assert w_hold == pytest.approx(anchor, abs=1e-12)

    # Larger shift: verify exact KL + L1 KKT conditions.
    target_big = [0.75, 0.15, 0.10]
    w = project_l1_kl_no_trade(target_big, anchor, penalty=lam, total=1.0)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(wi > 0.0 for wi in w)

    nus: list[float] = []
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if wi > di + 1e-10:
            nus.append(-math.log(wi / ui) - lam)
        elif wi < di - 1e-10:
            nus.append(-math.log(wi / ui) + lam)
    assert nus
    nu = sum(nus) / float(len(nus))
    for val in nus:
        assert val == pytest.approx(nu, abs=1e-10)
    for wi, ui, di in zip(w, target_big, anchor, strict=True):
        if abs(wi - di) <= 1e-10:
            assert abs(math.log(wi / ui) + nu) <= lam + 1e-10


def test_turnover_regularized_portfolio_cuts_predictor_churn() -> None:
    ds = generate_regime_stress_dataset(seed=7, n_assets=5)
    raw = FTRLPredictorPortfolio(
        reg_func="FTRL_PROXIMAL",
        loss="huber",
        alpha=0.1,
        beta=1.0,
        l1=0.005,
        l2=0.5,
        temperature=12.0,
    )
    reg_kl = TurnoverRegularizedPortfolio(
        FTRLPredictorPortfolio(
            reg_func="FTRL_PROXIMAL",
            loss="huber",
            alpha=0.1,
            beta=1.0,
            l1=0.005,
            l2=0.5,
            temperature=12.0,
        ),
        turnover_penalty=0.08,
        mode="l1_kl",
    )
    reg_l2 = TurnoverRegularizedPortfolio(
        FTRLPredictorPortfolio(
            reg_func="FTRL_PROXIMAL",
            loss="huber",
            alpha=0.1,
            beta=1.0,
            l1=0.005,
            l2=0.5,
            temperature=12.0,
        ),
        turnover_penalty=0.02,
        mode="l1_l2",
    )
    res_raw = run_portfolio_backtest(raw, ds, cost_bps=25.0)
    res_kl = run_portfolio_backtest(reg_kl, ds, cost_bps=25.0)
    res_l2 = run_portfolio_backtest(reg_l2, ds, cost_bps=25.0)

    mean_turn_raw = sum(res_raw.turnovers) / float(len(res_raw.turnovers))
    mean_turn_kl = sum(res_kl.turnovers) / float(len(res_kl.turnovers))
    mean_turn_l2 = sum(res_l2.turnovers) / float(len(res_l2.turnovers))

    assert mean_turn_kl < 0.6 * mean_turn_raw
    assert mean_turn_l2 < 0.6 * mean_turn_raw
    # Strict causality: perturbing future returns must not alter weights at or before t0.
    t0 = 25
    pert_rows = list(ds.return_matrix)
    for t in range(t0, len(pert_rows)):
        pert_rows[t] = (-0.25, 0.30, -0.15, 0.10, 0.02)
    from dataclasses import replace

    ds_pert = replace(ds, return_matrix=tuple(pert_rows))
    res_kl_pert = run_portfolio_backtest(reg_kl, ds_pert, cost_bps=25.0)
    assert res_kl.weights_history[: t0 + 1] == res_kl_pert.weights_history[: t0 + 1]
