"""Tests for single-pass Selection-Cutoff Embargo Walk-Forward CV and CLI integration."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence

import pytest

from src.cli import main as cli_main
from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import (
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    PortfolioStrategy,
    SimplexFTRLPortfolio,
)
from src.model.signals import OnlineTSMOMPortfolio
from src.reporting.metrics import CostModel, run_portfolio_backtest
from src.reporting.walk_forward import (
    evaluate_strategies_walk_forward,
    format_walk_forward_report,
    resolve_default_walk_forward_schedule,
    run_embargoed_walk_forward,
)


class _ConstantWeightStrategy:
    """Deterministic strategy holding a fixed unlevered weight vector every day."""

    def __init__(self, weights: Sequence[float], name: str) -> None:
        self._weights = tuple(float(w) for w in weights)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def reset(self, n_assets: int) -> None:
        if len(self._weights) != n_assets:
            raise ValueError(f"Expected {n_assets} weights, got {len(self._weights)}.")

    def select_weights(self) -> list[float]:
        return list(self._weights)

    def update(self, asset_returns: Sequence[float]) -> None:
        _ = asset_returns


def _make_dataset(
    rows: Sequence[tuple[float, ...]],
    *,
    tickers: tuple[str, ...] | None = None,
    rf_daily: Sequence[float] | None = None,
) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(rows[0])
    names = tickers or tuple(f"A{i}" for i in range(n_assets))
    price_dates = tuple(
        f"{2007 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    prices: dict[str, list[float]] = {tk: [100.0] for tk in names}
    for row in rows:
        for j, tk in enumerate(names):
            prices[tk].append(prices[tk][-1] * (1.0 + float(row[j])))
    return AlignedStockDataset(
        tickers=names,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={tk: tuple(vals) for tk, vals in prices.items()},
        returns={tk: tuple(float(r[j]) for r in rows) for j, tk in enumerate(names)},
        return_matrix=tuple(tuple(float(x) for x in row) for row in rows),
        uses_adjusted_close={tk: True for tk in names},
        anomalies=(),
        risk_free_returns=tuple(float(x) for x in rf_daily) if rf_daily is not None else None,
    )


def test_walk_forward_validation_and_short_horizon_guard() -> None:
    """Short histories and invalid walk-forward arguments raise clear ValueErrors."""
    assert resolve_default_walk_forward_schedule(5012) == (504, 252, 21)
    assert resolve_default_walk_forward_schedule(949) == (252, 126, 21)

    rng = random.Random(11)
    rows = [(rng.gauss(0.0005, 0.01), rng.gauss(0.0002, 0.01)) for _ in range(180)]
    ds = _make_dataset(rows, tickers=("X", "Y"))
    res_a = run_portfolio_backtest(_ConstantWeightStrategy((1.0, 0.0), "a"), ds)
    res_b = run_portfolio_backtest(_ConstantWeightStrategy((0.0, 1.0), "b"), ds)

    # Minimum horizon guard: 100 + 20 + 2 * 50 = 220 > 180.
    with pytest.raises(ValueError, match="Insufficient history"):
        run_embargoed_walk_forward(
            ds,
            {"a": res_a, "b": res_b},
            min_train_days=100,
            test_days=50,
            embargo_days=20,
        )

    with pytest.raises(ValueError, match=">= 2 candidate"):
        run_embargoed_walk_forward(ds, {"a": res_a}, min_train_days=60, test_days=40)

    with pytest.raises(ValueError, match="selection_metric"):
        run_embargoed_walk_forward(
            ds,
            {"a": res_a, "b": res_b},
            min_train_days=60,
            test_days=40,
            embargo_days=10,
            selection_metric="invalid",  # type: ignore[arg-type]
        )


def test_walk_forward_fold_boundary_and_embargo_zero_lookahead() -> None:
    """Perturbing data inside [T_k - embargo, T) cannot change fold k selection or prior OOS."""
    rng = random.Random(77)
    n_periods = 320
    base_rows = [
        (rng.gauss(0.0006, 0.012), rng.gauss(0.0002, 0.010), rng.gauss(0.0004, 0.015))
        for _ in range(n_periods)
    ]

    # Schedule: train=80, embargo=20, test=60 -> Fold 0: [100, 160), Fold 1: [160, 220), ...
    # Fold 1 trains strictly on [0, 140) (embargo gap [140, 160)).
    fold1_train_end = 140
    fold1_test_start = 160

    # Perturb starting inside Fold 1's embargo gap [140, 320): Fold 1 winner MUST be invariant!
    pert_embargo_rows = list(base_rows)
    for t in range(fold1_train_end, n_periods):
        pert_embargo_rows[t] = (-0.08, 0.09, -0.07)

    # Perturb starting at Fold 1 test boundary [160, 320): ALL stitched OOS before 160 invariant!
    pert_oos_rows = list(base_rows)
    for t in range(fold1_test_start, n_periods):
        pert_oos_rows[t] = (0.09, -0.09, 0.08)

    ds_base = _make_dataset(base_rows, tickers=("A", "B", "C"))
    ds_pert_emb = _make_dataset(pert_embargo_rows, tickers=("A", "B", "C"))
    ds_pert_oos = _make_dataset(pert_oos_rows, tickers=("A", "B", "C"))

    def _strategies() -> list[object]:
        return [
            EqualWeightPortfolio(name="equal_weight"),
            ExponentiatedGradientPortfolio(eta=0.5, name="eg"),
            SimplexFTRLPortfolio(regularizer="entropic", eta=0.5, name="ftrl_ent"),
            OnlineTSMOMPortfolio(min_obs=21, rebalance_every=5, name="tsmom"),
        ]

    wf_base = evaluate_strategies_walk_forward(
        ds_base,
        _strategies(),  # type: ignore[arg-type]
        min_train_days=80,
        test_days=60,
        embargo_days=20,
        selection_metric="sharpe",
        cost_bps=10.0,
    )
    wf_pert_emb = evaluate_strategies_walk_forward(
        ds_pert_emb,
        _strategies(),  # type: ignore[arg-type]
        min_train_days=80,
        test_days=60,
        embargo_days=20,
        selection_metric="sharpe",
        cost_bps=10.0,
    )
    wf_pert_oos = evaluate_strategies_walk_forward(
        ds_pert_oos,
        _strategies(),  # type: ignore[arg-type]
        min_train_days=80,
        test_days=60,
        embargo_days=20,
        selection_metric="sharpe",
        cost_bps=10.0,
    )

    assert wf_base.n_folds >= 3
    # Fold 1 selection cannot see data inside its own embargo gap [140, 160) or future [160, 320).
    assert wf_base.folds[0].selected_strategies == wf_pert_emb.folds[0].selected_strategies
    assert wf_base.folds[1].selected_strategies == wf_pert_emb.folds[1].selected_strategies
    assert wf_base.folds[1].is_score == pytest.approx(wf_pert_emb.folds[1].is_score, abs=1e-12)

    # All stitched weights & net returns strictly before Fold 1 (rel index 0..60) are bit-for-bit
    # identical when perturbing t >= 160.
    rel_cut = fold1_test_start - wf_base.folds[0].test_start
    assert (
        wf_base.stitched_result.weights_history[:rel_cut]
        == wf_pert_oos.stitched_result.weights_history[:rel_cut]
    )
    assert (
        wf_base.stitched_result.net_returns[:rel_cut]
        == wf_pert_oos.stitched_result.net_returns[:rel_cut]
    )


def test_walk_forward_hand_verified_fold_switch_turnover_and_cost() -> None:
    """Fold switch pays exact 0.5 * ||w_new - w_old_drifted||_1 * cost_rate; 0-switch drag == 0."""
    # Construct 200 days, rolling window train=50, embargo=10, test=50:
    #   Fold 0: train=[0, 50),   test=[60, 110)  -> Asset A clearly dominates in [0, 50)
    #   Fold 1: train=[50, 100), test=[110, 160) -> Asset B clearly dominates in [50, 100)
    #   Fold 2: train=[100,150), test=[160, 200) -> Asset B continues dominating in [100, 150)
    rows: list[tuple[float, float]] = []
    for t in range(200):
        if t < 50:
            rows.append((0.004, -0.001))
        else:
            rows.append((-0.001, 0.004))

    ds = _make_dataset(rows, tickers=("A", "B"))
    cost_bps = 50.0
    cost_rate = cost_bps / 10_000.0  # 0.005

    strat_a = _ConstantWeightStrategy((1.0, 0.0), "only_a")
    strat_b = _ConstantWeightStrategy((0.0, 1.0), "only_b")
    res_a = run_portfolio_backtest(strat_a, ds, cost_bps=cost_bps)
    res_b = run_portfolio_backtest(strat_b, ds, cost_bps=cost_bps)

    wf = run_embargoed_walk_forward(
        ds,
        {"only_a": res_a, "only_b": res_b},
        dataset_name="switch_check",
        min_train_days=50,
        test_days=50,
        embargo_days=10,
        selection_metric="return",
        window_mode="rolling",
        cost_bps=cost_bps,
    )

    assert wf.n_folds == 3
    assert wf.folds[0].selected_strategies == ("only_a",)
    assert wf.folds[1].selected_strategies == ("only_b",)
    assert wf.folds[2].selected_strategies == ("only_b",)

    assert wf.n_switches == 1
    assert wf.folds[0].switched_from_prev is False
    assert wf.folds[1].switched_from_prev is True
    assert wf.folds[2].switched_from_prev is False

    # Exact hand-verified switch from [1, 0] -> [0, 1] at t = 110 (rel idx = 50):
    #   turnover = 0.5 * (|0 - 1| + |1 - 0|) = 1.0, tx_cost = 1.0 * 0.005 = 0.005 (50 bps).
    assert wf.folds[1].boundary_turnover == pytest.approx(1.0, abs=1e-12)
    assert wf.folds[1].boundary_switch_cost == pytest.approx(cost_rate, abs=1e-12)
    assert wf.total_switch_turnover == pytest.approx(1.0, abs=1e-12)
    assert wf.total_switch_cost_bps == pytest.approx(50.0, abs=1e-12)

    rel_switch = 110 - 60
    expected_net_on_switch = (1.0 + rows[110][1]) * (1.0 - cost_rate) - 1.0
    assert wf.stitched_result.net_returns[rel_switch] == pytest.approx(
        expected_net_on_switch, abs=1e-12
    )
    assert wf.switching_cost_drag > 0.0
    assert wf.oos_metrics.e_value_vs_ew is not None and wf.oos_metrics.e_value_vs_ew > 0.0

    # Zero-switch sanity check: when only_b wins every fold, switching_cost_drag == 0.0 exactly.
    rows_const = [(-0.001, 0.004) for _ in range(200)]
    ds_const = _make_dataset(rows_const, tickers=("A", "B"))
    wf_noswitch = evaluate_strategies_walk_forward(
        ds_const,
        [
            EqualWeightPortfolio(name="equal_weight"),
            _ConstantWeightStrategy((1.0, 0.0), "only_a"),
            _ConstantWeightStrategy((0.0, 1.0), "only_b"),
        ],
        min_train_days=50,
        test_days=50,
        embargo_days=10,
        selection_metric="return",
        cost_bps=50.0,
    )
    assert wf_noswitch.n_switches == 0
    assert wf_noswitch.total_switch_cost_bps == 0.0
    assert abs(wf_noswitch.switching_cost_drag) < 1e-12


def test_walk_forward_metrics_top_m_and_nonlinear_cost_model() -> None:
    """Calmar, top-m blending, and nonlinear CostModel all work consistently."""
    rng = random.Random(2026)
    rows = [
        (rng.gauss(0.0007, 0.010), rng.gauss(0.0005, 0.007), rng.gauss(0.0002, 0.015))
        for _ in range(260)
    ]
    ds = _make_dataset(rows, tickers=("A", "B", "C"), rf_daily=[0.0001] * 260)

    strats: list[PortfolioStrategy] = [
        EqualWeightPortfolio(name="equal_weight"),
        _ConstantWeightStrategy((0.8, 0.2, 0.0), "s1"),
        _ConstantWeightStrategy((0.1, 0.8, 0.1), "s2"),
        _ConstantWeightStrategy((0.0, 0.2, 0.8), "s3"),
    ]
    wf_lin = evaluate_strategies_walk_forward(
        ds,
        strats,
        min_train_days=80,
        test_days=60,
        embargo_days=15,
        selection_metric="calmar",
        top_m=2,
        cost_bps=10.0,
    )
    wf_nonlin = evaluate_strategies_walk_forward(
        ds,
        strats,
        min_train_days=80,
        test_days=60,
        embargo_days=15,
        selection_metric="calmar",
        top_m=2,
        cost_model=CostModel(
            linear_bps=10.0,
            half_spread_vol_mult=0.5,
            impact_vol_mult=1.0,
            aum_to_adv=0.05,
        ),
    )

    assert wf_lin.top_m == 2
    assert all(len(f.selected_strategies) == 2 for f in wf_lin.folds)
    assert wf_nonlin.oos_metrics.cumulative_return <= wf_lin.oos_metrics.cumulative_return + 1e-12
    rendered = format_walk_forward_report(wf_lin)
    assert "Embargoed Walk-Forward CV" in rendered
    assert "Stitched OOS" in rendered


def test_walk_forward_cli_integration_and_short_skip(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --walk-forward-report embeds JSON summary, prints table, and handles short skips."""
    rc = cli_main(
        [
            "--dataset",
            "big",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--mc-trials",
            "20",
            "--walk-forward-report",
            "--wf-metric",
            "sharpe",
            "--no-write",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    wf = payload["datasets"]["big"]["walk_forward_report"]
    assert wf["n_folds"] >= 4
    assert wf["embargo_days"] == 21
    assert wf["selection_metric"] == "sharpe"
    assert math.isfinite(wf["oos_metrics"]["sharpe_ratio"])
    assert math.isfinite(wf["ew_oos_metrics"]["sharpe_ratio"])
    assert len(wf["folds"]) == wf["n_folds"]

    # Short max-entries gracefully records skipped_reason without crashing CLI.
    rc_short = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--max-entries",
            "120",
            "--mc-trials",
            "10",
            "--walk-forward-report",
            "--no-write",
        ]
    )
    assert rc_short == 0
    stdout_text = capsys.readouterr().out
    assert "Embargoed Walk-Forward CV (increasing): skipped" in stdout_text


def test_walk_forward_runtime_under_5s_on_5012_days() -> None:
    """Single-pass embargoed walk-forward CV runs well under 5s on 5,012d x 9 assets."""
    rng = random.Random(9001)
    tickers = ("A", "B", "C", "D", "E", "F", "G", "H", "I")
    rows = [tuple(rng.gauss(0.0003, 0.011) for _ in range(9)) for _ in range(5012)]
    ds = _make_dataset(rows, tickers=tickers, rf_daily=[0.0001] * 5012)

    strategies: list[PortfolioStrategy] = [
        EqualWeightPortfolio(name="equal_weight"),
        ExponentiatedGradientPortfolio(eta=0.5, name="eg_05"),
        ExponentiatedGradientPortfolio(eta=0.2, name="eg_02"),
        SimplexFTRLPortfolio(regularizer="entropic", eta=0.5, name="ftrl_ent"),
        SimplexFTRLPortfolio(regularizer="euclidean", eta=0.5, name="ftrl_euc"),
        OnlineTSMOMPortfolio(min_obs=21, rebalance_every=5, name="tsmom"),
    ]

    t0 = time.perf_counter()
    wf = evaluate_strategies_walk_forward(
        ds,
        strategies,
        dataset_name="synthetic_20y",
        min_train_days=504,
        test_days=252,
        embargo_days=21,
        selection_metric="sharpe",
        cost_bps=10.0,
    )
    elapsed = time.perf_counter() - t0
    assert wf.n_folds == 18
    assert wf.n_oos_periods == 5012 - (504 + 21)
    assert elapsed < 5.0
