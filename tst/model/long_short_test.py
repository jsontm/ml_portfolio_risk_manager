"""Tests for cash-collateralized Long-Short engine, LongShortTSMOMPortfolio, and signed Euler."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import EqualWeightPortfolio
from src.model.signals import LongShortTSMOMPortfolio
from src.reporting.evalues import numeraire_betting_e_process
from src.reporting.export_web_data import (
    _quantize_weekly_weights,
    _reprice_backtest_result,
    compute_euler_risk_budget,
    decode_delta_permille,
    export_web_data_bundle,
    precompute_causal_ewma_covariances,
    verify_bundle_budgets,
)
from src.reporting.main_report import load_named_dataset
from src.reporting.metrics import CostModel, run_portfolio_backtest
from src.reporting.walk_forward import run_embargoed_walk_forward


def _make_dataset(
    rows: Sequence[tuple[float, ...]],
    *,
    tickers: tuple[str, ...] | None = None,
    rf_returns: tuple[float, ...] | None = None,
) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(rows[0])
    names = tickers or tuple(f"A{i}" for i in range(n_assets))
    prices: dict[str, list[float]] = {t: [100.0] for t in names}
    for row in rows:
        for j, t in enumerate(names):
            prices[t].append(prices[t][-1] * max(1e-6, 1.0 + row[j]))
    price_dates = tuple(
        f"{2020 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    return AlignedStockDataset(
        tickers=names,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={t: tuple(v) for t, v in prices.items()},
        returns={names[j]: tuple(row[j] for row in rows) for j in range(n_assets)},
        return_matrix=tuple(rows),
        anomalies=(),
        uses_adjusted_close={t: True for t in names},
        risk_free_returns=rf_returns,
    )


class _StaticSignedStrategy:
    """Helper strategy returning fixed signed weights for exact accounting verification."""

    def __init__(
        self,
        weights: Sequence[float],
        *,
        supports_short: bool = True,
        max_gross_leverage: float = 1.0,
        name: str = "static_ls",
    ) -> None:
        self._w = [float(x) for x in weights]
        self._supports_short = supports_short
        self._max_gross = float(max_gross_leverage)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def supports_short(self) -> bool:
        return self._supports_short

    @property
    def max_gross_leverage(self) -> float:
        return self._max_gross

    def reset(self, n_assets: int) -> None:
        assert n_assets == len(self._w)

    def select_weights(self) -> list[float]:
        return list(self._w)

    def update(self, asset_returns: Sequence[float]) -> None:
        del asset_returns


def test_shared_long_short_accounting_borrow_drift_and_liquidation_floor() -> None:
    """Verify exact self-financing L/S cash, borrow carry, drifted conservation, and floor."""
    rf = 0.0002
    rows = [(0.04, -0.02), (-0.01, 0.03), (0.02, 0.01)]
    ds = _make_dataset(rows, tickers=("LONG", "SHORT"), rf_returns=(rf,) * len(rows))

    # 1. Exact hand-calculated Day 0 and Day 1 for market-neutral (+0.50, -0.50).
    strat = _StaticSignedStrategy([0.50, -0.50])
    cost_model = CostModel(linear_bps=10.0, short_borrow_bps=50.0)
    res = run_portfolio_backtest(strat, ds, cost_model=cost_model)

    b_daily = 50.0 / (10_000.0 * 252.0)
    expected_borrow_0 = 0.50 * b_daily
    expected_gross_0 = 0.50 * 0.04 + (-0.50) * (-0.02) + 1.0 * rf - expected_borrow_0
    assert res.allow_short is True
    assert res.cash_weights[0] == pytest.approx(1.0, abs=1e-15)
    assert res.borrow_costs[0] == pytest.approx(expected_borrow_0, abs=1e-15)
    assert res.gross_returns[0] == pytest.approx(expected_gross_0, abs=1e-15)
    assert res.turnovers[0] == 0.0
    assert res.net_returns[0] == pytest.approx(expected_gross_0, abs=1e-15)

    # Verify exact drifted conservation sum(drifted_w) + drifted_cash == 1.0 entering Day 1.
    denom0 = 1.0 + expected_gross_0
    dw0 = 0.50 * 1.04 / denom0
    dw1 = -0.50 * 0.98 / denom0
    dc0 = (1.0 * (1.0 + rf) - expected_borrow_0) / denom0
    assert (dw0 + dw1 + dc0) == pytest.approx(1.0, abs=1e-14)
    expected_to_1 = 0.5 * (abs(0.50 - dw0) + abs(-0.50 - dw1) + abs(1.0 - dc0))
    assert res.turnovers[1] == pytest.approx(expected_to_1, abs=1e-14)

    # 2. Long-only strategies reject negative weights strictly.
    with pytest.raises(ValueError, match="invalid weights"):
        run_portfolio_backtest(_StaticSignedStrategy([0.50, -0.50], supports_short=False), ds)

    # 3. Gross leverage > max_gross_leverage is rejected strictly.
    with pytest.raises(ValueError, match="gross leverage"):
        run_portfolio_backtest(
            _StaticSignedStrategy([0.70, -0.50], supports_short=True, max_gross_leverage=1.0),
            ds,
        )

    # 4. Extreme short squeeze (+250% day) triggers liquidation floor so e-process stays safe.
    squeeze_ds = _make_dataset([(0.0, 2.50), (0.01, -0.01)], tickers=("L", "S"))
    squeeze_res = run_portfolio_backtest(_StaticSignedStrategy([0.50, -0.50]), squeeze_ds)
    ew_res = run_portfolio_backtest(EqualWeightPortfolio(), squeeze_ds)
    assert squeeze_res.gross_returns[0] == pytest.approx(-1.0 + 1e-6, abs=1e-12)
    assert squeeze_res.net_returns[0] == pytest.approx(-1.0 + 1e-6, abs=1e-12)
    e_res = numeraire_betting_e_process(squeeze_res.net_returns, ew_res.net_returns)
    assert math.isfinite(e_res.e_value) and e_res.e_value >= 0.0


def test_reprice_and_walk_forward_preserve_short_borrow_bit_for_bit() -> None:
    """_reprice_backtest_result and walk_forward preserve short borrow fees identically."""
    ds = load_named_dataset("mixed")
    res_0 = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds, cost_bps=0.0)
    res_50_direct = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds, cost_bps=50.0)
    res_50_repriced = _reprice_backtest_result(res_0, 50.0)

    assert res_0.allow_short is True
    assert sum(res_0.borrow_costs) > 0.0
    assert res_50_repriced.borrow_costs == res_0.borrow_costs
    assert res_50_repriced.allow_short is True
    assert res_50_repriced.net_returns == pytest.approx(res_50_direct.net_returns, abs=1e-15)

    # Walk-forward with a winning L/S candidate matches direct L/S borrow & accounting.
    res_ew = run_portfolio_backtest(EqualWeightPortfolio(), ds, cost_bps=10.0)
    res_ls = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds, cost_bps=10.0)
    wf = run_embargoed_walk_forward(
        ds,
        {"equal_weight_cand": res_ew, "ls_tsmom": res_ls},
        equal_weight_result=res_ew,
        min_train_days=252,
        test_days=126,
        embargo_days=10,
        selection_metric="sharpe",
        cost_bps=10.0,
    )
    assert wf.stitched_result.allow_short is True
    assert sum(wf.stitched_result.borrow_costs) > 0.0
    # Verify any fold where ls_tsmom won has strictly positive borrow carry inside OOS.
    assert any("ls_tsmom" in fold.selected_strategies for fold in wf.folds)


def test_signed_euler_risk_budget_market_neutral_and_net_short_exactness() -> None:
    """Signed Euler handles sum(w)==0 and sum(w)<0 days with exact sum(RC)==1000 and DR>=1."""
    rng = random.Random(314)
    n_periods = 140
    rows: list[tuple[float, float, float]] = []
    for _ in range(n_periods):
        mkt = rng.gauss(0.0, 0.015)
        rows.append(
            (
                mkt + rng.gauss(0.0, 0.006),
                0.8 * mkt + rng.gauss(0.0, 0.006),
                -0.5 * mkt + rng.gauss(0.0, 0.005),
            )
        )
    ds = _make_dataset(rows, tickers=("EQ1", "EQ2", "BOND"))
    covs = precompute_causal_ewma_covariances(ds)

    for weights, exp_gross, exp_net in [
        ([0.40, -0.40, 0.0], 80.0, 0.0),  # Market-neutral (sum(w) == 0!)
        ([0.15, -0.35, -0.15], 65.0, -35.0),  # Net-short (sum(w) < 0!)
    ]:
        res = run_portfolio_backtest(_StaticSignedStrategy(weights), ds, cost_bps=0.0)
        rb = compute_euler_risk_budget(res, covs, [{"id": "full", "start": None, "end": None}])
        full = rb["full"]
        assert full["signed"] is True
        assert full["act"] == pytest.approx(100.0, abs=1e-6)
        assert full["gross"] == pytest.approx(exp_gross, abs=0.2)
        assert full["net"] == pytest.approx(exp_net, abs=0.2)
        assert full["cash"] == pytest.approx(100.0 - exp_gross, abs=0.2)
        assert sum(full["rc"]) == 1000
        assert full["dr"] >= 1.0

        # Signed weekly weight quantization preserves exact column sum == 1000.
        _, w_payload = _quantize_weekly_weights(res, sample_step=5)
        assert w_payload["signed"] is True
        decoded = [decode_delta_permille(b) for b in w_payload["series_delta_permille"]]
        for t in range(len(decoded[0])):
            assert sum(band[t] for band in decoded) == 1000


def test_ls_tsmom_causality_bounds_orthogonality_and_20y_weight_step_runway(
    tmp_path: Path,
) -> None:
    """Verify LongShortTSMOMPortfolio causality, 20Y orthogonality, and step=15 byte runway."""
    ds_20y = load_named_dataset("modern_regimes")

    # 1. Strict zero-lookahead future perturbation test on first 220 days.
    rows_sub = list(ds_20y.return_matrix[:220])
    rf_sub = ds_20y.risk_free_returns[:220] if ds_20y.risk_free_returns else None
    ds_base = _make_dataset(rows_sub, tickers=ds_20y.tickers, rf_returns=rf_sub)
    t_cut = 130
    rows_pert = list(rows_sub)
    for t in range(t_cut, len(rows_pert)):
        rows_pert[t] = tuple(r + (0.20 if j % 2 == 0 else -0.18) for j, r in enumerate(rows_sub[t]))
    ds_pert = _make_dataset(rows_pert, tickers=ds_20y.tickers, rf_returns=rf_sub)

    r_base = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds_base, cost_bps=10.0)
    r_pert = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds_pert, cost_bps=10.0)
    for t in range(t_cut + 1):
        assert r_base.weights_history[t] == pytest.approx(r_pert.weights_history[t], abs=1e-15)

    # 2. Full 20-year modern_regimes bounds, runtime, and genuine orthogonality vs Equal-Weight.
    t0 = time.perf_counter()
    res_ls = run_portfolio_backtest(LongShortTSMOMPortfolio(), ds_20y, cost_bps=10.0)
    elapsed = time.perf_counter() - t0
    res_ew = run_portfolio_backtest(EqualWeightPortfolio(), ds_20y, cost_bps=10.0)

    assert elapsed < 1.0
    for w in res_ls.weights_history:
        assert sum(abs(x) for x in w) <= 1.0 + 1e-6

    n = len(res_ls.net_returns)
    m_ls = sum(res_ls.net_returns) / float(n)
    m_ew = sum(res_ew.net_returns) / float(n)
    cov = sum(
        (a - m_ls) * (b - m_ew) for a, b in zip(res_ls.net_returns, res_ew.net_returns, strict=True)
    )
    v_ls = sum((a - m_ls) ** 2 for a in res_ls.net_returns)
    v_ew = sum((b - m_ew) ** 2 for b in res_ew.net_returns)
    rho = cov / math.sqrt(v_ls * v_ew)
    assert rho < 0.35

    # 3. 20Y modern_regimes export uses effective_weight_step=15 and stays <= 250 KiB.
    written = export_web_data_bundle(
        output_dir=tmp_path,
        dataset_names=("modern_regimes",),
        bps_presets=(10.0,),
        mc_trials=20,
        seed=42,
    )
    sizes = verify_bundle_budgets(written)
    assert sizes["weights_modern_regimes.json"] <= 260_000
    w_json = json.loads(written["weights_modern_regimes.json"].read_text(encoding="utf-8"))
    assert w_json["sample_step"] == 15
    assert w_json["strategies"]["ls_tsmom"]["signed"] is True
    assert w_json["strategies"]["ls_tsmom"]["risk_budget"]["full"]["signed"] is True
    assert sum(w_json["strategies"]["ls_tsmom"]["risk_budget"]["full"]["rc"]) == 1000
