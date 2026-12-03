"""Tests for multi-column adjusted CSV loading, synthetic stress regimes, and time-varying RF."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.json_functions import AlignedStockDataset
from src.data.synthetic import generate_regime_stress_dataset
from src.model.portfolio_oco import EqualWeightPortfolio, RiskManagedPortfolio
from src.reporting.metrics import compute_portfolio_metrics, run_portfolio_backtest


def test_from_adjusted_csv_all_risk_free_modes(tmp_path: Path) -> None:
    csv_file = tmp_path / "etfs.csv"
    csv_file.write_text(
        "date,SPY,TLT,RF_PCT,RF_DAILY,BIL\n"
        "2022-01-05,104.0,99.0,5.0,0.0002,100.04\n"
        "2022-01-03,100.0,100.0,0.0,0.0000,100.00\n"
        "2022-01-04,102.0,101.0,2.5,0.0001,100.02\n",
        encoding="utf-8",
    )

    ds_ann = AlignedStockDataset.from_adjusted_csv(
        csv_file,
        tickers=("SPY", "TLT"),
        risk_free_column="RF_PCT",
        risk_free_mode="annual_pct",
    )
    assert ds_ann.dates == ("2022-01-04", "2022-01-05")
    assert ds_ann.returns["SPY"] == pytest.approx((0.02, (104.0 - 102.0) / 102.0), rel=1e-12)
    assert ds_ann.uses_adjusted_close == {"SPY": True, "TLT": True}
    assert ds_ann.risk_free_returns is not None
    assert ds_ann.risk_free_returns[0] == pytest.approx(1.025 ** (1.0 / 252.0) - 1.0, rel=1e-12)
    assert ds_ann.risk_free_returns[1] == pytest.approx(1.05 ** (1.0 / 252.0) - 1.0, rel=1e-12)

    ds_daily = AlignedStockDataset.from_adjusted_csv(
        csv_file,
        tickers=("SPY", "TLT"),
        risk_free_column="RF_DAILY",
        risk_free_mode="daily_return",
    )
    assert ds_daily.risk_free_returns == pytest.approx((0.0001, 0.0002), rel=1e-12)

    ds_price = AlignedStockDataset.from_adjusted_csv(
        csv_file,
        tickers=("SPY", "TLT"),
        risk_free_column="BIL",
        risk_free_mode="price",
    )
    assert ds_price.risk_free_returns is not None
    assert ds_price.risk_free_returns[0] == pytest.approx(0.02 / 100.0, rel=1e-12)
    assert ds_price.risk_free_returns[1] == pytest.approx(0.02 / 100.02, rel=1e-12)


def test_from_adjusted_csv_validation_errors(tmp_path: Path) -> None:
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("date,SPY\n2022-01-03,100\n2022-01-03,101\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate date"):
        AlignedStockDataset.from_adjusted_csv(dup_csv)

    bad_price = tmp_path / "bad.csv"
    bad_price.write_text("date,SPY\n2022-01-03,100\n2022-01-04,-5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid price"):
        AlignedStockDataset.from_adjusted_csv(bad_price)


def test_synthetic_regime_stress_dataset_determinism_and_rf_backtest() -> None:
    ds1 = generate_regime_stress_dataset(seed=42, n_assets=6)
    ds2 = generate_regime_stress_dataset(seed=42, n_assets=6)
    assert ds1 == ds2
    assert ds1.n_assets == 6
    assert ds1.n_periods == 660
    assert ds1.tickers[-1] == "DEF_BOND"
    assert ds1.risk_free_returns is not None
    # High-rate Regime 3 (days 260..460) should have much higher RF than Regime 2 crash.
    assert ds1.risk_free_returns[300] > 10.0 * ds1.risk_free_returns[220]

    # Risk-managed cash sleeve should earn positive T-bill yield when RF > 0 vs zero cash override.
    rm_rf = RiskManagedPortfolio(
        EqualWeightPortfolio(),
        max_weight=None,
        target_annual_vol=0.10,
        max_drawdown=0.12,
        drawdown_scale=0.25,
        recovery_drawdown=0.06,
    )
    res_with_rf = run_portfolio_backtest(rm_rf, ds1, cost_bps=10.0)
    res_zero_cash = run_portfolio_backtest(rm_rf, ds1, cost_bps=10.0, cash_daily_return=0.0)
    assert res_with_rf.cumulative_net_returns[-1] > res_zero_cash.cumulative_net_returns[-1]

    # Excess-return Sharpe under positive RF must be lower than under zero RF on identical returns.
    m_with_rf = compute_portfolio_metrics(res_with_rf, dataset=ds1)
    m_zero_rf = compute_portfolio_metrics(
        res_with_rf,
        risk_free_returns=(0.0,) * ds1.n_periods,
    )
    assert m_with_rf.sharpe_ratio < m_zero_rf.sharpe_ratio
