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
    # Strict zero-lookahead: period (t-1, t] accrues prior-close yield rf_raw[t-1].
    assert ds_ann.risk_free_returns[0] == pytest.approx(0.0, abs=1e-12)
    assert ds_ann.risk_free_returns[1] == pytest.approx(1.025 ** (1.0 / 252.0) - 1.0, rel=1e-12)

    # Mutating final-day closing RF_PCT (2022-01-05) must not leak backward into 2022-01-05 return.
    csv_pert = tmp_path / "etfs_pert.csv"
    csv_pert.write_text(
        "date,SPY,TLT,RF_PCT,RF_DAILY,BIL\n"
        "2022-01-05,104.0,99.0,99.0,0.0900,100.04\n"
        "2022-01-03,100.0,100.0,0.0,0.0000,100.00\n"
        "2022-01-04,102.0,101.0,2.5,0.0001,100.02\n",
        encoding="utf-8",
    )
    ds_ann_pert = AlignedStockDataset.from_adjusted_csv(
        csv_pert,
        tickers=("SPY", "TLT"),
        risk_free_column="RF_PCT",
        risk_free_mode="annual_pct",
    )
    assert ds_ann_pert.risk_free_returns == ds_ann.risk_free_returns

    ds_daily = AlignedStockDataset.from_adjusted_csv(
        csv_file,
        tickers=("SPY", "TLT"),
        risk_free_column="RF_DAILY",
        risk_free_mode="daily_return",
    )
    assert ds_daily.risk_free_returns == pytest.approx((0.0000, 0.0001), rel=1e-12)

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


def test_fetch_modern_etfs_parsers_rf_alignment_and_mocked_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import fetch_modern_etfs as fme

    # Rate-limited or HTML Stooq response (including <!DOCTYPE html> JS gates) must raise cleanly.
    with pytest.raises(RuntimeError, match="Invalid or rate-limited Stooq payload"):
        fme._parse_stooq_close("Exceeded the daily hits limit", "SPY")
    with pytest.raises(RuntimeError, match="Invalid or rate-limited Stooq payload"):
        fme._parse_stooq_close("<!DOCTYPE html><html><body>JS required</body></html>", "SPY")

    # Initial bond holiday backfill + carry-forward across missing dates.
    raw_rf = fme._parse_fred_dtb3(
        "observation_date,DTB3\n"
        "2019-12-31,1.52\n"
        "2020-01-02,.\n"
        "2020-01-03,1.49\n"
    )
    aligned = fme._align_risk_free_series(["2020-01-02", "2020-01-03", "2020-01-06"], raw_rf)
    assert aligned == {"2020-01-02": 1.52, "2020-01-03": 1.49, "2020-01-06": 1.49}

    payloads = {
        fme.STOOQ_CSV_TEMPLATE.format(symbol="spy"): (
            "Date,Open,High,Low,Close,Volume\n"
            "2020-01-02,320,322,319,321.5,1000\n"
            "2020-01-03,321,323,320,319.0,1000\n"
            "2020-01-06,319,324,318,323.0,1000\n"
        ),
        fme.STOOQ_CSV_TEMPLATE.format(symbol="tlt"): (
            "Date,Open,High,Low,Close,Volume\n"
            "2020-01-02,137,138,136,137.5,500\n"
            "2020-01-03,138,140,137,139.2,500\n"
            "2020-01-06,139,140,138,138.7,500\n"
        ),
        fme.FRED_DTB3_CSV_URL: (
            "observation_date,DTB3\n"
            "2019-12-31,1.52\n"
            "2020-01-02,.\n"
            "2020-01-03,1.49\n"
            "2020-01-06,1.51\n"
        ),
    }
    monkeypatch.setattr(fme, "_download_text", lambda url, **_: payloads[url])
    out_csv = tmp_path / "modern_regimes_etfs.csv"
    written = fme.fetch_and_write_modern_etfs(
        tickers=("SPY", "TLT"),
        start_date="2020-01-01",
        output_path=out_csv,
        include_fred_rf=True,
        source="stooq",
        request_delay=0.0,
    )
    assert written == out_csv
    ds = AlignedStockDataset.from_adjusted_csv(
        out_csv,
        risk_free_column="RF_PCT_ANN",
        risk_free_mode="annual_pct",
    )
    assert ds.tickers == ("SPY", "TLT")
    assert ds.dates == ("2020-01-03", "2020-01-06")
    assert ds.risk_free_returns is not None
    # Prior-close causal alignment: 2020-01-03 accrues 2020-01-02's carried rate (1.52%).
    assert ds.risk_free_returns[0] == pytest.approx((1.0152) ** (1.0 / 252.0) - 1.0, rel=1e-9)
    assert ds.risk_free_returns[1] == pytest.approx((1.0149) ** (1.0 / 252.0) - 1.0, rel=1e-9)

    # Zero-backfill guard: RF starting after common_dates[0] must raise cleanly.
    with pytest.raises(RuntimeError, match="refusing to backfill"):
        fme._align_risk_free_series(["2020-01-02", "2020-01-03"], {"2020-01-03": 1.49})

    # FRED negative T-bill print clamps to 0.0% floor identically to Yahoo ^IRX.
    neg_fred = fme._parse_fred_dtb3("observation_date,DTB3\n2020-03-25,-0.02\n2020-03-26,0.03\n")
    assert neg_fred == {"2020-03-25": 0.0, "2020-03-26": 0.03}

    # Non-shrink overwrite guard refuses shorter overwrite unless force=True.
    with pytest.raises(RuntimeError, match="Refusing to shrink"):
        fme.fetch_and_write_modern_etfs(
            tickers=("SPY", "TLT"),
            start_date="2020-01-03",
            output_path=out_csv,
            include_fred_rf=True,
            source="stooq",
            request_delay=0.0,
        )
    fme.fetch_and_write_modern_etfs(
        tickers=("SPY", "TLT"),
        start_date="2020-01-03",
        output_path=out_csv,
        include_fred_rf=True,
        source="stooq",
        request_delay=0.0,
        force=True,
    )
    ds_shrunk = AlignedStockDataset.from_adjusted_csv(
        out_csv,
        risk_free_column="RF_PCT_ANN",
        risk_free_mode="annual_pct",
    )
    assert ds_shrunk.n_periods == 1


def test_fetch_modern_etfs_yahoo_v8_parser_failover_and_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from scripts import fetch_modern_etfs as fme

    # NYSE open timestamps (14:30 UTC) for 2020-01-02, 2020-01-03, 2020-01-06
    ts_list = [1577975400, 1578061800, 1578321000]

    def _yahoo_json(adj_vals: list[float | None]) -> str:
        return json.dumps(
            {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "gmtoffset": -18000,
                                "exchangeTimezoneName": "America/New_York",
                            },
                            "timestamp": ts_list,
                            "indicators": {
                                "quote": [{"close": [999.0, 999.0, 999.0]}],
                                "adjclose": [{"adjclose": adj_vals}],
                            },
                        }
                    ],
                    "error": None,
                }
            }
        )

    # Verify adjclose is preferred over quote.close and None values are skipped cleanly.
    parsed = fme._parse_yahoo_chart_json(_yahoo_json([300.5, None, 304.25]), "SPY")
    assert parsed == {"2020-01-02": 300.5, "2020-01-06": 304.25}

    # Verify error payload rejection.
    with pytest.raises(RuntimeError, match="Yahoo Finance error"):
        fme._parse_yahoo_chart_json(
            json.dumps({"chart": {"result": None, "error": {"code": "Not Found"}}}),
            "BAD",
        )

    # Verify query1 -> query2 mirror failover & full default source='yahoo' CSV write.
    seen_hosts: list[str] = []

    def _fake_download(url: str, **_: object) -> str:
        if "fred.stlouisfed.org" in url:
            return (
                "observation_date,DTB3\n"
                "2019-12-31,1.52\n"
                "2020-01-02,1.50\n"
                "2020-01-03,1.49\n"
                "2020-01-06,1.51\n"
            )
        if "query1.finance.yahoo.com" in url and "/SPY?" in url:
            seen_hosts.append("query1_fail")
            raise RuntimeError("transient 429 on query1")
        if "query2.finance.yahoo.com" in url and "/SPY?" in url:
            seen_hosts.append("query2_ok")
            return _yahoo_json([300.0, 303.0, 306.0])
        if "/TLT?" in url:
            seen_hosts.append("tlt_ok")
            return _yahoo_json([130.0, 131.3, 130.65])
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(fme, "_download_text", _fake_download)
    out_csv = tmp_path / "yahoo_etfs.csv"
    written = fme.fetch_and_write_modern_etfs(
        tickers=("SPY", "TLT"),
        start_date="2020-01-01",
        output_path=out_csv,
        include_fred_rf=True,
        source="yahoo",
        request_delay=0.0,
    )
    assert written == out_csv
    assert seen_hosts == ["query1_fail", "query2_ok", "tlt_ok"]

    ds = AlignedStockDataset.from_adjusted_csv(
        out_csv,
        risk_free_column="RF_PCT_ANN",
        risk_free_mode="annual_pct",
    )
    assert ds.tickers == ("SPY", "TLT")
    assert ds.dates == ("2020-01-03", "2020-01-06")
    assert ds.returns["SPY"][0] == pytest.approx(0.01, rel=1e-12)


def test_fetch_modern_etfs_fred_timeout_falls_back_to_yahoo_irx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from scripts import fetch_modern_etfs as fme

    ts_list = [1577975400, 1578061800, 1578321000]

    def _yahoo_close_json(vals: list[float | None]) -> str:
        return json.dumps(
            {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "gmtoffset": -18000,
                                "exchangeTimezoneName": "America/New_York",
                            },
                            "timestamp": ts_list,
                            "indicators": {"quote": [{"close": vals}]},
                        }
                    ],
                    "error": None,
                }
            }
        )

    def _fake_download(url: str, **_: object) -> str:
        if "fred.stlouisfed.org" in url:
            raise RuntimeError("FRED timed out")
        if "%5EIRX?" in url:
            # Includes a tiny negative print (-0.02%) that must clamp cleanly to 0.0%
            return _yahoo_close_json([1.50, -0.02, 4.25])
        if "/SPY?" in url:
            return _yahoo_close_json([300.0, 303.0, 306.0])
        if "/TLT?" in url:
            return _yahoo_close_json([130.0, 131.3, 130.65])
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(fme, "_download_text", _fake_download)
    out_csv = tmp_path / "irx_fallback.csv"
    fme.fetch_and_write_modern_etfs(
        tickers=("SPY", "TLT"),
        start_date="2020-01-01",
        output_path=out_csv,
        include_fred_rf=True,
        source="yahoo",
        rf_source="auto",
        request_delay=0.0,
    )
    ds = AlignedStockDataset.from_adjusted_csv(
        out_csv,
        risk_free_column="RF_PCT_ANN",
        risk_free_mode="annual_pct",
    )
    assert ds.risk_free_returns is not None
    # Prior-close causal alignment: period 0 accrues 1.50%, period 1 accrues clamped 0.0%.
    assert ds.risk_free_returns[0] == pytest.approx((1.015) ** (1.0 / 252.0) - 1.0, rel=1e-9)
    assert ds.risk_free_returns[1] == pytest.approx(0.0, abs=1e-12)



