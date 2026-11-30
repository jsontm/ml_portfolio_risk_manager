"""Tests for StockInfo loading, split anomaly detection, and AlignedStockDataset."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from src.data.json_functions import AlignedStockDataset, StockInfo, detect_anomalous_returns


def _write_stock_json(
    directory: Path,
    ticker: str,
    series: dict[str, dict[str, str]],
) -> Path:
    path = directory / f"{ticker}_stock_data.json"
    path.write_text(json.dumps({"Time Series (Daily)": series}), encoding="utf-8")
    return path


def test_stock_info_loads_immediately_after_first_run_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: freshly downloaded ticker must load immediately without IndexError."""
    called: list[str] = []

    def fake_json_request(
        ticker: str,
        output_size: str = "full",
        **kwargs: Any,
    ) -> Path:
        called.append(f"{ticker}:{output_size}")
        target_dir = Path(kwargs["data_dir"])
        return _write_stock_json(
            target_dir,
            ticker,
            {
                "2020-01-04": {"4. close": "110.0"},
                "2020-01-02": {"4. close": "100.0"},  # deliberately unsorted
                "2020-01-03": {"4. close": "105.0"},
            },
        )

    monkeypatch.setattr("src.data.json_functions.JSON_REQUEST", fake_json_request)

    info = StockInfo("NEWCO", entries=3, data_dir=tmp_path, auto_fetch=True)
    assert called == ["NEWCO:full"]
    assert info.stock_time_interval == ["2020-01-02", "2020-01-03", "2020-01-04"]
    assert info.prices == [100.0, 105.0, 110.0]
    assert info.gain_list == pytest.approx([0.05, 5.0 / 105.0], rel=1e-12)
    assert info.total_cumulative_gain == pytest.approx(0.10, rel=1e-12)


def test_stock_info_prefers_adjusted_close_over_raw_close(tmp_path: Path) -> None:
    _write_stock_json(
        tmp_path,
        "SPLITCO",
        {
            "2020-01-02": {"4. close": "200.0", "5. adjusted close": "100.0"},
            "2020-01-03": {"4. close": "102.0", "5. adjusted close": "102.0"},
        },
    )
    info = StockInfo("SPLITCO", data_dir=tmp_path, auto_fetch=False)
    assert info.uses_adjusted_close is True
    assert info.prices == [100.0, 102.0]
    assert info.gain_list == pytest.approx([0.02], abs=1e-12)
    assert info.anomalies == []


def test_detect_anomalous_returns_logs_and_catches_real_splits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        anomalies = detect_anomalous_returns(
            ["2014-06-06", "2014-06-09"],
            [645.57, 93.70],
            ticker="AAPL",
        )
    assert len(anomalies) == 1
    assert anomalies[0].date == "2014-06-09"
    assert anomalies[0].daily_return == pytest.approx((93.70 - 645.57) / 645.57, rel=1e-12)
    assert "AAPL" in caplog.text

    # Verify against real bundled AAPL and GOOGL datasets.
    aapl_full = StockInfo("AAPL", auto_fetch=False)
    assert any(a.date == "2014-06-09" and a.daily_return < -0.80 for a in aapl_full.anomalies)

    googl_full = StockInfo("GOOGL", auto_fetch=False)
    assert any(a.date == "2014-04-03" and a.daily_return < -0.45 for a in googl_full.anomalies)


def test_aligned_stock_dataset_intersects_mismatched_calendars(tmp_path: Path) -> None:
    _write_stock_json(
        tmp_path,
        "AAA",
        {
            "2020-01-01": {"4. close": "10.0"},
            "2020-01-02": {"4. close": "11.0"},
            "2020-01-03": {"4. close": "12.1"},
            "2020-01-04": {"4. close": "13.31"},
        },
    )
    _write_stock_json(
        tmp_path,
        "BBB",
        {
            "2020-01-02": {"4. close": "20.0"},
            "2020-01-03": {"4. close": "22.0"},
            "2020-01-04": {"4. close": "21.0"},
            "2020-01-05": {"4. close": "25.0"},
        },
    )
    ds = AlignedStockDataset.from_tickers(["AAA", "BBB"], data_dir=tmp_path)
    assert ds.price_dates == ("2020-01-02", "2020-01-03", "2020-01-04")
    assert ds.dates == ("2020-01-03", "2020-01-04")
    assert ds.n_assets == 2
    assert ds.n_periods == 2
    assert ds.return_matrix[0] == pytest.approx((0.1, 0.1), abs=1e-12)
    assert ds.return_matrix[1] == pytest.approx((0.1, -1.0 / 22.0), abs=1e-12)


def test_aligned_stock_dataset_real_15_stock_big_universe() -> None:
    big_tickers = (
        "AAPL",
        "GOOGL",
        "AMZN",
        "INTC",
        "MSFT",
        "TWTR",
        "AABA",
        "GE",
        "FIT",
        "TSLA",
        "QCOM",
        "SNE",
        "CSCO",
        "ATVI",
        "XLNX",
    )
    ds = AlignedStockDataset.from_tickers(big_tickers, max_entries=950)
    assert ds.n_assets == 15
    assert ds.n_periods == 949
    # Every ticker ends at or before 2019-04-18 (AAPL..MSFT end date) and starts after FIT IPO.
    assert ds.end_date == "2019-04-18"
    assert ds.start_date >= "2015-06-19"
    assert len(ds.return_matrix) == ds.n_periods
    assert all(len(row) == 15 for row in ds.return_matrix)
    assert ds.anomalies == ()
