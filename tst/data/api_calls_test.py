"""Tests for hardened Alpha Vantage API client, key loading, and atomic cache writes."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from src.data.api_calls import (
    ENV_API_KEY_VAR,
    AlphaVantageError,
    AlphaVantageRateLimitError,
    fetch_daily_series,
    load_api_key,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_load_api_key_env_priority_over_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "API_KEY.json"
    cfg.write_text(json.dumps({"API_KEY": "FILE_REAL_KEY_999"}), encoding="utf-8")

    monkeypatch.setenv(ENV_API_KEY_VAR, "ENV_REAL_KEY_123")
    assert load_api_key(config_path=cfg) == "ENV_REAL_KEY_123"

    monkeypatch.delenv(ENV_API_KEY_VAR, raising=False)
    assert load_api_key(config_path=cfg) == "FILE_REAL_KEY_999"


@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "demo", "YOUR_ALPHAVANTAGE_API_KEY", "INSERT_API_KEY_HERE", "placeholder"],
)
def test_load_api_key_rejects_placeholders(
    bad_key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "API_KEY.json"
    cfg.write_text(json.dumps({"API_KEY": bad_key}), encoding="utf-8")
    monkeypatch.delenv(ENV_API_KEY_VAR, raising=False)
    with pytest.raises(ValueError):
        load_api_key(config_path=cfg)


def test_load_api_key_missing_file_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_API_KEY_VAR, raising=False)
    with pytest.raises(AlphaVantageError, match=ENV_API_KEY_VAR):
        load_api_key(config_path=tmp_path / "missing.json")


def test_fetch_daily_series_url_encoding_and_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_urls: list[str] = []
    sample_payload = {
        "Meta Data": {"2. Symbol": "BRK.B"},
        "Time Series (Daily)": {
            "2020-01-03": {"4. close": "225.00", "5. adjusted close": "225.00"},
            "2020-01-02": {"4. close": "220.00", "5. adjusted close": "220.00"},
        },
    }

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        assert timeout == 12.5
        captured_urls.append(req.full_url)
        return _FakeHTTPResponse(sample_payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    result = fetch_daily_series(
        "brk.b",
        "compact",
        adjusted=True,
        api_key="REAL_KEY_XYZ123",
        data_dir=tmp_path,
        timeout=12.5,
        backoff_seconds=0.0,
    )
    assert result == sample_payload
    assert len(captured_urls) == 1
    assert "function=TIME_SERIES_DAILY_ADJUSTED" in captured_urls[0]
    assert "symbol=BRK.B" in captured_urls[0]
    assert "outputsize=compact" in captured_urls[0]

    target = tmp_path / "BRK.B_stock_data.json"
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == sample_payload
    # Ensure no orphaned temporary files remain.
    assert list(tmp_path.glob("*.tmp")) == []


def test_fetch_daily_series_rejects_rate_limit_and_error_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_note(_req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse({"Note": "Thank you for using Alpha Vantage! Rate limit hit."})

    monkeypatch.setattr("urllib.request.urlopen", fake_note)
    with pytest.raises(AlphaVantageRateLimitError):
        fetch_daily_series(
            "AAPL",
            api_key="REAL_KEY_XYZ123",
            data_dir=tmp_path,
            max_retries=2,
            backoff_seconds=0.0,
        )
    assert not (tmp_path / "AAPL_stock_data.json").exists()

    def fake_err(_req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse({"Error Message": "Invalid API call."})

    monkeypatch.setattr("urllib.request.urlopen", fake_err)
    with pytest.raises(AlphaVantageError, match="Invalid API call"):
        fetch_daily_series(
            "BADTICK",
            api_key="REAL_KEY_XYZ123",
            data_dir=tmp_path,
            max_retries=2,
            backoff_seconds=0.0,
        )
    assert not (tmp_path / "BADTICK_stock_data.json").exists()


def test_fetch_daily_series_retries_transient_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0
    valid_payload = {
        "Time Series (Daily)": {
            "2020-01-03": {"4. close": "101.0"},
            "2020-01-02": {"4. close": "100.0"},
        }
    }

    def flaky_urlopen(_req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.URLError("transient reset")
        return _FakeHTTPResponse(valid_payload)

    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)
    data = fetch_daily_series(
        "MSFT",
        api_key="REAL_KEY_XYZ123",
        data_dir=tmp_path,
        max_retries=3,
        backoff_seconds=0.0,
    )
    assert attempts == 2
    assert data == valid_payload
    assert (tmp_path / "MSFT_stock_data.json").is_file()
