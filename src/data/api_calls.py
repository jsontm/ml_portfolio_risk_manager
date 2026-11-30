"""Hardened Alpha Vantage API client with secure key loading and atomic caching."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "src" / "config" / "API_KEY.json"
DEFAULT_DATA_DIR: Path = REPO_ROOT / "src" / "data" / "JSON"
ALPHAVANTAGE_BASE_URL: str = "https://www.alphavantage.co/query"
ENV_API_KEY_VAR: str = "ALPHAVANTAGE_API_KEY"

_VALID_OUTPUT_SIZES = frozenset({"compact", "full"})
_TICKER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-^]{0,15}$")
_EXACT_PLACEHOLDERS = frozenset(
    {
        "demo",
        "changeme",
        "placeholder",
        "test",
        "none",
        "null",
        "xxx",
        "xxxx",
        "redacted",
    }
)
_PLACEHOLDER_SUBSTRINGS = (
    "your_",
    "your-",
    "insert_",
    "insert-",
    "replace_",
    "replace-",
    "placeholder",
    "api_key",
    "apikey",
    "example",
    "<",
    ">",
)
_RATE_LIMIT_KEYWORDS = (
    "rate limit",
    "call frequency",
    "requests per",
    "thank you for using alpha vantage",
)


class AlphaVantageError(RuntimeError):
    """Raised when Alpha Vantage configuration or API requests fail."""


class AlphaVantageRateLimitError(AlphaVantageError):
    """Raised when Alpha Vantage rejects a request due to rate limiting."""


def _validate_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper()
    if not cleaned or not _TICKER_PATTERN.match(cleaned):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return cleaned


def _validate_api_key(raw_key: object, source: str) -> str:
    if not isinstance(raw_key, str):
        raise TypeError(f"API key from {source} must be a non-empty string.")
    key = raw_key.strip()
    if not key:
        raise ValueError(f"API key from {source} is empty.")
    lowered = key.lower()
    if lowered in _EXACT_PLACEHOLDERS or any(sub in lowered for sub in _PLACEHOLDER_SUBSTRINGS):
        raise ValueError(
            f"API key from {source} appears to be a placeholder value; "
            f"set {ENV_API_KEY_VAR} or configure a real key in src/config/API_KEY.json."
        )
    return key


def load_api_key(
    config_path: Path | str | None = None,
    *,
    env_var: str = ENV_API_KEY_VAR,
) -> str:
    """Load and validate an Alpha Vantage API key.

    Reads from ``ALPHAVANTAGE_API_KEY`` first; if unset or blank, falls back to
    ``config_path`` (defaulting to ``<repo>/src/config/API_KEY.json``).
    Placeholder keys are explicitly rejected.
    """
    env_value = os.environ.get(env_var)
    if env_value is not None and env_value.strip():
        return _validate_api_key(env_value, f"environment variable {env_var}")

    resolved_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not resolved_path.is_file():
        raise AlphaVantageError(
            f"Alpha Vantage API key not found. Set {env_var} or copy "
            f"src/config/API_KEY.json.example to {resolved_path}."
        )

    try:
        with resolved_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise AlphaVantageError(f"Failed to read API key config {resolved_path}: {exc}") from exc

    if not isinstance(data, dict) or "API_KEY" not in data:
        raise AlphaVantageError(f"API key config {resolved_path} must contain an 'API_KEY' field.")

    return _validate_api_key(data["API_KEY"], str(resolved_path))


def _validate_payload(payload: Any, ticker: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AlphaVantageError(f"Expected JSON object from Alpha Vantage for {ticker}.")

    if "Note" in payload:
        raise AlphaVantageRateLimitError(str(payload["Note"]))

    if "Information" in payload:
        message = str(payload["Information"])
        lowered = message.lower()
        if any(keyword in lowered for keyword in _RATE_LIMIT_KEYWORDS):
            raise AlphaVantageRateLimitError(message)
        raise AlphaVantageError(message)

    if "Error Message" in payload:
        raise AlphaVantageError(str(payload["Error Message"]))

    series = payload.get("Time Series (Daily)")
    if not isinstance(series, dict) or not series:
        raise AlphaVantageError(
            f"Alpha Vantage response for {ticker} is missing non-empty 'Time Series (Daily)' data."
        )

    return payload


def _atomic_write_json(target_path: Path, payload: Mapping[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=4)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def fetch_daily_series(
    ticker: str,
    output_size: str = "full",
    *,
    adjusted: bool = True,
    api_key: str | None = None,
    config_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    save: bool = True,
) -> dict[str, Any]:
    """Fetch a daily time series from Alpha Vantage with retries and atomic caching."""
    clean_ticker = _validate_ticker(ticker)
    if output_size not in _VALID_OUTPUT_SIZES:
        raise ValueError(
            f"output_size must be one of {sorted(_VALID_OUTPUT_SIZES)}, got {output_size!r}"
        )
    if timeout <= 0.0:
        raise ValueError("timeout must be strictly positive.")
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    if backoff_seconds < 0.0:
        raise ValueError("backoff_seconds must be non-negative.")

    key = (
        _validate_api_key(api_key, "api_key argument")
        if api_key is not None
        else load_api_key(config_path=config_path)
    )

    function_name = "TIME_SERIES_DAILY_ADJUSTED" if adjusted else "TIME_SERIES_DAILY"
    query = urllib.parse.urlencode(
        {
            "function": function_name,
            "symbol": clean_ticker,
            "outputsize": output_size,
            "apikey": key,
        }
    )
    url = f"{ALPHAVANTAGE_BASE_URL}?{query}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ml-portfolio-risk-manager/1.0"},
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_bytes = response.read()
            payload = json.loads(raw_bytes.decode("utf-8"))
            validated = _validate_payload(payload, clean_ticker)
            if save:
                target_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
                target_path = target_dir / f"{clean_ticker}_stock_data.json"
                _atomic_write_json(target_path, validated)
            return validated
        except AlphaVantageRateLimitError as exc:
            last_error = exc
            if attempt + 1 >= max_retries:
                raise
        except AlphaVantageError:
            raise
        except urllib.error.HTTPError as exc:
            last_error = exc
            is_retryable = exc.code == 429 or exc.code >= 500
            if not is_retryable or attempt + 1 >= max_retries:
                if exc.code == 429:
                    raise AlphaVantageRateLimitError(
                        f"HTTP 429 rate limit fetching {clean_ticker}: {exc}"
                    ) from exc
                raise AlphaVantageError(
                    f"HTTP {exc.code} error fetching {clean_ticker}: {exc}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 >= max_retries:
                raise AlphaVantageError(
                    f"Failed fetching {clean_ticker} after {max_retries} attempts: {exc}"
                ) from exc

        sleep_seconds = backoff_seconds * (2**attempt)
        if sleep_seconds > 0.0:
            time.sleep(sleep_seconds)

    raise AlphaVantageError(f"Failed fetching {clean_ticker}: {last_error}")


def JSON_REQUEST(
    ticker: str,
    output_size: str = "full",
    *,
    adjusted: bool = True,
    api_key: str | None = None,
    config_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> Path:
    """Backwards-compatible wrapper that fetches and caches daily JSON data."""
    clean_ticker = _validate_ticker(ticker)
    target_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    fetch_daily_series(
        clean_ticker,
        output_size,
        adjusted=adjusted,
        api_key=api_key,
        config_path=config_path,
        data_dir=target_dir,
        timeout=timeout,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        save=True,
    )
    return target_dir / f"{clean_ticker}_stock_data.json"
