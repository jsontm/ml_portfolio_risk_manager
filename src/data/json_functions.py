"""Stock JSON data loading, split-anomaly detection, and trading-calendar alignment."""

from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.data.api_calls import DEFAULT_DATA_DIR, JSON_REQUEST

logger = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ANOMALY_RETURN_THRESHOLD: float = 0.40


@dataclass(frozen=True)
class PriceAnomaly:
    """Represents a suspicious single-day price move (e.g., an unadjusted stock split)."""

    ticker: str
    date: str
    daily_return: float
    prev_close: float
    close: float


def detect_anomalous_returns(
    dates: Sequence[str],
    prices: Sequence[float],
    *,
    ticker: str = "",
    threshold: float = ANOMALY_RETURN_THRESHOLD,
) -> list[PriceAnomaly]:
    """Detect and log single-day price moves exceeding ``threshold`` (default 40%)."""
    if len(dates) != len(prices):
        raise ValueError(f"dates ({len(dates)}) and prices ({len(prices)}) must have equal length.")
    if threshold <= 0.0:
        raise ValueError("threshold must be strictly positive.")

    anomalies: list[PriceAnomaly] = []
    for idx in range(1, len(prices)):
        prev_price = prices[idx - 1]
        curr_price = prices[idx]
        if prev_price <= 0.0 or curr_price <= 0.0:
            raise ValueError(
                f"Non-positive close price encountered for {ticker or 'asset'} on {dates[idx]}."
            )
        daily_ret = (curr_price - prev_price) / prev_price
        if abs(daily_ret) > threshold:
            anomaly = PriceAnomaly(
                ticker=ticker,
                date=dates[idx],
                daily_return=daily_ret,
                prev_close=prev_price,
                close=curr_price,
            )
            anomalies.append(anomaly)
            logger.warning(
                "Anomalous single-day move for %s on %s: %+.2f%% (%.4f -> %.4f); "
                "possible unadjusted stock split or corporate action.",
                ticker or "UNKNOWN",
                dates[idx],
                daily_ret * 100.0,
                prev_price,
                curr_price,
            )
    return anomalies


def _extract_close_price(
    day_record: Mapping[str, Any], ticker: str, date: str
) -> tuple[float, bool]:
    """Extract adjusted close when present, otherwise fall back to raw close."""
    used_adjusted = False
    raw_value: Any
    if "5. adjusted close" in day_record and day_record["5. adjusted close"] not in (None, ""):
        raw_value = day_record["5. adjusted close"]
        used_adjusted = True
    elif "4. close" in day_record and day_record["4. close"] not in (None, ""):
        raw_value = day_record["4. close"]
    else:
        raise ValueError(f"Missing close price for {ticker} on {date}.")

    try:
        price = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric close price {raw_value!r} for {ticker} on {date}.") from exc

    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"Invalid close price {price!r} for {ticker} on {date}.")

    return price, used_adjusted


def _load_ticker_series(
    ticker: str,
    *,
    data_dir: Path,
    auto_fetch: bool,
    config_path: Path | str | None = None,
) -> tuple[Path, list[str], dict[str, float], bool]:
    """Load a ticker's full chronological close-price series with a single JSON parse."""
    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        raise ValueError("Ticker symbol must be non-empty.")

    filepath = data_dir / f"{clean_ticker}_stock_data.json"
    if not filepath.is_file():
        if not auto_fetch:
            raise FileNotFoundError(f"Cached stock data file not found: {filepath}")
        logger.info("Cache miss for %s at %s; fetching from Alpha Vantage.", clean_ticker, filepath)
        JSON_REQUEST(
            clean_ticker,
            "full",
            data_dir=data_dir,
            config_path=config_path,
        )

    with filepath.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or not isinstance(payload.get("Time Series (Daily)"), dict):
        raise TypeError(f"Malformed stock data JSON at {filepath}: missing 'Time Series (Daily)'.")

    time_series: dict[str, Any] = payload["Time Series (Daily)"]
    sorted_dates = sorted(time_series.keys())
    if len(sorted_dates) < 2:
        raise ValueError(
            f"Ticker {clean_ticker} has fewer than 2 trading days in {filepath}."
        )

    prices_by_date: dict[str, float] = {}
    all_adjusted = True
    for date in sorted_dates:
        day_record = time_series[date]
        if not isinstance(day_record, Mapping):
            raise TypeError(f"Malformed record for {clean_ticker} on {date} in {filepath}.")
        price, used_adjusted = _extract_close_price(day_record, clean_ticker, date)
        prices_by_date[date] = price
        all_adjusted = all_adjusted and used_adjusted

    return filepath, sorted_dates, prices_by_date, all_adjusted


class StockInfo:
    """Loads daily stock prices, computes simple/compounded returns, and flags split anomalies."""

    def __init__(
        self,
        ticker: str,
        entries: int | None = None,
        *,
        data_dir: Path | str | None = None,
        auto_fetch: bool = True,
        config_path: Path | str | None = None,
        anomaly_threshold: float = ANOMALY_RETURN_THRESHOLD,
    ) -> None:
        if entries is not None and entries < 2:
            raise ValueError(f"entries must be at least 2 when specified, got {entries}.")

        self.ticker: str = ticker.strip().upper()
        self.entries: int | None = entries
        resolved_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.data_dir: Path = resolved_dir

        filepath, sorted_dates, prices_by_date, uses_adjusted = _load_ticker_series(
            self.ticker,
            data_dir=resolved_dir,
            auto_fetch=auto_fetch,
            config_path=config_path,
        )
        self.filepath: Path = filepath
        self.filename: str = str(filepath)
        self.uses_adjusted_close: bool = uses_adjusted

        selected_dates = sorted_dates[-entries:] if entries is not None else sorted_dates
        if len(selected_dates) < 2:
            raise ValueError(
                f"Insufficient trading days ({len(selected_dates)}) for {self.ticker}."
            )

        self.stock_time_interval: list[str] = list(selected_dates)
        self.return_dates: list[str] = list(selected_dates[1:])
        self.prices: list[float] = [prices_by_date[d] for d in selected_dates]
        self.gain_list: list[float] = []
        self.cumulative_gain_list: list[float] = []
        self.total_cumulative_gain: float = 0.0
        self.total_cumulative_gain_string: str = ""

        self._calculate_gains()
        self._calculate_cumulative_gain()
        self.anomalies: list[PriceAnomaly] = detect_anomalous_returns(
            self.stock_time_interval,
            self.prices,
            ticker=self.ticker,
            threshold=anomaly_threshold,
        )

    def _calculate_gains(self) -> None:
        self.gain_list = [
            (self.prices[idx] - self.prices[idx - 1]) / self.prices[idx - 1]
            for idx in range(1, len(self.prices))
        ]

    def _calculate_cumulative_gain(self) -> None:
        wealth = 1.0
        cumulative: list[float] = []
        for gain in self.gain_list:
            wealth *= 1.0 + gain
            cumulative.append(wealth - 1.0)
        self.cumulative_gain_list = cumulative
        self.total_cumulative_gain = cumulative[-1]
        self.total_cumulative_gain_string = f"{round(self.total_cumulative_gain * 100.0, 4)}%"


@dataclass(frozen=True)
class AlignedStockDataset:
    """Multi-asset daily return panel aligned to the exact intersection of trading dates."""

    tickers: tuple[str, ...]
    price_dates: tuple[str, ...]
    dates: tuple[str, ...]
    prices: dict[str, tuple[float, ...]]
    returns: dict[str, tuple[float, ...]]
    return_matrix: tuple[tuple[float, ...], ...]
    anomalies: tuple[PriceAnomaly, ...]
    uses_adjusted_close: dict[str, bool]
    risk_free_returns: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.risk_free_returns is not None:
            if len(self.risk_free_returns) != len(self.dates):
                raise ValueError(
                    f"risk_free_returns length ({len(self.risk_free_returns)}) must match "
                    f"dates length ({len(self.dates)})."
                )
            if any(not math.isfinite(rf) for rf in self.risk_free_returns):
                raise ValueError("risk_free_returns must contain only finite values.")

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def n_periods(self) -> int:
        return len(self.dates)

    @property
    def start_date(self) -> str:
        return self.dates[0]

    @property
    def end_date(self) -> str:
        return self.dates[-1]

    @property
    def stock_returns_by_asset(self) -> list[list[float]]:
        """Return list of per-asset return lists ordered by ``self.tickers``."""
        return [list(self.returns[ticker]) for ticker in self.tickers]

    def with_cash_asset(self, ticker: str = "TBILL_3M") -> AlignedStockDataset:
        """Return a new dataset with ``risk_free_returns`` appended as explicit asset ``d + 1``.

        Intended strictly for opt-in CLI/research ablations evaluating native T-bill allocation
        inside the simplex. Raises ``ValueError`` if ``self.risk_free_returns`` is ``None`` or
        if ``ticker`` collides with an existing asset symbol.
        """
        if self.risk_free_returns is None:
            raise ValueError(
                "Cannot append cash asset: dataset has no risk_free_returns series."
            )
        clean_ticker = ticker.strip().upper()
        if not clean_ticker:
            raise ValueError("Cash asset ticker must be non-empty.")
        if clean_ticker in self.tickers:
            raise ValueError(
                f"Cash asset ticker {clean_ticker!r} already exists in dataset tickers."
            )

        cash_prices: list[float] = [1.0]
        for rf in self.risk_free_returns:
            cash_prices.append(cash_prices[-1] * max(1e-12, 1.0 + rf))

        new_tickers = (*self.tickers, clean_ticker)
        new_prices = {**self.prices, clean_ticker: tuple(cash_prices)}
        new_returns = {**self.returns, clean_ticker: self.risk_free_returns}
        new_matrix = tuple(
            (*row, rf) for row, rf in zip(self.return_matrix, self.risk_free_returns, strict=True)
        )
        new_adjusted = {**self.uses_adjusted_close, clean_ticker: True}

        return AlignedStockDataset(
            tickers=new_tickers,
            price_dates=self.price_dates,
            dates=self.dates,
            prices=new_prices,
            returns=new_returns,
            return_matrix=new_matrix,
            anomalies=self.anomalies,
            uses_adjusted_close=new_adjusted,
            risk_free_returns=self.risk_free_returns,
        )

    @classmethod
    def from_tickers(
        cls,
        tickers: Sequence[str],
        max_entries: int | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        data_dir: Path | str | None = None,
        auto_fetch: bool = False,
        config_path: Path | str | None = None,
        anomaly_threshold: float = ANOMALY_RETURN_THRESHOLD,
    ) -> AlignedStockDataset:
        """Load tickers and intersect their exact trading calendars."""
        if not tickers:
            raise ValueError("tickers must be non-empty.")
        if max_entries is not None and max_entries < 2:
            raise ValueError(f"max_entries must be at least 2 when specified, got {max_entries}.")

        normalized_tickers = tuple(t.strip().upper() for t in tickers)
        if len(set(normalized_tickers)) != len(normalized_tickers):
            raise ValueError(f"Duplicate tickers are not allowed: {tickers!r}")

        resolved_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        series_by_ticker: dict[str, dict[str, float]] = {}
        uses_adjusted_map: dict[str, bool] = {}

        for ticker in normalized_tickers:
            _, _, prices_by_date, uses_adjusted = _load_ticker_series(
                ticker,
                data_dir=resolved_dir,
                auto_fetch=auto_fetch,
                config_path=config_path,
            )
            series_by_ticker[ticker] = prices_by_date
            uses_adjusted_map[ticker] = uses_adjusted

        date_sets = [set(series.keys()) for series in series_by_ticker.values()]
        common_dates = sorted(set.intersection(*date_sets))

        if start_date is not None:
            common_dates = [d for d in common_dates if d >= start_date]
        if end_date is not None:
            common_dates = [d for d in common_dates if d <= end_date]
        if max_entries is not None:
            common_dates = common_dates[-max_entries:]

        if len(common_dates) < 2:
            raise ValueError(
                f"Fewer than 2 common trading dates across {normalized_tickers} "
                f"(found {len(common_dates)})."
            )

        price_dates = tuple(common_dates)
        return_dates = tuple(common_dates[1:])
        aligned_prices: dict[str, tuple[float, ...]] = {}
        aligned_returns: dict[str, tuple[float, ...]] = {}
        all_anomalies: list[PriceAnomaly] = []

        for ticker in normalized_tickers:
            ticker_prices = tuple(series_by_ticker[ticker][d] for d in price_dates)
            ticker_returns = tuple(
                (ticker_prices[idx] - ticker_prices[idx - 1]) / ticker_prices[idx - 1]
                for idx in range(1, len(ticker_prices))
            )
            aligned_prices[ticker] = ticker_prices
            aligned_returns[ticker] = ticker_returns
            all_anomalies.extend(
                detect_anomalous_returns(
                    price_dates,
                    ticker_prices,
                    ticker=ticker,
                    threshold=anomaly_threshold,
                )
            )

        n_periods = len(return_dates)
        return_matrix = tuple(
            tuple(aligned_returns[ticker][t] for ticker in normalized_tickers)
            for t in range(n_periods)
        )

        return cls(
            tickers=normalized_tickers,
            price_dates=price_dates,
            dates=return_dates,
            prices=aligned_prices,
            returns=aligned_returns,
            return_matrix=return_matrix,
            anomalies=tuple(all_anomalies),
            uses_adjusted_close=uses_adjusted_map,
        )

    @classmethod
    def from_adjusted_csv(
        cls,
        csv_path: Path | str,
        *,
        tickers: Sequence[str] | None = None,
        date_column: str = "date",
        risk_free_column: str | None = None,
        risk_free_mode: Literal["daily_return", "annual_pct", "price"] = "daily_return",
        trading_days: int = 252,
        start_date: str | None = None,
        end_date: str | None = None,
        max_entries: int | None = None,
        anomaly_threshold: float = ANOMALY_RETURN_THRESHOLD,
    ) -> AlignedStockDataset:
        """Load a multi-column dividend-/split-adjusted close CSV with optional risk-free series.

        Expected format: header row containing ``date_column`` (default ``"date"``) in
        ``YYYY-MM-DD`` format plus one column per ticker (and optional ``risk_free_column``).
        """
        if max_entries is not None and max_entries < 2:
            raise ValueError(f"max_entries must be at least 2 when specified, got {max_entries}.")
        if risk_free_mode not in {"daily_return", "annual_pct", "price"}:
            raise ValueError(
                "risk_free_mode must be 'daily_return', 'annual_pct', or 'price', "
                f"got {risk_free_mode!r}."
            )
        if trading_days < 1:
            raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Adjusted CSV dataset not found: {path}")

        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file {path} is empty or missing a header row.")

            fieldnames = [col.strip() for col in reader.fieldnames]
            if date_column not in fieldnames:
                raise ValueError(
                    f"CSV file {path} missing date column {date_column!r}; found {fieldnames!r}."
                )
            if risk_free_column is not None and risk_free_column not in fieldnames:
                raise ValueError(
                    f"CSV file {path} missing risk_free_column {risk_free_column!r}; "
                    f"found {fieldnames!r}."
                )

            excluded = {date_column}
            if risk_free_column is not None:
                excluded.add(risk_free_column)

            if tickers is None:
                selected_cols = [col for col in fieldnames if col not in excluded]
            else:
                selected_cols = [t.strip() for t in tickers]
                missing = [col for col in selected_cols if col not in fieldnames]
                if missing:
                    raise ValueError(f"Tickers {missing!r} not found in CSV header {fieldnames!r}.")

            if not selected_cols:
                raise ValueError(f"No asset columns selected from CSV file {path}.")
            normalized_tickers = tuple(col.upper() for col in selected_cols)
            if len(set(normalized_tickers)) != len(normalized_tickers):
                raise ValueError(f"Duplicate tickers in selection: {selected_cols!r}.")

            raw_rows: dict[str, dict[str, str]] = {}
            for row in reader:
                date_val = (row.get(date_column) or "").strip()
                if not date_val:
                    raise ValueError(f"Empty date encountered in CSV file {path}.")
                if date_val in raw_rows:
                    raise ValueError(f"Duplicate date {date_val!r} in CSV file {path}.")
                raw_rows[date_val] = row

        sorted_dates = sorted(raw_rows.keys())
        if start_date is not None:
            sorted_dates = [d for d in sorted_dates if d >= start_date]
        if end_date is not None:
            sorted_dates = [d for d in sorted_dates if d <= end_date]
        if max_entries is not None:
            sorted_dates = sorted_dates[-max_entries:]

        if len(sorted_dates) < 2:
            raise ValueError(
                f"CSV file {path} has fewer than 2 rows after filtering "
                f"(found {len(sorted_dates)})."
            )

        price_dates = tuple(sorted_dates)
        return_dates = tuple(sorted_dates[1:])
        aligned_prices: dict[str, tuple[float, ...]] = {}
        aligned_returns: dict[str, tuple[float, ...]] = {}
        all_anomalies: list[PriceAnomaly] = []

        for col, ticker in zip(selected_cols, normalized_tickers, strict=True):
            prices_list: list[float] = []
            for d in price_dates:
                raw_val = raw_rows[d].get(col)
                if raw_val is None or raw_val.strip() == "":
                    raise ValueError(f"Missing price for {ticker} on {d} in {path}.")
                try:
                    price = float(raw_val)
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric price {raw_val!r} for {ticker} on {d} in {path}."
                    ) from exc
                if not math.isfinite(price) or price <= 0.0:
                    raise ValueError(f"Invalid price {price!r} for {ticker} on {d} in {path}.")
                prices_list.append(price)

            ticker_prices = tuple(prices_list)
            ticker_returns = tuple(
                (ticker_prices[idx] - ticker_prices[idx - 1]) / ticker_prices[idx - 1]
                for idx in range(1, len(ticker_prices))
            )
            aligned_prices[ticker] = ticker_prices
            aligned_returns[ticker] = ticker_returns
            all_anomalies.extend(
                detect_anomalous_returns(
                    price_dates,
                    ticker_prices,
                    ticker=ticker,
                    threshold=anomaly_threshold,
                )
            )

        rf_returns: tuple[float, ...] | None = None
        if risk_free_column is not None:
            rf_raw: list[float] = []
            for d in price_dates:
                raw_rf = raw_rows[d].get(risk_free_column)
                if raw_rf is None or raw_rf.strip() == "":
                    raise ValueError(
                        f"Missing risk-free value for {risk_free_column!r} on {d} in {path}."
                    )
                try:
                    val = float(raw_rf)
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric risk-free value {raw_rf!r} on {d} in {path}."
                    ) from exc
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite risk-free value {val!r} on {d} in {path}.")
                rf_raw.append(val)

            if risk_free_mode == "price":
                if any(v <= 0.0 for v in rf_raw):
                    raise ValueError(
                        f"Risk-free price column {risk_free_column!r} must be strictly positive."
                    )
                rf_returns = tuple(
                    (rf_raw[idx] - rf_raw[idx - 1]) / rf_raw[idx - 1]
                    for idx in range(1, len(rf_raw))
                )
            elif risk_free_mode == "annual_pct":
                # Use prior-close yield rf_raw[:-1] known when entering holding period (t-1, t].
                rf_returns = tuple(
                    ((1.0 + v / 100.0) ** (1.0 / float(trading_days)) - 1.0)
                    if (1.0 + v / 100.0) > 0.0
                    else 0.0
                    for v in rf_raw[:-1]
                )
            else:
                # Use prior-close known daily cash accrual entering holding period (t-1, t].
                rf_returns = tuple(rf_raw[:-1])

        n_periods = len(return_dates)
        return_matrix = tuple(
            tuple(aligned_returns[ticker][t] for ticker in normalized_tickers)
            for t in range(n_periods)
        )

        return cls(
            tickers=normalized_tickers,
            price_dates=price_dates,
            dates=return_dates,
            prices=aligned_prices,
            returns=aligned_returns,
            return_matrix=return_matrix,
            anomalies=tuple(all_anomalies),
            uses_adjusted_close={ticker: True for ticker in normalized_tickers},
            risk_free_returns=rf_returns,
        )
