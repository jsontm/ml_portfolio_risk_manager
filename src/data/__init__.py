"""Data loading, calendar alignment, and Alpha Vantage API access."""

from src.data.api_calls import (
    JSON_REQUEST,
    AlphaVantageError,
    AlphaVantageRateLimitError,
    fetch_daily_series,
    load_api_key,
)
from src.data.json_functions import (
    AlignedStockDataset,
    PriceAnomaly,
    StockInfo,
    detect_anomalous_returns,
)

__all__ = [
    "JSON_REQUEST",
    "AlignedStockDataset",
    "AlphaVantageError",
    "AlphaVantageRateLimitError",
    "PriceAnomaly",
    "StockInfo",
    "detect_anomalous_returns",
    "fetch_daily_series",
    "load_api_key",
]
