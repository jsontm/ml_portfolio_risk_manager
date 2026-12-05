"""Zero-dependency helper to fetch 2007-2026 liquid cross-asset ETF total-return CSVs.

Downloads split- and dividend-adjusted daily closes from Yahoo Finance's public
``v8/finance/chart`` JSON API (default, with ``query1``/``query2`` failover) or Stooq's
public CSV endpoint (``--source stooq``), pairs them with 3-month U.S. Treasury bill
yields (``DTB3`` from FRED with Yahoo ``^IRX`` fallback), intersects exact trading
calendars with DST-aware exchange dates, validates the dataset with
:meth:`AlignedStockDataset.from_adjusted_csv`, and writes a compact multi-column CSV
atomically to ``src/data/CSV/modern_regimes_etfs.csv``.

Usage:
    python3 scripts/fetch_modern_etfs.py --start-date 2007-01-01
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.json_functions import AlignedStockDataset  # noqa: E402

DEFAULT_ETFS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "TLT",
    "IEF",
    "GLD",
    "DBC",
    "VNQ",
)
ETF_UNIVERSES: dict[str, tuple[str, ...]] = {
    "core_9": DEFAULT_ETFS,
    "sector_11": (
        "XLK",
        "XLF",
        "XLV",
        "XLE",
        "XLI",
        "XLY",
        "XLP",
        "XLU",
        "XLB",
        "XLRE",
        "XLC",
    ),
    "global_macro_15": (
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "EEM",
        "TLT",
        "IEF",
        "SHY",
        "LQD",
        "HYG",
        "GLD",
        "SLV",
        "DBC",
        "VNQ",
        "UUP",
    ),
}
DEFAULT_OUTPUT_CSV: Path = REPO_ROOT / "src" / "data" / "CSV" / "modern_regimes_etfs.csv"
YAHOO_CHART_HOSTS: tuple[str, ...] = (
    "query1.finance.yahoo.com",
    "query2.finance.yahoo.com",
)
STOOQ_CSV_TEMPLATE = "https://stooq.com/q/d/l/?s={symbol}.us&i=d"
FRED_DTB3_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
YAHOO_TBILL_SYMBOL = "^IRX"
DEFAULT_USER_AGENT = "Mozilla/5.0"
DATE_CLIP_WARNING_DAYS = 14


def resolve_universe_output_path(
    universe: str,
    explicit_output: Path | None = None,
) -> Path:
    """Resolve non-colliding output CSV path for a named ETF research universe.

    ``core_9`` writes to ``src/data/CSV/modern_regimes_etfs.csv``; non-core research
    universes (``sector_11``, ``global_macro_15``) default to
    ``src/data/CSV/research_<universe>_etfs.csv`` so they never clobber the core web
    explorer dataset unless ``--output`` is explicitly overridden.
    """
    if universe not in ETF_UNIVERSES:
        valid = sorted(ETF_UNIVERSES.keys())
        raise ValueError(f"Unknown universe {universe!r}; expected one of {valid}.")
    if explicit_output is not None:
        return explicit_output
    if universe == "core_9":
        return DEFAULT_OUTPUT_CSV
    return REPO_ROOT / "src" / "data" / "CSV" / f"research_{universe}_etfs.csv"


def _download_text(
    url: str,
    *,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.5,
    user_agent: str = DEFAULT_USER_AGENT,
    accept: str = "*/*",
) -> str:
    """Fetch UTF-8 text from *url* with bounded exponential-backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": user_agent, "Accept": accept},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return str(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(backoff_seconds * (2**attempt))
    raise RuntimeError(
        f"Failed to download {url} after {max_retries} attempts: {last_exc}"
    ) from last_exc


def _build_yahoo_chart_url(
    ticker: str,
    *,
    start_date: str,
    end_date: str | None = None,
    host: str = YAHOO_CHART_HOSTS[0],
) -> str:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    # Pad start by 5 days so weekends/holidays never clip the earliest requested date.
    period1 = int((start_dt - timedelta(days=5)).timestamp())
    if end_date is not None:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        period2 = int((end_dt + timedelta(days=2)).timestamp())
    else:
        period2 = int(time.time()) + 86_400

    quoted_symbol = urllib.parse.quote(ticker, safe="")
    query = urllib.parse.urlencode(
        {
            "period1": str(period1),
            "period2": str(period2),
            "interval": "1d",
            "events": "div|split",
            "includeAdjustedClose": "true",
        }
    )
    return f"https://{host}/v8/finance/chart/{quoted_symbol}?{query}"


def _resolve_yahoo_tz(meta: Mapping[str, Any]) -> tuple[ZoneInfo | None, int]:
    """Resolve exchange ZoneInfo (DST-aware) or fall back to fixed Yahoo gmtoffset."""
    raw_offset = meta.get("gmtoffset", 0) if isinstance(meta, Mapping) else 0
    gmt_offset = int(raw_offset) if isinstance(raw_offset, (int, float)) else 0
    tz_name = meta.get("exchangeTimezoneName") if isinstance(meta, Mapping) else None
    if isinstance(tz_name, str) and tz_name.strip():
        try:
            return ZoneInfo(tz_name.strip()), gmt_offset
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            pass
    return None, gmt_offset


def _format_yahoo_bar_date(ts: int, tz: ZoneInfo | None, gmt_offset: int) -> str:
    """Convert a Yahoo daily bar Unix timestamp to its DST-accurate exchange calendar date."""
    if tz is not None:
        return datetime.fromtimestamp(ts, tz=tz).strftime("%Y-%m-%d")
    return datetime.fromtimestamp(ts + gmt_offset, tz=timezone.utc).strftime("%Y-%m-%d")


def _parse_yahoo_chart_json(raw_json: str, ticker: str) -> dict[str, float]:
    """Parse split-/dividend-adjusted daily closes from Yahoo Finance v8 chart JSON."""
    try:
        payload: dict[str, Any] = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        preview = raw_json.strip()[:120].replace("\n", " ")
        raise RuntimeError(f"Non-JSON Yahoo Finance payload for {ticker}: {preview!r}") from exc

    chart = payload.get("chart")
    if chart is None or not isinstance(chart, dict):
        raise RuntimeError(f"Malformed Yahoo Finance payload for {ticker}: missing 'chart'.")
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance error for {ticker}: {chart['error']!r}")

    results = chart.get("result")
    if not results or not isinstance(results, list) or not isinstance(results[0], dict):
        raise RuntimeError(f"Empty Yahoo Finance result set for {ticker}.")

    first = results[0]
    timestamps = first.get("timestamp")
    indicators = first.get("indicators")
    if (
        timestamps is None
        or indicators is None
        or not isinstance(timestamps, list)
        or not isinstance(indicators, dict)
    ):
        raise RuntimeError(f"Missing timestamps or indicators in Yahoo payload for {ticker}.")

    adj_blocks = indicators.get("adjclose")
    quote_blocks = indicators.get("quote")
    price_series: list[Any] | None = None
    if (
        isinstance(adj_blocks, list)
        and adj_blocks
        and isinstance(adj_blocks[0], dict)
        and isinstance(adj_blocks[0].get("adjclose"), list)
    ):
        price_series = adj_blocks[0]["adjclose"]
    elif (
        isinstance(quote_blocks, list)
        and quote_blocks
        and isinstance(quote_blocks[0], dict)
        and isinstance(quote_blocks[0].get("close"), list)
    ):
        price_series = quote_blocks[0]["close"]

    if price_series is None:
        raise RuntimeError(f"Missing adjclose/close array in Yahoo payload for {ticker}.")

    meta = first.get("meta", {})
    tz, gmt_offset = _resolve_yahoo_tz(meta if isinstance(meta, Mapping) else {})

    prices: dict[str, float] = {}
    for ts, raw_val in zip(timestamps, price_series, strict=False):
        if ts is None or raw_val is None:
            continue
        price = float(raw_val)
        if not math.isfinite(price) or price <= 0.0:
            continue
        date_str = _format_yahoo_bar_date(int(ts), tz, gmt_offset)
        prices[date_str] = price

    if len(prices) < 2:
        raise RuntimeError(
            f"Insufficient Yahoo Finance data downloaded for {ticker} ({len(prices)} rows)."
        )
    return prices


def _fetch_yahoo_series(
    ticker: str,
    *,
    start_date: str,
    end_date: str | None = None,
) -> dict[str, float]:
    """Fetch adjusted closes for *ticker* trying query1 then query2 Yahoo mirrors."""
    last_exc: Exception | None = None
    for host in YAHOO_CHART_HOSTS:
        url = _build_yahoo_chart_url(
            ticker,
            start_date=start_date,
            end_date=end_date,
            host=host,
        )
        try:
            text = _download_text(url, accept="application/json")
            return _parse_yahoo_chart_json(text, ticker)
        except RuntimeError as exc:
            last_exc = exc
    raise RuntimeError(f"All Yahoo Finance mirrors failed for {ticker}: {last_exc}") from last_exc


def _parse_stooq_close(csv_text: str, ticker: str) -> dict[str, float]:
    stripped = csv_text.strip()
    lower = stripped.lower()
    if (
        not stripped
        or "exceeded" in lower
        or "no data" in lower
        or lower.startswith("<html")
        or lower.startswith("<!doctype")
    ):
        preview = stripped[:120].replace("\n", " ")
        raise RuntimeError(
            f"Invalid or rate-limited Stooq payload for {ticker}: {preview!r} "
            "(try default --source yahoo)."
        )

    reader = csv.DictReader(io.StringIO(stripped))
    if (
        reader.fieldnames is None
        or "Date" not in reader.fieldnames
        or "Close" not in reader.fieldnames
    ):
        raise RuntimeError(
            f"Unexpected Stooq CSV header for {ticker}: {reader.fieldnames!r}"
        )

    prices: dict[str, float] = {}
    for row in reader:
        date_val = (row.get("Date") or "").strip()
        close_val = (row.get("Close") or "").strip()
        if not date_val or not close_val:
            continue
        price = float(close_val)
        if price > 0.0:
            prices[date_val] = price
    if len(prices) < 2:
        raise RuntimeError(f"Insufficient Stooq data downloaded for {ticker} ({len(prices)} rows).")
    return prices


def _parse_fred_dtb3(csv_text: str) -> dict[str, float]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rates: dict[str, float] = {}
    for row in reader:
        date_val = (row.get("observation_date") or row.get("DATE") or "").strip()
        val_str = (row.get("DTB3") or "").strip()
        if not date_val or not val_str or val_str == ".":
            continue
        val = float(val_str)
        if not math.isfinite(val):
            continue
        # Clamp tiny negative T-bill prints (e.g. March 2020 -0.02%) to 0.0% floor for Yahoo parity.
        rates[date_val] = max(0.0, val)
    if not rates:
        raise RuntimeError("No valid FRED DTB3 observations found in downloaded payload.")
    return rates


def _parse_yahoo_yield_json(raw_json: str, symbol: str = YAHOO_TBILL_SYMBOL) -> dict[str, float]:
    """Parse annualized percentage yield quotes (e.g., ``^IRX`` 13-week T-bill) from Yahoo v8."""
    try:
        payload: dict[str, Any] = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        preview = raw_json.strip()[:120].replace("\n", " ")
        raise RuntimeError(f"Non-JSON Yahoo yield payload for {symbol}: {preview!r}") from exc

    chart = payload.get("chart")
    if chart is None or not isinstance(chart, dict):
        raise RuntimeError(f"Malformed Yahoo yield payload for {symbol}: missing 'chart'.")
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {chart['error']!r}")

    results = chart.get("result")
    if not results or not isinstance(results, list) or not isinstance(results[0], dict):
        raise RuntimeError(f"Empty Yahoo yield result set for {symbol}.")

    first = results[0]
    timestamps = first.get("timestamp")
    indicators = first.get("indicators")
    if (
        timestamps is None
        or indicators is None
        or not isinstance(timestamps, list)
        or not isinstance(indicators, dict)
    ):
        raise RuntimeError(f"Missing timestamps or indicators in Yahoo payload for {symbol}.")

    quote_blocks = indicators.get("quote")
    adj_blocks = indicators.get("adjclose")
    series: list[Any] | None = None
    if (
        isinstance(quote_blocks, list)
        and quote_blocks
        and isinstance(quote_blocks[0], dict)
        and isinstance(quote_blocks[0].get("close"), list)
    ):
        series = quote_blocks[0]["close"]
    elif (
        isinstance(adj_blocks, list)
        and adj_blocks
        and isinstance(adj_blocks[0], dict)
        and isinstance(adj_blocks[0].get("adjclose"), list)
    ):
        series = adj_blocks[0]["adjclose"]

    if series is None:
        raise RuntimeError(f"Missing close/adjclose array in Yahoo yield payload for {symbol}.")

    meta = first.get("meta", {})
    tz, gmt_offset = _resolve_yahoo_tz(meta if isinstance(meta, Mapping) else {})

    rates: dict[str, float] = {}
    for ts, raw_val in zip(timestamps, series, strict=False):
        if ts is None or raw_val is None:
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        # Clamp tiny negative T-bill prints (e.g. March 2020 -0.02%) to 0.0% floor.
        date_str = _format_yahoo_bar_date(int(ts), tz, gmt_offset)
        rates[date_str] = max(0.0, val)

    if not rates:
        raise RuntimeError(f"No valid Yahoo yield observations found for {symbol}.")
    return rates


def _fetch_yahoo_yield_series(
    *,
    start_date: str,
    end_date: str | None = None,
    symbol: str = YAHOO_TBILL_SYMBOL,
) -> dict[str, float]:
    last_exc: Exception | None = None
    for host in YAHOO_CHART_HOSTS:
        url = _build_yahoo_chart_url(
            symbol,
            start_date=start_date,
            end_date=end_date,
            host=host,
        )
        try:
            text = _download_text(url, accept="application/json")
            return _parse_yahoo_yield_json(text, symbol)
        except RuntimeError as exc:
            last_exc = exc
    raise RuntimeError(f"All Yahoo Finance mirrors failed for {symbol}: {last_exc}") from last_exc


def _fetch_risk_free_series(
    *,
    start_date: str,
    end_date: str | None = None,
    rf_source: Literal["auto", "fred", "yahoo"] = "auto",
) -> tuple[dict[str, float], str]:
    """Fetch daily annualized 3-month Treasury yields from FRED DTB3 or Yahoo ``^IRX``."""
    if rf_source == "fred":
        return _parse_fred_dtb3(_download_text(FRED_DTB3_CSV_URL)), "fred:DTB3"
    if rf_source == "yahoo":
        return _fetch_yahoo_yield_series(start_date=start_date, end_date=end_date), "yahoo:^IRX"

    # Auto mode: fast FRED probe (10s, 1 attempt) with seamless Yahoo ^IRX fallback.
    try:
        fred_text = _download_text(FRED_DTB3_CSV_URL, timeout=10.0, max_retries=1)
        return _parse_fred_dtb3(fred_text), "fred:DTB3"
    except RuntimeError as exc:
        print(
            f"Notice: FRED DTB3 unavailable ({exc}); falling back to Yahoo {YAHOO_TBILL_SYMBOL}.",
            file=sys.stderr,
        )
        return _fetch_yahoo_yield_series(start_date=start_date, end_date=end_date), "yahoo:^IRX"


def _align_risk_free_series(
    common_dates: Sequence[str],
    raw_rf: dict[str, float],
) -> dict[str, float]:
    """Align FRED DTB3 / Yahoo ^IRX daily annualized yields strictly causally (forward-fill only).

    Refuses to backfill future yields onto earlier dates if ``raw_rf`` starts after
    ``common_dates[0]``.
    """
    if not common_dates:
        return {}
    sorted_rf_dates = sorted(raw_rf.keys())
    if not sorted_rf_dates:
        raise RuntimeError("Risk-free yield series is empty; cannot align to ETF dates.")
    first_date = common_dates[0]
    if sorted_rf_dates[0] > first_date:
        raise RuntimeError(
            f"Risk-free yield series starts on {sorted_rf_dates[0]}, after earliest ETF date "
            f"{first_date}; refusing to backfill future yields."
        )

    seed_rate = raw_rf[sorted_rf_dates[0]]
    for rf_d in sorted_rf_dates:
        if rf_d <= first_date:
            seed_rate = raw_rf[rf_d]
        else:
            break

    aligned: dict[str, float] = {}
    last_rate = seed_rate
    for d in common_dates:
        if d in raw_rf:
            last_rate = raw_rf[d]
        aligned[d] = last_rate
    return aligned


def _count_existing_csv_rows(csv_path: Path) -> int:
    """Return number of non-header data rows in an existing CSV file (0 if unreadable)."""
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)  # skip header
            return sum(1 for row in reader if row)
    except OSError:
        return 0


def fetch_and_write_modern_etfs(
    *,
    tickers: Sequence[str] = DEFAULT_ETFS,
    start_date: str = "2007-01-01",
    end_date: str | None = None,
    output_path: Path = DEFAULT_OUTPUT_CSV,
    include_fred_rf: bool = True,
    source: Literal["yahoo", "stooq"] = "yahoo",
    rf_source: Literal["auto", "fred", "yahoo"] = "auto",
    request_delay: float = 0.35,
    force: bool = False,
) -> Path:
    """Download, align, validate, and atomically write the cross-asset ETF CSV."""
    if source not in {"yahoo", "stooq"}:
        raise ValueError(f"source must be 'yahoo' or 'stooq', got {source!r}.")
    if rf_source not in {"auto", "fred", "yahoo"}:
        raise ValueError(f"rf_source must be 'auto', 'fred', or 'yahoo', got {rf_source!r}.")

    clean_tickers = [t.strip().upper() for t in tickers]
    series_by_ticker: dict[str, dict[str, float]] = {}
    for idx, ticker in enumerate(clean_tickers):
        if idx > 0 and request_delay > 0.0:
            time.sleep(request_delay)
        if source == "yahoo":
            series_by_ticker[ticker] = _fetch_yahoo_series(
                ticker,
                start_date=start_date,
                end_date=end_date,
            )
        else:
            url = STOOQ_CSV_TEMPLATE.format(symbol=ticker.lower())
            series_by_ticker[ticker] = _parse_stooq_close(_download_text(url), ticker)

    common_dates = sorted(set.intersection(*(set(s.keys()) for s in series_by_ticker.values())))
    common_dates = [d for d in common_dates if d >= start_date]
    if end_date is not None:
        common_dates = [d for d in common_dates if d <= end_date]
    if len(common_dates) < 2:
        raise RuntimeError(
            f"Too few common trading dates ({len(common_dates)}) across {clean_tickers}."
        )

    if not force and output_path.is_file():
        existing_rows = _count_existing_csv_rows(output_path)
        if len(common_dates) < existing_rows:
            raise RuntimeError(
                f"Refusing to shrink existing CSV {output_path} from {existing_rows} rows to "
                f"{len(common_dates)} rows; pass --force to overwrite."
            )

    req_start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    first_common_dt = datetime.strptime(common_dates[0], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    clipped_days = (first_common_dt - req_start_dt).days
    if clipped_days > DATE_CLIP_WARNING_DAYS:
        bottlenecks = [
            f"{t} (starts {min(series_by_ticker[t].keys())})"
            for t in clean_tickers
            if min(series_by_ticker[t].keys()) >= common_dates[0]
        ]
        msg = (
            f"Calendar intersection clipped start date by {clipped_days} days "
            f"({start_date} -> {common_dates[0]}); bottleneck ticker(s): "
            f"{', '.join(bottlenecks) if bottlenecks else 'unknown'}."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"Warning: {msg}", file=sys.stderr)

    rf_by_date: dict[str, float] = {}
    rf_label = "none"
    if include_fred_rf:
        raw_rf, rf_label = _fetch_risk_free_series(
            start_date=start_date,
            end_date=end_date,
            rf_source=rf_source,
        )
        rf_by_date = _align_risk_free_series(common_dates, raw_rf)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["date", *clean_tickers] + (["RF_PCT_ANN"] if include_fred_rf else [])
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            for d in common_dates:
                row = [d] + [f"{series_by_ticker[t][d]:.6f}" for t in clean_tickers]
                if include_fred_rf:
                    row.append(f"{rf_by_date[d]:.4f}")
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        dataset = AlignedStockDataset.from_adjusted_csv(
            tmp_path,
            risk_free_column="RF_PCT_ANN" if include_fred_rf else None,
            risk_free_mode="annual_pct",
        )
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    print(
        f"Wrote validated dataset {output_path} ({source}, rf={rf_label}): "
        f"{dataset.n_assets} ETFs, {dataset.n_periods} return days "
        f"({dataset.start_date} -> {dataset.end_date})."
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch 2007-2026 liquid cross-asset ETF CSV + 3M T-bill yields."
    )
    parser.add_argument(
        "--universe",
        choices=sorted(ETF_UNIVERSES.keys()),
        default="core_9",
        help=(
            "Named ETF research universe preset: 'core_9' (default -> modern_regimes_etfs.csv), "
            "'sector_11' (11 SPDR sectors -> research_sector_11_etfs.csv), or "
            "'global_macro_15' (15 global macro ETFs -> research_global_macro_15_etfs.csv)."
        ),
    )
    parser.add_argument(
        "--source",
        choices=["yahoo", "stooq"],
        default="yahoo",
        help="ETF price provider: 'yahoo' (default, v8 chart adjclose) or 'stooq'.",
    )
    parser.add_argument(
        "--rf-source",
        choices=["auto", "fred", "yahoo"],
        default="auto",
        help="3M T-bill yield provider: 'auto' (FRED DTB3 -> Yahoo ^IRX), 'fred', or 'yahoo'.",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="Optional comma-separated U.S. ETF tickers overriding --universe.",
    )
    parser.add_argument("--start-date", default="2007-01-01", help="Earliest ISO date to retain.")
    parser.add_argument("--end-date", default=None, help="Optional latest ISO date to retain.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional output CSV path (default: modern_regimes_etfs.csv for core_9, "
            "or src/data/CSV/research_<universe>_etfs.csv for non-core universes)."
        ),
    )
    parser.add_argument(
        "--no-rf",
        action="store_true",
        help="Skip downloading 3-month Treasury bill rates.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.35,
        help="Polite delay in seconds between ticker requests (default: 0.35).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing CSV with fewer rows.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    tickers = (
        [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        if args.tickers is not None
        else list(ETF_UNIVERSES[args.universe])
    )
    output_path = resolve_universe_output_path(args.universe, args.output)
    fetch_and_write_modern_etfs(
        tickers=tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=output_path,
        include_fred_rf=not args.no_rf,
        source=args.source,
        rf_source=args.rf_source,
        request_delay=args.request_delay,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
