"""Zero-dependency helper to fetch 2015-2026 liquid cross-asset ETF total-return CSVs.

Downloads daily adjusted closes from Stooq's public CSV endpoint and 3-month U.S. Treasury
bill yields (``DTB3``) from FRED, intersects exact trading calendars, validates the dataset
with :meth:`AlignedStockDataset.from_adjusted_csv`, and writes a compact multi-column CSV
atomically to ``src/data/CSV/modern_regimes_etfs.csv``.

Usage:
    python3 scripts/fetch_modern_etfs.py --start-date 2015-01-01
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path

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
DEFAULT_OUTPUT_CSV: Path = REPO_ROOT / "src" / "data" / "CSV" / "modern_regimes_etfs.csv"
STOOQ_CSV_TEMPLATE = "https://stooq.com/q/d/l/?s={symbol}.us&i=d"
FRED_DTB3_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"


def _download_text(url: str, *, timeout: float = 30.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ml-portfolio-risk-manager/2.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return str(resp.read().decode("utf-8"))


def _parse_stooq_close(csv_text: str, ticker: str) -> dict[str, float]:
    reader = csv.DictReader(io.StringIO(csv_text))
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
    reader = csv.DictReader(io.StringIO(csv_text))
    rates: dict[str, float] = {}
    for row in reader:
        date_val = (row.get("observation_date") or row.get("DATE") or "").strip()
        val_str = (row.get("DTB3") or "").strip()
        if not date_val or not val_str or val_str == ".":
            continue
        rates[date_val] = float(val_str)
    return rates


def fetch_and_write_modern_etfs(
    *,
    tickers: Sequence[str] = DEFAULT_ETFS,
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    output_path: Path = DEFAULT_OUTPUT_CSV,
    include_fred_rf: bool = True,
) -> Path:
    """Download, align, validate, and atomically write the cross-asset ETF CSV."""
    clean_tickers = [t.strip().upper() for t in tickers]
    series_by_ticker: dict[str, dict[str, float]] = {}
    for ticker in clean_tickers:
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

    rf_by_date: dict[str, float] = {}
    if include_fred_rf:
        raw_rf = _parse_fred_dtb3(_download_text(FRED_DTB3_CSV_URL))
        last_rate = 0.0
        for d in common_dates:
            if d in raw_rf:
                last_rate = raw_rf[d]
            rf_by_date[d] = last_rate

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
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    # Validate output immediately with the repo's CSV loader.
    dataset = AlignedStockDataset.from_adjusted_csv(
        output_path,
        risk_free_column="RF_PCT_ANN" if include_fred_rf else None,
        risk_free_mode="annual_pct",
    )
    print(
        f"Wrote validated dataset {output_path}: {dataset.n_assets} ETFs, "
        f"{dataset.n_periods} return days ({dataset.start_date} -> {dataset.end_date})."
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch 2015-2026 liquid cross-asset ETF CSV + FRED 3M T-bill yields."
    )
    parser.add_argument(
        "--tickers",
        default=",".join(DEFAULT_ETFS),
        help="Comma-separated U.S. ETF tickers (default: 9 liquid cross-asset ETFs).",
    )
    parser.add_argument("--start-date", default="2015-01-01", help="Earliest ISO date to retain.")
    parser.add_argument("--end-date", default=None, help="Optional latest ISO date to retain.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_CSV}).",
    )
    parser.add_argument(
        "--no-rf",
        action="store_true",
        help="Skip downloading FRED DTB3 3-month Treasury bill rates.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    fetch_and_write_modern_etfs(
        tickers=tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=args.output,
        include_fred_rf=not args.no_rf,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
