"""Command-line interface for running ML Portfolio Risk Manager benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.reporting.main_report import DATASETS, DEFAULT_OUTPUT_DIR, run_benchmark_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portfolio-risk-manager",
        description=(
            "Run strictly causal Online Convex Optimization (OCO) and bandit "
            "portfolio benchmarks with risk controls and significance tests."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS.keys(), "all"],
        default="all",
        help="Aligned stock universe to benchmark (default: all).",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=0.0,
        help="Transaction cost in basis points per 100%% one-way turnover (default: 0.0).",
    )
    parser.add_argument(
        "--mc-trials",
        type=int,
        default=500,
        help="Number of Monte Carlo random-choice baseline trials (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bandit and Monte Carlo reproducibility (default: 42).",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Override maximum number of aligned price dates loaded per dataset.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing cached <TICKER>_stock_data.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where headed CSV reports and summary_report.json are written.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run benchmarks in memory without writing CSV or JSON files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print structured JSON benchmark summary to stdout.",
    )
    return parser


def _format_pct(value: float | None) -> str:
    if value is None:
        return "   n/a"
    return f"{value * 100.0:+6.2f}%"


def _format_num(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "  n/a"
    return f"{value:{6}.{decimals}f}"


def _format_table(summary: dict[str, Any], *, output_dir: Path | None = None) -> str:
    lines: list[str] = []
    for ds_name, ds_data in summary["datasets"].items():
        header = (
            f"=== Dataset: {ds_name} "
            f"({len(ds_data['tickers'])} stocks | {ds_data['start_date']} -> {ds_data['end_date']} "
            f"| {ds_data['n_periods']} days | cost={ds_data['cost_bps']:.1f} bps "
            f"| MC median={ds_data['mc_median_return'] * 100.0:+.2f}%) ==="
        )
        lines.append(header)
        lines.append(
            f"{'Strategy':<28} {'CumRet':>8} {'CAGR':>8} {'Vol':>7} {'Sharpe':>6} "
            f"{'MaxDD':>7} {'Turn':>6} {'p(EW)':>7} {'p(MC)':>7}"
        )
        lines.append("-" * 96)
        for strat in ds_data["strategies"]:
            lines.append(
                f"{strat['strategy_name']:<28} "
                f"{_format_pct(strat['cumulative_return']):>8} "
                f"{_format_pct(strat['cagr']):>8} "
                f"{strat['annualized_volatility'] * 100.0:6.2f}% "
                f"{_format_num(strat['sharpe_ratio']):>6} "
                f"{strat['max_drawdown'] * 100.0:6.2f}% "
                f"{strat['mean_daily_turnover'] * 100.0:5.2f}% "
                f"{_format_num(strat['paired_p_value_vs_ew'], 3):>7} "
                f"{_format_num(strat['mc_random_p_value'], 3):>7}"
            )
        lines.append("")
    if output_dir is not None:
        lines.append(f"Summary JSON written to: {output_dir / 'summary_report.json'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cost_bps < 0.0:
        parser.error("--cost-bps must be >= 0.")
    if args.mc_trials < 1:
        parser.error("--mc-trials must be >= 1.")
    if args.max_entries is not None and args.max_entries < 2:
        parser.error("--max-entries must be >= 2.")

    dataset_names = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    summary = run_benchmark_suite(
        dataset_names,
        cost_bps=args.cost_bps,
        mc_trials=args.mc_trials,
        seed=args.seed,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_entries=args.max_entries,
        write_outputs=not args.no_write,
    )

    if args.emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print(_format_table(summary, output_dir=None if args.no_write else args.output_dir))

    return 0


if __name__ == "__main__":
    sys.exit(main())
