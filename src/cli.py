"""Command-line interface for running ML Portfolio Risk Manager benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from src.model.portfolio_oco import PortfolioStrategy
from src.reporting.attribution import format_attribution_report
from src.reporting.capacity import (
    DEFAULT_CAPACITY_STRATEGIES,
    format_capacity_report,
    run_capacity_sweep,
)
from src.reporting.main_report import (
    DATASETS,
    DEFAULT_OUTPUT_DIR,
    MODERN_REGIMES_KEY,
    available_datasets,
    build_default_strategies,
    load_named_dataset,
    run_benchmark_suite,
)
from src.reporting.metrics import CostModel
from src.reporting.walk_forward import format_walk_forward_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portfolio-risk-manager",
        description=(
            "Run strictly causal Online Convex Optimization (OCO), bandit, and conformal "
            "portfolio benchmarks with risk controls and multiple-testing inference."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS.keys(), MODERN_REGIMES_KEY, "all"],
        default="all",
        help="Aligned asset universe to benchmark (default: all available).",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "legacy"],
        default="all",
        help="Strategy suite to run: 'all' (31 v6 strategies) or 'legacy' (13 v1 strategies).",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=0.0,
        help="Transaction cost in basis points per 100%% one-way turnover (default: 0.0).",
    )
    parser.add_argument(
        "--cost-sweep",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of cost bps presets (e.g., '0,10,25,50'). "
            "Overrides --cost-bps and runs each cost regime sequentially."
        ),
    )
    parser.add_argument(
        "--spread-vol-mult",
        type=float,
        default=0.0,
        help=(
            "Optional causal vol-scaled half-spread multiplier c_spr in "
            "sum_i c_spr * sigma_{t,i} * |dw_{t,i}| (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--impact-vol-mult",
        type=float,
        default=0.0,
        help=(
            "Optional square-root market impact multiplier c_imp in "
            "sum_i c_imp * sigma_{t,i} * sqrt(AUM/ADV_i) * |dw_{t,i}|^(3/2) (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--aum-to-adv",
        type=float,
        default=0.01,
        help=(
            "Default portfolio AUM / ADV participation ratio for square-root impact "
            "(default: 0.01)."
        ),
    )
    parser.add_argument(
        "--execution-lag",
        type=int,
        default=0,
        help="Trading-day signal-to-execution delay ablation (default: 0).",
    )
    parser.add_argument(
        "--include-cash-asset",
        action="store_true",
        help=(
            "Opt-in ablation: append dataset risk-free series as explicit TBILL_3M asset d+1 "
            "(requires a dataset with risk_free_returns, e.g., modern_regimes)."
        ),
    )
    parser.add_argument(
        "--pbo-report",
        action="store_true",
        help=(
            "Compute Combinatorially Symmetric Cross-Validation (CSCV) Probability of "
            "Backtest Overfitting (PBO) and guarded MinBTL per dataset."
        ),
    )
    parser.add_argument(
        "--walk-forward-report",
        action="store_true",
        help=(
            "Run single-pass Selection-Cutoff Embargo Walk-Forward CV with exact "
            "drifted fold-switch transaction cost repricing."
        ),
    )
    parser.add_argument(
        "--wf-train-days",
        type=int,
        default=None,
        help=(
            "Minimum training window in trading days for --walk-forward-report "
            "(default: 504 on >=2,000d datasets, 252 otherwise)."
        ),
    )
    parser.add_argument(
        "--wf-test-days",
        type=int,
        default=None,
        help=(
            "Out-of-sample fold length in trading days for --walk-forward-report "
            "(default: 252 on >=2,000d datasets, 126 otherwise)."
        ),
    )
    parser.add_argument(
        "--wf-embargo-days",
        type=int,
        default=21,
        help="Temporal selection-cutoff embargo gap in trading days (default: 21).",
    )
    parser.add_argument(
        "--wf-metric",
        choices=["sharpe", "calmar", "return"],
        default="sharpe",
        help="In-sample selection metric for --walk-forward-report (default: sharpe).",
    )
    parser.add_argument(
        "--wf-window-mode",
        choices=["expanding", "rolling"],
        default="expanding",
        help="Training window mode for --walk-forward-report (default: expanding).",
    )
    parser.add_argument(
        "--wf-top-m",
        type=int,
        default=1,
        help="Number of top IS strategies blended equally per OOS fold (default: 1).",
    )
    parser.add_argument(
        "--attribution-report",
        action="store_true",
        help=(
            "Run multi-factor excess-return OLS attribution with symmetrized Bartlett "
            "Newey-West HAC standard errors (macro ETFs on modern_regimes, causal style "
            "factors on equity universes)."
        ),
    )
    parser.add_argument(
        "--capacity-report",
        action="store_true",
        help=(
            "Run a nonlinear microstructure capacity curve sweep across AUM/ADV participation "
            "(0.1%%..10%%) and execution lag (0d vs 1d) with >10%% ADV liquidity warnings."
        ),
    )
    parser.add_argument(
        "--capacity-strategies",
        type=str,
        default=None,
        help=(
            "Optional comma-separated strategy keys for --capacity-report, or 'all' "
            "(default: 10 representative low-to-high turnover strategies)."
        ),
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
        "--modern-etfs-csv",
        type=Path,
        default=None,
        help=(
            "Optional path to modern cross-asset ETF CSV "
            "(default: src/data/CSV/modern_regimes_etfs.csv)."
        ),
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


def _format_pbo_section(ds_name: str, pbo_report: dict[str, Any]) -> str:
    cscv = pbo_report.get("cscv")
    if cscv is None:
        reason = pbo_report.get("skipped_reason", "unavailable")
        return f"--- CSCV PBO ({ds_name}): skipped ({reason}) ---"
    min_btl = pbo_report.get("min_btl") or {}
    raw_k = min_btl.get("min_btl_years_raw_k")
    neff_y = min_btl.get("min_btl_years_neff")
    obs_y = min_btl.get("observed_years")
    raw_str = f"{raw_k:.2f}y" if isinstance(raw_k, (int, float)) else "n/a"
    neff_str = f"{neff_y:.2f}y" if isinstance(neff_y, (int, float)) else "n/a (N_eff<2)"
    obs_str = f"{obs_y:.2f}y" if isinstance(obs_y, (int, float)) else "n/a"
    winners = cscv.get("top_is_winners") or []
    top_w = ", ".join(f"{w['strategy']} ({w['share'] * 100:.0f}%)" for w in winners[:3])
    return "\n".join(
        [
            f"--- CSCV PBO & MinBTL ({ds_name}, S={cscv['n_blocks']}, "
            f"{cscv['n_splits']} splits, K={cscv['n_strategies']}, n={cscv['n_obs']}d) ---",
            f"  PBO={cscv['pbo'] * 100:.1f}% | mean_logit={cscv['mean_logit']:+.3f} | "
            f"IS/OOS rank_corr={cscv['is_oos_rank_corr']:+.3f} | "
            f"MinBTL(K)={raw_str} vs obs={obs_str} | MinBTL(N_eff)={neff_str}",
            f"  Top IS Winners: {top_w or 'n/a'}",
            f"  Note: {cscv['caveat']}",
        ]
    )


def _format_table(summary: dict[str, Any], *, output_dir: Path | None = None) -> str:
    lines: list[str] = []
    for ds_name, ds_data in summary["datasets"].items():
        n_eff = None
        if ds_data["strategies"]:
            n_eff = ds_data["strategies"][0].get("effective_trials")
        neff_str = f" | N_eff={n_eff:.2f}" if isinstance(n_eff, (int, float)) else ""
        rf_str = " | RF=3M T-Bill" if ds_data.get("has_risk_free") else ""
        lag_val = ds_data.get("execution_lag", 0)
        lag_str = f" | lag={lag_val}d" if lag_val else ""
        cash_str = " | +TBILL_3M" if ds_data.get("include_cash_asset") else ""
        micro_str = " | microstructure" if ds_data.get("cost_model") else ""
        header = (
            f"=== Dataset: {ds_name} "
            f"({len(ds_data['tickers'])} assets | {ds_data['start_date']} -> {ds_data['end_date']} "
            f"| {ds_data['n_periods']} days | cost={ds_data['cost_bps']:.1f} bps"
            f"{micro_str}{lag_str}{cash_str}{rf_str}{neff_str} "
            f"| MC median={ds_data['mc_median_return'] * 100.0:+.2f}%) ==="
        )
        lines.append(header)
        lines.append(
            f"{'Strategy':<28} {'CumRet':>8} {'CAGR':>8} {'Vol':>7} {'Sharpe':>6} "
            f"{'DSR':>6} {'MaxDD':>7} {'Turn':>6} {'pHAC':>7} {'qBH':>7} "
            f"{'E-Val':>7} {'q(eBH)':>7} {'p(MC)':>7}"
        )
        lines.append("-" * 128)
        for strat in ds_data["strategies"]:
            lines.append(
                f"{strat['strategy_name']:<28} "
                f"{_format_pct(strat['cumulative_return']):>8} "
                f"{_format_pct(strat['cagr']):>8} "
                f"{strat['annualized_volatility'] * 100.0:6.2f}% "
                f"{_format_num(strat['sharpe_ratio']):>6} "
                f"{_format_num(strat.get('deflated_sharpe_ratio'), 2):>6} "
                f"{strat['max_drawdown'] * 100.0:6.2f}% "
                f"{strat['mean_daily_turnover'] * 100.0:5.2f}% "
                f"{_format_num(strat.get('newey_west_p_value_vs_ew'), 3):>7} "
                f"{_format_num(strat.get('bh_q_value_vs_ew'), 3):>7} "
                f"{_format_num(strat.get('e_value_vs_ew'), 2):>7} "
                f"{_format_num(strat.get('ebh_q_value_vs_ew'), 3):>7} "
                f"{_format_num(strat['mc_random_p_value'], 3):>7}"
            )
        if ds_data.get("pbo_report") is not None:
            lines.append(_format_pbo_section(ds_name, ds_data["pbo_report"]))
        if ds_data.get("walk_forward_report") is not None:
            lines.append(format_walk_forward_report(ds_data["walk_forward_report"]))
        if ds_data.get("attribution_report") is not None:
            lines.append(format_attribution_report(ds_data["attribution_report"]))
        lines.append("")
    if output_dir is not None:
        lines.append(f"Summary JSON written to: {output_dir / 'summary_report.json'}")
    return "\n".join(lines)


def _parse_cost_sweep(raw: str) -> list[float]:
    values: list[float] = []
    for item in raw.split(","):
        text = item.strip()
        if not text:
            continue
        val = float(text)
        if val < 0.0:
            raise ValueError(f"Cost bps values must be >= 0, got {val!r}.")
        values.append(val)
    if not values:
        raise ValueError("--cost-sweep must contain at least one non-negative number.")
    return values


def _build_cost_model(args: argparse.Namespace, linear_bps: float) -> CostModel | None:
    if args.spread_vol_mult == 0.0 and args.impact_vol_mult == 0.0:
        return None
    return CostModel(
        linear_bps=linear_bps,
        half_spread_vol_mult=args.spread_vol_mult,
        impact_vol_mult=args.impact_vol_mult,
        aum_to_adv=args.aum_to_adv,
    )


def _build_capacity_factories(
    *,
    seed: int,
    base_cost_bps: float,
    suite: str,
    selected_raw: str | None,
) -> list[tuple[str, Callable[[], PortfolioStrategy]]]:
    suite_lit: Literal["all", "legacy"] = "legacy" if suite == "legacy" else "all"
    probe = build_default_strategies(seed=seed, cost_bps=base_cost_bps, suite=suite_lit)
    available_keys = [key for key, _ in probe]
    if selected_raw is None:
        chosen = [k for k in DEFAULT_CAPACITY_STRATEGIES if k in available_keys]
    elif selected_raw.strip().lower() == "all":
        chosen = available_keys
    else:
        requested = [s.strip() for s in selected_raw.split(",") if s.strip()]
        unknown = [k for k in requested if k not in available_keys]
        if unknown:
            raise ValueError(
                f"Unknown --capacity-strategies keys {unknown!r}; available: {available_keys}."
            )
        chosen = requested

    factories: list[tuple[str, Callable[[], PortfolioStrategy]]] = []
    for target_key in chosen:
        def _make_factory(k: str = target_key) -> PortfolioStrategy:
            for key, strat in build_default_strategies(
                seed=seed, cost_bps=base_cost_bps, suite=suite_lit
            ):
                if key == k:
                    return strat
            raise KeyError(k)

        factories.append((target_key, _make_factory))
    return factories


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cost_bps < 0.0:
        parser.error("--cost-bps must be >= 0.")
    if args.spread_vol_mult < 0.0:
        parser.error("--spread-vol-mult must be >= 0.")
    if args.impact_vol_mult < 0.0:
        parser.error("--impact-vol-mult must be >= 0.")
    if args.aum_to_adv < 0.0:
        parser.error("--aum-to-adv must be >= 0.")
    if args.execution_lag < 0:
        parser.error("--execution-lag must be >= 0.")
    if args.mc_trials < 1:
        parser.error("--mc-trials must be >= 1.")
    if args.max_entries is not None and args.max_entries < 2:
        parser.error("--max-entries must be >= 2.")
    if args.wf_train_days is not None and args.wf_train_days < 20:
        parser.error("--wf-train-days must be >= 20.")
    if args.wf_test_days is not None and args.wf_test_days < 20:
        parser.error("--wf-test-days must be >= 20.")
    if args.wf_embargo_days < 0:
        parser.error("--wf-embargo-days must be >= 0.")
    if args.wf_top_m < 1:
        parser.error("--wf-top-m must be >= 1.")

    dataset_names = (
        available_datasets(modern_etfs_csv=args.modern_etfs_csv)
        if args.dataset == "all"
        else [args.dataset]
    )

    if args.cost_sweep is not None:
        try:
            bps_list = _parse_cost_sweep(args.cost_sweep)
        except ValueError as exc:
            parser.error(str(exc))

        sweep_payload: dict[str, Any] = {
            "cost_sweep_bps": bps_list,
            "execution_lag": args.execution_lag,
            "include_cash_asset": args.include_cash_asset,
            "suite": args.suite,
            "runs": {},
        }
        for bps in bps_list:
            sub_dir = args.output_dir / f"bps_{bps:g}"
            run_summary = run_benchmark_suite(
                dataset_names,
                cost_bps=bps,
                cost_model=_build_cost_model(args, bps),
                execution_lag=args.execution_lag,
                include_cash_asset=args.include_cash_asset,
                mc_trials=args.mc_trials,
                seed=args.seed,
                suite=args.suite,
                data_dir=args.data_dir,
                modern_etfs_csv=args.modern_etfs_csv,
                output_dir=sub_dir,
                max_entries=args.max_entries,
                write_outputs=not args.no_write,
                include_pbo=args.pbo_report,
                include_walk_forward=args.walk_forward_report,
                wf_train_days=args.wf_train_days,
                wf_test_days=args.wf_test_days,
                wf_embargo_days=args.wf_embargo_days,
                wf_metric=args.wf_metric,
                wf_window_mode=args.wf_window_mode,
                wf_top_m=args.wf_top_m,
                include_attribution=args.attribution_report,
            )
            sweep_payload["runs"][f"{bps:g}"] = run_summary
            if not args.emit_json:
                print(_format_table(run_summary, output_dir=None if args.no_write else sub_dir))

        if args.emit_json:
            print(json.dumps(sweep_payload, indent=2))
        return 0

    summary = run_benchmark_suite(
        dataset_names,
        cost_bps=args.cost_bps,
        cost_model=_build_cost_model(args, args.cost_bps),
        execution_lag=args.execution_lag,
        include_cash_asset=args.include_cash_asset,
        mc_trials=args.mc_trials,
        seed=args.seed,
        suite=args.suite,
        data_dir=args.data_dir,
        modern_etfs_csv=args.modern_etfs_csv,
        output_dir=args.output_dir,
        max_entries=args.max_entries,
        write_outputs=not args.no_write,
        include_pbo=args.pbo_report,
        include_walk_forward=args.walk_forward_report,
        wf_train_days=args.wf_train_days,
        wf_test_days=args.wf_test_days,
        wf_embargo_days=args.wf_embargo_days,
        wf_metric=args.wf_metric,
        wf_window_mode=args.wf_window_mode,
        wf_top_m=args.wf_top_m,
        include_attribution=args.attribution_report,
    )

    cap_tables: list[str] = []
    if args.capacity_report:
        cap_base_bps = args.cost_bps if args.cost_bps > 0.0 else 5.0
        cap_spread = args.spread_vol_mult if args.spread_vol_mult > 0.0 else 0.25
        cap_impact = args.impact_vol_mult if args.impact_vol_mult > 0.0 else 0.5
        try:
            factories = _build_capacity_factories(
                seed=args.seed,
                base_cost_bps=cap_base_bps,
                suite=args.suite,
                selected_raw=args.capacity_strategies,
            )
        except ValueError as exc:
            parser.error(str(exc))
        cap_reports: dict[str, Any] = {}
        for ds_name in dataset_names:
            ds = load_named_dataset(
                ds_name,
                data_dir=args.data_dir,
                modern_etfs_csv=args.modern_etfs_csv,
                max_entries=args.max_entries,
            )
            if args.include_cash_asset:
                ds = ds.with_cash_asset()
            rep = run_capacity_sweep(
                ds,
                factories,
                dataset_name=ds_name,
                base_cost_bps=cap_base_bps,
                spread_vol_mult=cap_spread,
                impact_vol_mult=cap_impact,
            )
            cap_reports[ds_name] = rep.to_dict()
            cap_tables.append(format_capacity_report(rep))
        summary["capacity_reports"] = cap_reports

    if args.emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print(_format_table(summary, output_dir=None if args.no_write else args.output_dir))
        for tbl in cap_tables:
            print(tbl)

    return 0


if __name__ == "__main__":
    sys.exit(main())
