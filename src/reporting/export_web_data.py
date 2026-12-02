"""Export compact JSON datasets powering the interactive web backtest explorer.

Uses Python stdlib only (zero external dependencies). Reads the headed CSV traces
and ``summary_report.json`` produced by ``python3 -m src.cli`` and writes a
compact, portable ``web/data/backtest_explorer.json`` bundle.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.data.api_calls import REPO_ROOT
from src.reporting.main_report import DEFAULT_OUTPUT_DIR

DEFAULT_WEB_DATA_PATH: Path = REPO_ROOT / "web" / "data" / "backtest_explorer.json"

DATASET_METADATA: dict[str, dict[str, str]] = {
    "increasing": {
        "short_label": "Bull / Tech (5)",
        "title": "Bull / Large-Cap Tech",
        "subtitle": "5 mega-cap tech equities across a sustained 4-year bull cycle",
    },
    "mixed": {
        "short_label": "Mixed / Bear (5)",
        "title": "Mixed / Bear Dispersion",
        "subtitle": "5 high-dispersion equities including prolonged drawdown regimes",
    },
    "big": {
        "short_label": "Multi-Regime (15)",
        "title": "Aligned Multi-Regime Universe",
        "subtitle": "15 equities intersected to an exact common trading calendar",
    },
}

STRATEGY_METADATA: dict[str, dict[str, Any]] = {
    "equal_weight": {
        "label": "Equal-Weight (1/N)",
        "short_label": "Equal-Weight",
        "family": "Baseline",
        "csv_template": "equal_weight_{ds}_stocks.csv",
        "featured": True,
        "dashed": True,
    },
    "ftl_best_asset": {
        "label": "FTL (Best Asset)",
        "short_label": "FTL Best",
        "family": "FTL",
        "csv_template": "ftl_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "ftl_simplex_bcrp": {
        "label": "FTL Simplex BCRP",
        "short_label": "FTL BCRP",
        "family": "FTL",
        "csv_template": "ftl_simplex_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "simplex_ftrl_entropic": {
        "label": "Simplex FTRL (Entropic)",
        "short_label": "FTRL-Ent",
        "family": "Simplex OCO",
        "csv_template": "simplex_ftrl_entropic_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "simplex_ftrl_euclidean": {
        "label": "Simplex FTRL (Euclidean)",
        "short_label": "FTRL-Euc",
        "family": "Simplex OCO",
        "csv_template": "simplex_ftrl_euclidean_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "exponentiated_gradient": {
        "label": "Exponentiated Gradient",
        "short_label": "EG (Helmbold)",
        "family": "Simplex OCO",
        "csv_template": "exponentiated_gradient_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "ftrl_opg": {
        "label": "FTRL-Proximal (OPG)",
        "short_label": "FTRL-OPG",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_{ds}_stocks_opg.csv",
        "featured": True,
        "dashed": False,
    },
    "ftrl_rda": {
        "label": "FTRL (RDA)",
        "short_label": "FTRL-RDA",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_{ds}_stocks_rda.csv",
        "featured": True,
        "dashed": False,
    },
    "ftrl_xiao_rda": {
        "label": "FTRL (Xiao-RDA)",
        "short_label": "Xiao-RDA",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_xiao_rda_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "ftrl_fobos": {
        "label": "FTRL (FOBOS / OPGD)",
        "short_label": "FOBOS",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_fobos_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "risk_managed_eg": {
        "label": "Risk-Managed EG",
        "short_label": "Risk-Mgd EG",
        "family": "Risk-Managed",
        "csv_template": "risk_managed_eg_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "risk_managed_ftrl_entropic": {
        "label": "Risk-Managed FTRL-Ent",
        "short_label": "Risk-Mgd FTRL",
        "family": "Risk-Managed",
        "csv_template": "risk_managed_ftrl_entropic_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "epsilon_greedy_0.1": {
        "label": "Epsilon-Greedy (e=0.1)",
        "short_label": "Eps-Greedy",
        "family": "Bandit",
        "csv_template": "epsilon_greedy_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
}


def _read_strategy_trace(
    input_dir: Path,
    dataset_name: str,
    strategy_name: str,
    decimals: int = 5,
) -> tuple[list[str], list[float]]:
    if strategy_name == "epsilon_greedy_0.1":
        sweep = _read_epsilon_sweep(input_dir, dataset_name, decimals=decimals)
        entry = sweep["0.1"]
        return entry["dates"], entry["cumulative_net_returns"]

    meta = STRATEGY_METADATA[strategy_name]
    csv_path = input_dir / str(meta["csv_template"]).format(ds=dataset_name)
    dates: list[str] = []
    cum_net: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            dates.append(row["date"])
            cum_net.append(round(float(row["cumulative_net_return"]), decimals))
    return dates, cum_net


def _read_epsilon_sweep(
    input_dir: Path,
    dataset_name: str,
    decimals: int = 5,
) -> dict[str, dict[str, Any]]:
    csv_path = input_dir / f"epsilon_greedy_{dataset_name}_stocks.csv"
    grouped_dates: dict[str, list[str]] = {}
    grouped_cum: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = f"{float(row['epsilon']):g}"
            grouped_dates.setdefault(key, []).append(row["date"])
            grouped_cum.setdefault(key, []).append(
                round(float(row["cumulative_net_return"]), decimals)
            )

    result: dict[str, dict[str, Any]] = {}
    for key in sorted(grouped_dates.keys(), key=float):
        series = grouped_cum[key]
        result[key] = {
            "epsilon": float(key),
            "dates": grouped_dates[key],
            "cumulative_net_returns": series,
            "final_return": series[-1] if series else 0.0,
        }
    return result


def build_web_explorer_payload(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    decimals: int = 5,
) -> dict[str, Any]:
    """Assemble the compact JSON payload consumed by ``web/app.js``."""
    src_dir = Path(input_dir)
    summary_path = src_dir / "summary_report.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Summary report not found at {summary_path}. "
            "Run `python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500` first."
        )

    with summary_path.open("r", encoding="utf-8") as handle:
        summary: dict[str, Any] = json.load(handle)

    datasets_out: dict[str, Any] = {}
    for ds_key, ds_raw in summary["datasets"].items():
        ds_meta = DATASET_METADATA.get(
            ds_key,
            {"short_label": ds_key.capitalize(), "title": ds_key.capitalize(), "subtitle": ""},
        )
        dates: list[str] = []
        traces: dict[str, list[float]] = {}
        strategies_summary: list[dict[str, Any]] = []

        for strat in ds_raw["strategies"]:
            s_name = str(strat["strategy_name"])
            if s_name not in STRATEGY_METADATA:
                continue
            s_dates, s_cum = _read_strategy_trace(src_dir, ds_key, s_name, decimals=decimals)
            if not dates:
                dates = s_dates
            traces[s_name] = s_cum
            strategies_summary.append(
                {
                    "id": s_name,
                    "label": STRATEGY_METADATA[s_name]["label"],
                    "short_label": STRATEGY_METADATA[s_name]["short_label"],
                    "family": STRATEGY_METADATA[s_name]["family"],
                    "featured": STRATEGY_METADATA[s_name]["featured"],
                    "dashed": STRATEGY_METADATA[s_name]["dashed"],
                    "cumulative_return": round(float(strat["cumulative_return"]), 6),
                    "cumulative_gross_return": round(float(strat["cumulative_gross_return"]), 6),
                    "cagr": round(float(strat["cagr"]), 6),
                    "annualized_volatility": round(float(strat["annualized_volatility"]), 6),
                    "sharpe_ratio": round(float(strat["sharpe_ratio"]), 4),
                    "sortino_ratio": round(float(strat["sortino_ratio"]), 4),
                    "max_drawdown": round(float(strat["max_drawdown"]), 6),
                    "calmar_ratio": round(float(strat["calmar_ratio"]), 4),
                    "var_95": round(float(strat["var_95"]), 6),
                    "cvar_95": round(float(strat["cvar_95"]), 6),
                    "mean_daily_turnover": round(float(strat["mean_daily_turnover"]), 6),
                    "total_cost_drag": round(float(strat["total_cost_drag"]), 6),
                    "regret_vs_best_stock": (
                        round(float(strat["regret_vs_best_stock"]), 6)
                        if strat["regret_vs_best_stock"] is not None
                        else None
                    ),
                    "paired_p_value_vs_ew": (
                        round(float(strat["paired_p_value_vs_ew"]), 4)
                        if strat["paired_p_value_vs_ew"] is not None
                        else None
                    ),
                    "mc_random_p_value": (
                        round(float(strat["mc_random_p_value"]), 4)
                        if strat["mc_random_p_value"] is not None
                        else None
                    ),
                }
            )

        sweep_raw = _read_epsilon_sweep(src_dir, ds_key, decimals=decimals)
        epsilon_sweep = [
            {
                "epsilon": entry["epsilon"],
                "final_return": round(float(entry["final_return"]), 6),
            }
            for entry in sweep_raw.values()
        ]

        datasets_out[ds_key] = {
            "id": ds_key,
            "short_label": ds_meta["short_label"],
            "title": ds_meta["title"],
            "subtitle": ds_meta["subtitle"],
            "tickers": list(ds_raw["tickers"]),
            "start_date": ds_raw["start_date"],
            "end_date": ds_raw["end_date"],
            "n_periods": int(ds_raw["n_periods"]),
            "cost_bps": float(ds_raw["cost_bps"]),
            "mc_trials": int(ds_raw["mc_trials"]),
            "mc_median_return": round(float(ds_raw["mc_median_return"]), 6),
            "mc_mean_return": round(float(ds_raw["mc_mean_return"]), 6),
            "dates": dates,
            "traces": traces,
            "strategies": strategies_summary,
            "epsilon_sweep": epsilon_sweep,
        }

    return {
        "schema_version": 1,
        "repo_url": "https://github.com/jsontm/ml_portfolio_risk_manager",
        "cost_bps": float(summary["cost_bps"]),
        "mc_trials": int(summary["mc_trials"]),
        "seed": int(summary["seed"]),
        "dataset_order": list(datasets_out.keys()),
        "datasets": datasets_out,
    }


def export_web_data(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_path: Path | str = DEFAULT_WEB_DATA_PATH,
    *,
    decimals: int = 5,
) -> Path:
    """Build and atomically write the compact JSON dataset for the interactive web chart."""
    payload = build_web_explorer_payload(input_dir=input_dir, decimals=decimals)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, separators=(",", ":"))
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export-web-data",
        description="Export compact JSON bundle for the interactive backtest web explorer.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory containing backtest CSVs and summary_report.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WEB_DATA_PATH,
        help="Destination path for backtest_explorer.json.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    written = export_web_data(input_dir=args.input_dir, output_path=args.output)
    print(f"Exported web explorer dataset: {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
