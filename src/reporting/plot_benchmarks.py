"""Generate static Matplotlib benchmark comparison charts for README and reporting.

Matplotlib is an optional visualization dependency (``pip install '.[viz]'``); core
algorithms and CLI backtesting retain zero external runtime dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from src.data.api_calls import REPO_ROOT
from src.reporting.export_web_data import STRATEGY_METADATA
from src.reporting.main_report import DEFAULT_OUTPUT_DIR

DEFAULT_IMAGES_DIR: Path = REPO_ROOT / "docs" / "images"

DATASETS: list[tuple[str, str]] = [
    ("increasing", "Bull / Large-Cap Tech (5 stocks, 999d)"),
    ("mixed", "Mixed / Bear Dispersion (5 stocks, 949d)"),
    ("big", "Aligned Multi-Regime Universe (15 stocks, 949d)"),
]

FAMILY_COLORS: dict[str, str] = {
    "Baseline": "#334155",
    "FTL": "#d97706",
    "Simplex OCO": "#2563eb",
    "FTRL Predictor": "#7c3aed",
    "Risk-Managed": "#059669",
    "Bandit": "#dc2626",
}


def _import_matplotlib() -> tuple[Any, Any, Any, Any]:
    try:
        import matplotlib
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mtick
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to generate static benchmark charts. "
            "Install optional visualization dependencies with `pip install '.[viz]'`."
        ) from exc
    matplotlib.use("Agg")
    return matplotlib, plt, mdates, mtick


def _setup_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "legend.frameon": True,
            "legend.facecolor": "#f8fafc",
            "legend.edgecolor": "#cbd5e1",
            "legend.fontsize": 8.8,
        }
    )


def _load_summary(input_dir: Path) -> dict[str, Any]:
    summary_path = input_dir / "summary_report.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Summary report not found at {summary_path}. "
            "Run `python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500` first."
        )
    with summary_path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
        return data


def _load_epsilon_sweep(
    input_dir: Path,
    dataset: str,
) -> dict[float, tuple[list[datetime], list[float]]]:
    csv_path = input_dir / f"epsilon_greedy_{dataset}_stocks.csv"
    grouped_dates: dict[float, list[datetime]] = {}
    grouped_cum: dict[float, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            eps = float(row["epsilon"])
            grouped_dates.setdefault(eps, []).append(datetime.strptime(row["date"], "%Y-%m-%d"))
            grouped_cum.setdefault(eps, []).append(float(row["cumulative_net_return"]))
    return {eps: (grouped_dates[eps], grouped_cum[eps]) for eps in sorted(grouped_dates.keys())}


def _load_backtest_trace(
    input_dir: Path,
    dataset: str,
    strategy: str,
) -> tuple[list[datetime], list[float]]:
    if strategy == "epsilon_greedy_0.1":
        return _load_epsilon_sweep(input_dir, dataset)[0.1]
    template = str(STRATEGY_METADATA[strategy]["csv_template"])
    csv_path = input_dir / template.format(ds=dataset)
    dates: list[datetime] = []
    cum_net: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            dates.append(datetime.strptime(row["date"], "%Y-%m-%d"))
            cum_net.append(float(row["cumulative_net_return"]))
    return dates, cum_net


def _compute_drawdown_pct(cum_returns: Sequence[float]) -> list[float]:
    peak = 1.0
    drawdowns: list[float] = []
    for cum_r in cum_returns:
        wealth = 1.0 + cum_r
        peak = max(peak, wealth)
        drawdowns.append((wealth / peak - 1.0) * 100.0 if peak > 0.0 else -100.0)
    return drawdowns


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num <= 1:
        return [start]
    step = (stop - start) / float(num - 1)
    return [start + step * i for i in range(num)]


def plot_cumulative_returns(
    summary: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    *,
    dpi: int = 200,
) -> Path:
    _, plt, mdates, mtick = _import_matplotlib()
    _setup_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=dpi)
    featured: list[tuple[str, str, str, float, float]] = [
        ("equal_weight", "#1e293b", "--", 2.2, 0.95),
        ("ftl_simplex_bcrp", "#d97706", "-", 2.1, 0.95),
        ("exponentiated_gradient", "#2563eb", "-", 2.2, 0.95),
        ("simplex_ftrl_euclidean", "#0891b2", "-.", 1.8, 0.9),
        ("ftrl_opg", "#7c3aed", "-", 1.6, 0.85),
        ("ftrl_rda", "#db2777", ":", 1.8, 0.9),
        ("ftrl_fobos", "#4f46e5", "--", 1.5, 0.8),
        ("risk_managed_eg", "#059669", "-", 2.3, 0.98),
        ("epsilon_greedy_0.1", "#dc2626", "-", 1.7, 0.88),
    ]

    for ax, (ds_key, ds_title) in zip(axes, DATASETS, strict=True):
        ds_meta = summary["datasets"][ds_key]
        mc_med = float(ds_meta["mc_median_return"]) * 100.0
        dates: list[datetime] = []

        for strat, color, ls, lw, alpha in featured:
            dates, cum_net = _load_backtest_trace(input_dir, ds_key, strat)
            ax.plot(
                dates,
                [val * 100.0 for val in cum_net],
                label=STRATEGY_METADATA[strat]["label"],
                color=color,
                linestyle=ls,
                linewidth=lw,
                alpha=alpha,
            )

        ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle="-", alpha=0.6)
        ax.axhline(
            mc_med,
            color="#94a3b8",
            linewidth=1.2,
            linestyle=":",
            label="Monte Carlo Random Median" if ds_key == "increasing" else "_nolegend_",
        )

        if dates:
            if ds_key == "increasing":
                mc_x = dates[int(len(dates) * 0.97)]
                mc_ha = "right"
                mc_dy = -14
            else:
                mc_x = dates[int(len(dates) * 0.03)]
                mc_ha = "left"
                mc_dy = 7
            ax.annotate(
                f"MC Random Median ({mc_med:+.1f}%)",
                xy=(mc_x, mc_med),
                xytext=(0, mc_dy),
                textcoords="offset points",
                ha=mc_ha,
                fontsize=8,
                color="#475569",
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#f8fafc",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.95,
                },
            )

        ax.set_title(ds_title, pad=10)
        ax.set_ylabel("Cumulative Net Return (%)" if ds_key == "increasing" else "")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.3,
        handlelength=2.2,
    )
    cost_bps = float(summary.get("cost_bps", 10.0))
    fig.suptitle(
        f"Cumulative Net Return Comparison Across Market Regimes "
        f"({cost_bps:g} bps One-Way Cost, Strictly Causal)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.93))
    out = output_dir / "cumulative_returns_comparison.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_drawdowns(
    summary: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    *,
    dpi: int = 200,
) -> Path:
    _, plt, mdates, mtick = _import_matplotlib()
    _setup_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), dpi=dpi, sharey=True)
    dd_strats: list[tuple[str, str, str, float]] = [
        ("equal_weight", "#1e293b", "--", 2.0),
        ("ftl_best_asset", "#d97706", "-", 1.7),
        ("exponentiated_gradient", "#2563eb", "-", 1.8),
        ("risk_managed_eg", "#059669", "-", 2.4),
        ("epsilon_greedy_0.1", "#dc2626", "-", 1.6),
    ]

    for ax, (ds_key, ds_title) in zip(axes, DATASETS, strict=True):
        strat_metrics = {
            s["strategy_name"]: s for s in summary["datasets"][ds_key]["strategies"]
        }
        for strat, color, ls, lw in dd_strats:
            dates, cum_net = _load_backtest_trace(input_dir, ds_key, strat)
            dd = _compute_drawdown_pct(cum_net)
            ax.plot(
                dates,
                dd,
                label=STRATEGY_METADATA[strat]["label"],
                color=color,
                linestyle=ls,
                linewidth=lw,
                alpha=0.92,
            )
            if strat == "risk_managed_eg":
                ax.fill_between(dates, dd, 0.0, color=color, alpha=0.14)

        ax.axhline(
            -15.0,
            color="#0f766e",
            linewidth=1.2,
            linestyle=":",
            label=(
                "Drawdown Circuit-Breaker Trigger (-15%)"
                if ds_key == "increasing"
                else "_nolegend_"
            ),
        )

        ew_dd = float(strat_metrics["equal_weight"]["max_drawdown"]) * 100.0
        rm_dd = float(strat_metrics["risk_managed_eg"]["max_drawdown"]) * 100.0
        eg_dd = float(strat_metrics["epsilon_greedy_0.1"]["max_drawdown"]) * 100.0
        box_text = (
            f"Max Drawdown\n"
            f"• Risk-Managed EG: -{rm_dd:.1f}%\n"
            f"• Equal-Weight:    -{ew_dd:.1f}%\n"
            f"• Epsilon-Greedy:  -{eg_dd:.1f}%"
        )
        ax.text(
            0.03,
            0.05,
            box_text,
            transform=ax.transAxes,
            fontsize=8.3,
            va="bottom",
            ha="left",
            family="DejaVu Sans Mono",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#f8fafc",
                "edgecolor": "#cbd5e1",
                "alpha": 0.94,
            },
        )

        ax.set_title(ds_title, pad=10)
        ax.set_ylabel("Underwater Drawdown (%)" if ds_key == "increasing" else "")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.set_ylim(-68, 3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.5,
    )
    fig.suptitle(
        "Underwater Drawdown Curves & Risk Overlay Protection "
        "(35% Cap, 15% Vol Target, 15% DD Brake)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.93))
    out = output_dir / "drawdown_and_risk_controls.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_risk_return_frontier(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int = 200,
) -> Path:
    _, plt, _, mtick = _import_matplotlib()
    _setup_style(plt)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=dpi)
    label_targets: dict[str, dict[str, tuple[str, tuple[int, int]]]] = {
        "increasing": {
            "equal_weight": ("Equal-Weight", (-82, -14)),
            "ftl_simplex_bcrp": ("FTL BCRP", (-64, 8)),
            "ftl_best_asset": ("FTL Best", (-64, -14)),
            "exponentiated_gradient": ("EG", (10, 8)),
            "ftrl_opg": ("FTRL-OPG", (10, -12)),
            "ftrl_fobos": ("FOBOS", (10, -1)),
            "risk_managed_eg": ("Risk-Mgd EG", (10, 6)),
            "risk_managed_ftrl_entropic": ("Risk-Mgd FTRL", (10, -14)),
            "epsilon_greedy_0.1": ("Eps-Greedy", (-72, 8)),
        },
        "mixed": {
            "equal_weight": ("Equal-Weight", (-84, 8)),
            "ftl_best_asset": ("FTL Best", (10, 6)),
            "ftl_simplex_bcrp": ("FTL BCRP", (-68, -14)),
            "exponentiated_gradient": ("EG", (-24, 10)),
            "ftrl_opg": ("FTRL-OPG / RDA", (-102, -12)),
            "ftrl_fobos": ("FOBOS", (10, -12)),
            "risk_managed_eg": ("Risk-Mgd EG / FTRL", (10, 4)),
            "epsilon_greedy_0.1": ("Eps-Greedy", (-74, 8)),
        },
        "big": {
            "equal_weight": ("Equal-Weight", (-84, -14)),
            "ftl_best_asset": ("FTL Best", (-68, 8)),
            "ftl_simplex_bcrp": ("FTL BCRP", (-68, -14)),
            "simplex_ftrl_euclidean": ("FTRL-Euc / EG", (10, 8)),
            "ftrl_opg": ("FTRL-OPG / RDA", (10, -12)),
            "ftrl_fobos": ("FOBOS", (10, 2)),
            "risk_managed_eg": ("Risk-Mgd EG", (12, 10)),
            "risk_managed_ftrl_entropic": ("Risk-Mgd FTRL", (-14, -24)),
            "epsilon_greedy_0.1": ("Eps-Greedy", (-74, 10)),
        },
    }

    for ax, (ds_key, ds_title) in zip(axes, DATASETS, strict=True):
        strats = summary["datasets"][ds_key]["strategies"]
        vols = [float(s["annualized_volatility"]) * 100.0 for s in strats]
        cagrs = [float(s["cagr"]) * 100.0 for s in strats]
        x_min, x_max = min(vols) - 3.5, max(vols) + 4.5
        y_min, y_max = min(cagrs) - 5.5, max(cagrs) + 5.5

        x_grid = _linspace(max(1.0, x_min), x_max, 100)
        for sr in (0.5, 1.0, 1.5):
            y_ray = [sr * x for x in x_grid]
            if any(y_min <= y <= y_max for y in y_ray):
                ax.plot(x_grid, y_ray, color="#cbd5e1", linestyle="--", linewidth=0.9, zorder=1)
                idx_label = int(len(x_grid) * (0.48 if ds_key == "big" else 0.62))
                if y_min + 1.0 <= y_ray[idx_label] <= y_max - 1.5:
                    ax.text(
                        x_grid[idx_label],
                        y_ray[idx_label] + 0.5,
                        f"SR={sr:.1f}",
                        fontsize=7.5,
                        color="#94a3b8",
                        ha="center",
                    )

        ax.axhline(0.0, color="#94a3b8", linewidth=0.9, zorder=1)
        ax.axvline(15.0, color="#10b981", linewidth=1.1, linestyle=":", alpha=0.8, zorder=1)
        ax.text(
            15.3,
            y_max - 0.8,
            "15% Vol Target",
            fontsize=7.5,
            color="#059669",
            rotation=90,
            va="top",
        )

        for s in strats:
            name = str(s["strategy_name"])
            fam = str(STRATEGY_METADATA[name]["family"])
            vol = float(s["annualized_volatility"]) * 100.0
            cagr = float(s["cagr"]) * 100.0
            mdd = float(s["max_drawdown"]) * 100.0
            marker = "D" if name == "equal_weight" else "o"
            size = 55.0 + mdd * 2.8
            ax.scatter(
                vol,
                cagr,
                s=size,
                color=FAMILY_COLORS[fam],
                marker=marker,
                edgecolors="#ffffff",
                linewidths=1.1,
                alpha=0.92,
                zorder=4,
            )
            if name in label_targets[ds_key]:
                lbl, offset = label_targets[ds_key][name]
                ax.annotate(
                    lbl,
                    xy=(vol, cagr),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1e293b",
                    arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
                    zorder=5,
                )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(ds_title, pad=10)
        ax.set_xlabel("Annualized Volatility (%)")
        ax.set_ylabel("CAGR (%)" if ds_key == "increasing" else "")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="D" if fam == "Baseline" else "o",
            color="w",
            label=fam,
            markerfacecolor=color,
            markersize=8.5,
        )
        for fam, color in FAMILY_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.015),
        title="Strategy Family (marker area proportional to Max Drawdown)",
        title_fontsize=8.8,
    )
    cost_bps = float(summary.get("cost_bps", 10.0))
    fig.suptitle(
        f"Risk-Return Frontier Across All 13 Strategies "
        f"(Annualized Volatility vs. CAGR, {cost_bps:g} bps Cost)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.93))
    out = output_dir / "risk_return_frontier.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_metrics_and_turnover_breakdown(
    summary: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    *,
    dpi: int = 200,
) -> Path:
    _, plt, _, mtick = _import_matplotlib()
    _setup_style(plt)

    fig = plt.figure(figsize=(18, 10.6), dpi=dpi)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1.05], hspace=0.38, wspace=0.45)

    top_axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
    ]
    strategy_order = [
        str(s["strategy_name"]) for s in summary["datasets"]["increasing"]["strategies"]
    ]
    y_pos = list(range(len(strategy_order)))

    for ax_idx, (ax, (ds_key, _ds_title)) in enumerate(zip(top_axes, DATASETS, strict=True)):
        by_name = {str(s["strategy_name"]): s for s in summary["datasets"][ds_key]["strategies"]}
        sharpes = [float(by_name[name]["sharpe_ratio"]) for name in strategy_order]
        colors = [
            FAMILY_COLORS[str(STRATEGY_METADATA[name]["family"])] for name in strategy_order
        ]
        ew_sharpe = float(by_name["equal_weight"]["sharpe_ratio"])

        bars = ax.barh(y_pos, sharpes, color=colors, height=0.68, alpha=0.9, edgecolor="#ffffff")
        ax.axvline(ew_sharpe, color="#1e293b", linestyle="--", linewidth=1.2)
        ax.axvline(0.0, color="#94a3b8", linewidth=0.8)

        for bar, val in zip(bars, sharpes, strict=True):
            offset = 0.03 if val >= 0 else -0.03
            ha = "left" if val >= 0 else "right"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.2f}",
                va="center",
                ha=ha,
                fontsize=7.8,
                color="#1e293b",
            )

        ax.set_yticks(y_pos)
        if ax_idx == 0:
            ax.set_yticklabels(
                [str(STRATEGY_METADATA[n]["label"]) for n in strategy_order],
                fontsize=8.5,
            )
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        x_lo = min(-0.65, min(sharpes) - 0.18) if min(sharpes) < 0 else 0.0
        x_hi = max(sharpes) + 0.24
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Sharpe Ratio (Net)")
        ax.set_title(f"Sharpe Ratio — {ds_key.capitalize()}", pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_cost = fig.add_subplot(gs[1, 0:3])
    big_strats = summary["datasets"]["big"]["strategies"]
    big_sorted = sorted(big_strats, key=lambda s: float(s["total_cost_drag"]), reverse=True)
    names_cost = [str(STRATEGY_METADATA[str(s["strategy_name"])]["label"]) for s in big_sorted]
    gross_pct = [float(s["cumulative_gross_return"]) * 100.0 for s in big_sorted]
    net_pct = [float(s["cumulative_return"]) * 100.0 for s in big_sorted]
    turn_pct = [float(s["mean_daily_turnover"]) * 100.0 for s in big_sorted]
    y_c = list(range(len(big_sorted)))

    cost_bps = float(summary.get("cost_bps", 10.0))
    ax_cost.barh(
        [y - 0.18 for y in y_c],
        gross_pct,
        height=0.34,
        color="#93c5fd",
        label="Gross Cum. Return (%)",
    )
    ax_cost.barh(
        [y + 0.18 for y in y_c],
        net_pct,
        height=0.34,
        color="#1d4ed8",
        label=f"Net Cum. Return ({cost_bps:g} bps)",
    )
    ax_cost.axvline(0.0, color="#64748b", linewidth=0.9)

    for idx, (g_val, n_val, t_val) in enumerate(zip(gross_pct, net_pct, turn_pct, strict=True)):
        drag = g_val - n_val
        x_anchor = max(g_val, n_val, 0.0) + 1.8
        ax_cost.text(
            x_anchor,
            idx,
            f"drag: -{drag:.1f}pp | turn: {t_val:.2f}%/d",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#334155",
        )

    ax_cost.set_yticks(y_c)
    ax_cost.set_yticklabels(names_cost, fontsize=8.3)
    ax_cost.invert_yaxis()
    ax_cost.set_xlim(min(net_pct) - 8, max(gross_pct) + 52)
    ax_cost.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_cost.set_xlabel("Cumulative Return (%) — Sorted by Transaction-Cost Drag")
    ax_cost.set_title(
        f"Transaction-Cost Drag & Daily Turnover (15-Stock 'Big' Universe, {cost_bps:g} bps)",
        pad=10,
    )
    ax_cost.legend(loc="upper right", fontsize=8.2)
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)

    ax_eps = fig.add_subplot(gs[1, 3:6])
    ds_colors = {"increasing": "#2563eb", "mixed": "#dc2626", "big": "#059669"}
    ds_markers = {"increasing": "o", "mixed": "s", "big": "^"}
    for ds_key, _ds_title in DATASETS:
        sweep = _load_epsilon_sweep(input_dir, ds_key)
        epsilons = sorted(sweep.keys())
        finals = [sweep[e][1][-1] * 100.0 for e in epsilons]
        ew_final = next(
            float(s["cumulative_return"]) * 100.0
            for s in summary["datasets"][ds_key]["strategies"]
            if s["strategy_name"] == "equal_weight"
        )
        ax_eps.plot(
            epsilons,
            finals,
            marker=ds_markers[ds_key],
            markersize=7.5,
            linewidth=2.2,
            color=ds_colors[ds_key],
            label=f"Eps-Greedy ({ds_key})",
        )
        ax_eps.axhline(
            ew_final,
            color=ds_colors[ds_key],
            linestyle=":",
            linewidth=1.2,
            alpha=0.75,
            label=f"EW ({ds_key}: {ew_final:+.1f}%)",
        )
        for e_val, f_val in zip(epsilons, finals, strict=True):
            dy = -14 if (ds_key == "increasing" and abs(e_val - 0.4) < 1e-6) else 8
            if ds_key == "mixed":
                dy = 8 if f_val > -70 else -14
            elif ds_key == "big" and abs(e_val - 0.5) < 1e-6:
                dy = -15
            ax_eps.annotate(
                f"{f_val:+.0f}%",
                xy=(e_val, f_val),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                color=ds_colors[ds_key],
                fontweight="bold",
            )

    ax_eps.axhline(0.0, color="#64748b", linewidth=0.9, alpha=0.6)
    ax_eps.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax_eps.set_ylim(-108, 255)
    ax_eps.set_xlabel("Exploration Rate (epsilon)")
    ax_eps.set_ylabel("Net Cumulative Return (%)")
    ax_eps.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_eps.set_title(
        f"Epsilon-Greedy Exploration Sensitivity vs. Equal-Weight ({cost_bps:g} bps Cost)",
        pad=10,
    )
    ax_eps.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax_eps.spines["top"].set_visible(False)
    ax_eps.spines["right"].set_visible(False)

    fig.suptitle(
        "Risk-Adjusted Performance, Transaction-Cost Drag, and Exploration Sensitivity",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.06)
    out = output_dir / "metrics_and_turnover_breakdown.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def generate_all_charts(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_dir: Path | str = DEFAULT_IMAGES_DIR,
    *,
    dpi: int = 200,
) -> list[Path]:
    """Generate all four static Matplotlib comparison charts from backtest outputs."""
    src_dir = Path(input_dir)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_summary(src_dir)

    return [
        plot_cumulative_returns(summary, src_dir, dst_dir, dpi=dpi),
        plot_drawdowns(summary, src_dir, dst_dir, dpi=dpi),
        plot_risk_return_frontier(summary, dst_dir, dpi=dpi),
        plot_metrics_and_turnover_breakdown(summary, src_dir, dst_dir, dpi=dpi),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plot-benchmarks",
        description="Regenerate static Matplotlib benchmark comparison PNGs from backtest CSVs.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory containing backtest CSVs and summary_report.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Destination directory for generated PNG images (default: docs/images).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output PNG resolution in DPI (default: 200).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dpi < 72:
        parser.error("--dpi must be >= 72.")

    generated = generate_all_charts(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    for path in generated:
        print(f"Generated chart: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
