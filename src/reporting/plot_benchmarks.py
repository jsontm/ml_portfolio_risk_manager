"""Generate static Matplotlib benchmark comparison charts for README and reporting.

Matplotlib is an optional visualization dependency (``pip install '.[viz]'``); core
algorithms and CLI backtesting retain zero external runtime dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from src.data.api_calls import REPO_ROOT
from src.reporting.export_web_data import DATASET_METADATA, STRATEGY_METADATA
from src.reporting.main_report import DEFAULT_OUTPUT_DIR

DEFAULT_IMAGES_DIR: Path = REPO_ROOT / "docs" / "images"

DEFAULT_DATASET_ORDER: tuple[str, ...] = ("increasing", "mixed", "big", "modern_regimes")

FAMILY_COLORS: dict[str, str] = {
    "Baseline": "#334155",
    "FTL": "#d97706",
    "Simplex OCO": "#2563eb",
    "Modern OPS": "#ea580c",
    "Risk Parity": "#0891b2",
    "Trend & Regime": "#0284c7",
    "Long-Short": "#c026d3",
    "Meta-Allocator": "#9333ea",
    "FTRL Predictor": "#7c3aed",
    "Friction-Aware": "#e11d48",
    "Risk-Managed": "#059669",
    "Conformal Risk": "#0d9488",
    "Bandit": "#dc2626",
}

FRONTIER_PRIORITY_STRATEGIES: tuple[str, ...] = (
    "composite_lb_ftrl",
    "block_ram",
    "ls_tsmom",
    "tsmom_vol_scaled",
    "bocpd_schur",
    "contextual_meta",
    "online_schur",
    "vb_ftrl",
    "dynamic_lb_ftrl",
    "online_erc",
    "aci_cvar_eg",
    "equal_weight",
    "fixed_share_adahedge",
    "risk_managed_eg",
    "log_barrier_ftrl",
    "damped_ons",
    "aci_risk_eg",
    "turnover_reg_ftrl_opg",
    "ftl_simplex_bcrp",
    "epsilon_greedy_0.1",
)

MODERN_CRISIS_BANDS: tuple[tuple[str, datetime, datetime, str], ...] = (
    ("2008 GFC", datetime(2008, 9, 1), datetime(2009, 3, 31), "#ef4444"),
    ("2020 COVID", datetime(2020, 2, 19), datetime(2020, 6, 30), "#f97316"),
    ("2022 Rates", datetime(2022, 1, 3), datetime(2022, 12, 30), "#8b5cf6"),
)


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
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "legend.frameon": True,
            "legend.facecolor": "#f8fafc",
            "legend.edgecolor": "#cbd5e1",
            "legend.fontsize": 8.6,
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


def _is_etf_dataset(ds_key: str, base_title: str) -> bool:
    return ds_key == "modern_regimes" or "etf" in ds_key.lower() or "etf" in base_title.lower()


def resolve_datasets(
    summary: dict[str, Any],
    datasets: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Resolve ordered ``(dataset_key, formatted_title)`` pairs present in *summary*."""
    available: dict[str, Any] = summary.get("datasets", {})
    if datasets:
        keys = [k for k in datasets if k in available]
        missing = [k for k in datasets if k not in available]
        if missing:
            raise ValueError(
                f"Requested dataset(s) not found in summary_report.json: {missing}. "
                f"Available: {list(available.keys())}"
            )
    else:
        ordered = [k for k in DEFAULT_DATASET_ORDER if k in available]
        extras = [k for k in available if k not in ordered]
        keys = ordered + extras

    if not keys:
        raise ValueError("No datasets available in summary_report.json to plot.")

    resolved: list[tuple[str, str]] = []
    for ds_key in keys:
        ds_meta = available[ds_key]
        meta_cfg = DATASET_METADATA.get(ds_key, {})
        base_title = str(meta_cfg.get("title", ds_key.replace("_", " ").title()))
        n_tickers = len(ds_meta.get("tickers", []))
        n_periods = int(ds_meta.get("n_periods", 0))
        asset_noun = "ETFs" if _is_etf_dataset(ds_key, base_title) else "stocks"
        subtitle_bits = []
        if n_tickers > 0:
            subtitle_bits.append(f"{n_tickers} {asset_noun}")
        if n_periods > 0:
            subtitle_bits.append(f"{n_periods}d")
        if subtitle_bits:
            extra = ", ".join(subtitle_bits)
            if base_title.endswith(")") and "(" in base_title:
                title_str = f"{base_title[:-1]} · {extra})"
            else:
                title_str = f"{base_title} ({extra})"
        else:
            title_str = base_title
        resolved.append((ds_key, title_str))
    return resolved


def _use_hero_20y_layout(ds_list: Sequence[tuple[str, str]]) -> bool:
    return len(ds_list) == 4 and any(k == "modern_regimes" for k, _ in ds_list)


def _create_regime_figure_axes(
    plt: Any,
    ds_list: Sequence[tuple[str, str]],
    *,
    dpi: int,
    row_height: float = 5.9,
    hero_figsize: tuple[float, float] = (15.5, 9.4),
    sharey: bool = False,
) -> tuple[Any, list[Any], list[tuple[str, str]], bool]:
    """Create either the 20-year GridSpec(2, 3) hero layout or a 1 x N row layout."""
    if _use_hero_20y_layout(ds_list):
        hero_pair = next(item for item in ds_list if item[0] == "modern_regimes")
        bottom_pairs = [item for item in ds_list if item[0] != "modern_regimes"]
        ordered = [hero_pair, *bottom_pairs]
        fig = plt.figure(figsize=hero_figsize, dpi=dpi)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.16, 1.0], hspace=0.32, wspace=0.20)
        ax_hero = fig.add_subplot(gs[0, :])
        axes = [ax_hero]
        for col in range(3):
            if sharey:
                axes.append(fig.add_subplot(gs[1, col], sharey=ax_hero))
            else:
                axes.append(fig.add_subplot(gs[1, col]))
        return fig, axes, ordered, True

    n_ds = len(ds_list)
    fig, axes_raw = plt.subplots(
        1,
        n_ds,
        figsize=(6.0 * n_ds, row_height),
        dpi=dpi,
        sharey=sharey,
        squeeze=False,
    )
    return fig, list(axes_raw[0]), list(ds_list), False


def _configure_date_axis(
    ax: Any,
    dates: Sequence[datetime],
    mdates: Any,
    *,
    target_ticks: int = 6,
) -> None:
    if dates and len(dates) >= 2:
        span_years = max(0.5, (dates[-1] - dates[0]).days / 365.25)
        base = max(1, round(span_years / float(max(2, target_ticks))))
    else:
        base = 1
    ax.xaxis.set_major_locator(mdates.YearLocator(base=base))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _shade_modern_regimes_crises(
    ax: Any,
    dates: Sequence[datetime],
    *,
    label_y: float = 0.965,
) -> None:
    if not dates:
        return
    d_min, d_max = dates[0], dates[-1]
    xaxis_trans = ax.get_xaxis_transform()
    for label, start_dt, end_dt, color in MODERN_CRISIS_BANDS:
        if end_dt < d_min or start_dt > d_max:
            continue
        clipped_start = max(start_dt, d_min)
        clipped_end = min(end_dt, d_max)
        ax.axvspan(clipped_start, clipped_end, color=color, alpha=0.085, zorder=0)
        mid_dt = clipped_start + (clipped_end - clipped_start) / 2
        ax.text(
            mid_dt,
            label_y,
            label,
            transform=xaxis_trans,
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#ffffff",
                "edgecolor": color,
                "linewidth": 0.7,
                "alpha": 0.88,
            },
            zorder=6,
        )


def _strategy_label(name: str, *, short: bool = False) -> str:
    meta = STRATEGY_METADATA.get(name)
    if meta is None:
        return name.replace("_", " ").title()
    return str(meta["short_label"] if short else meta["label"])


def _strategy_family(name: str) -> str:
    meta = STRATEGY_METADATA.get(name)
    if meta is None:
        return "Simplex OCO"
    return str(meta["family"])


def _family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, "#475569")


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


def _box_overlap_area(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ow = min(ax1, bx1) - max(ax0, bx0)
    oh = min(ay1, by1) - max(ay0, by0)
    if ow <= 0.0 or oh <= 0.0:
        return 0.0
    return ow * oh


def place_non_overlapping_labels(
    targets: Sequence[tuple[str, str, float, float]],
    all_points: Sequence[tuple[float, float]],
    *,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    panel_width_pts: float = 340.0,
    panel_height_pts: float = 280.0,
) -> dict[str, tuple[str, tuple[float, float], str]]:
    """Compute collision-avoiding annotation offsets ``(dx_pts, dy_pts)`` and alignment.

    Parameters
    ----------
    targets:
        Ordered ``(strategy_id, display_label, x_data, y_data)`` items in priority order.
    all_points:
        All scatter ``(x_data, y_data)`` coordinates so labels avoid obscuring markers.
    x_bounds, y_bounds:
        Axis limits ``(lo, hi)`` used to normalize coordinates into ``[0, 1] x [0, 1]``.

    Returns
    -------
    dict[str, tuple[str, tuple[float, float], str]]
        Mapping ``strategy_id -> (display_label, (dx_pts, dy_pts), horizontal_align)``.
    """
    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds
    x_span = max(x_hi - x_lo, 1e-9)
    y_span = max(y_hi - y_lo, 1e-9)

    norm_points = [((px - x_lo) / x_span, (py - y_lo) / y_span) for px, py in all_points]

    # Candidate radial offsets in points: 12 angles across 5 concentric rings
    angles_deg = (25, -25, 155, -155, 60, -60, 120, -120, 0, 180, 90, -90)
    radii_pts = (16.0, 28.0, 42.0, 58.0, 74.0)
    candidates: list[tuple[float, float, float]] = []
    for radius in radii_pts:
        for deg in angles_deg:
            rad = math.radians(deg)
            candidates.append((radius * math.cos(rad), radius * math.sin(rad), radius))

    placed_boxes: list[tuple[float, float, float, float]] = []
    placements: dict[str, tuple[str, tuple[float, float], str]] = {}

    pad_u = 0.014
    pad_v = 0.018
    box_h = 16.5 / panel_height_pts

    for strat_id, label, x_val, y_val in targets:
        u0 = (x_val - x_lo) / x_span
        v0 = (y_val - y_lo) / y_span
        box_w = (len(label) * 6.0 + 16.0) / panel_width_pts

        best_score = float("inf")
        best_choice: tuple[float, float, str] = (14.0, 10.0, "left")
        best_box = (u0, v0, u0 + box_w, v0 + box_h)

        for dx, dy, radius in candidates:
            du = dx / panel_width_pts
            dv = dy / panel_height_pts
            if dx > 5.0:
                ha = "left"
                bx0 = u0 + du
                bx1 = bx0 + box_w
            elif dx < -5.0:
                ha = "right"
                bx1 = u0 + du
                bx0 = bx1 - box_w
            else:
                ha = "center"
                bx0 = u0 + du - 0.5 * box_w
                bx1 = u0 + du + 0.5 * box_w

            by0 = v0 + dv - 0.5 * box_h
            by1 = v0 + dv + 0.5 * box_h
            cand_box = (bx0, by0, bx1, by1)

            score = 0.0022 * radius
            # Strong boundary penalty so labels never clip outside the axes
            out_left = max(0.0, 0.015 - bx0)
            out_right = max(0.0, bx1 - 0.985)
            out_bot = max(0.0, 0.025 - by0)
            out_top = max(0.0, by1 - 0.975)
            if out_left + out_right + out_bot + out_top > 0.0:
                score += 60.0 + 400.0 * (out_left + out_right + out_bot + out_top)

            # Heavy overlap penalty against previously placed labels
            padded = (bx0 - pad_u, by0 - pad_v, bx1 + pad_u, by1 + pad_v)
            for other in placed_boxes:
                ov = _box_overlap_area(padded, other)
                if ov > 0.0:
                    score += 80.0 + 6000.0 * ov

            # Moderate penalty for covering any scatter marker
            for pu, pv in norm_points:
                if (bx0 - 0.018) <= pu <= (bx1 + 0.018) and (by0 - 0.024) <= pv <= (by1 + 0.024):
                    score += 4.5

            if score < best_score:
                best_score = score
                best_choice = (dx, dy, ha)
                best_box = cand_box

        placed_boxes.append(best_box)
        dx_best, dy_best, ha_best = best_choice
        placements[strat_id] = (label, (dx_best, dy_best), ha_best)

    return placements


def plot_cumulative_returns(
    summary: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    *,
    datasets: Sequence[str] | None = None,
    dpi: int = 200,
) -> Path:
    _, plt, mdates, mtick = _import_matplotlib()
    _setup_style(plt)

    raw_ds_list = resolve_datasets(summary, datasets)
    fig, axes, ds_list, is_hero = _create_regime_figure_axes(
        plt,
        raw_ds_list,
        dpi=dpi,
        row_height=5.9,
        hero_figsize=(15.5, 9.4),
    )

    candidate_featured: list[tuple[str, str, str, float, float]] = [
        ("equal_weight", "#1e293b", "--", 2.15, 0.95),
        ("composite_lb_ftrl", "#be123c", "-", 2.25, 0.96),
        ("block_ram", "#ea580c", "-", 2.25, 0.97),
        ("online_schur", "#b45309", "-", 2.1, 0.95),
        ("tsmom_vol_scaled", "#0284c7", "-", 2.2, 0.97),
        ("ls_tsmom", "#c026d3", "-", 2.3, 0.98),
        ("bocpd_schur", "#0ea5e9", "-.", 2.05, 0.94),
        ("contextual_meta", "#7c3aed", "-", 2.1, 0.95),
        ("online_erc", "#0891b2", "-", 1.85, 0.88),
        ("aci_cvar_eg", "#0d9488", "-", 2.1, 0.95),
    ]

    for ax_idx, (ax, (ds_key, ds_title)) in enumerate(zip(axes, ds_list, strict=True)):
        ds_meta = summary["datasets"][ds_key]
        available_names = {str(s["strategy_name"]) for s in ds_meta["strategies"]}
        mc_med = float(ds_meta["mc_median_return"]) * 100.0
        dates: list[datetime] = []

        for strat, color, ls, lw, alpha in candidate_featured:
            if strat not in available_names:
                continue
            dates, cum_net = _load_backtest_trace(input_dir, ds_key, strat)
            ax.plot(
                dates,
                [val * 100.0 for val in cum_net],
                label=_strategy_label(strat, short=True),
                color=color,
                linestyle=ls,
                linewidth=lw,
                alpha=alpha,
            )

        if ds_key == "modern_regimes":
            _shade_modern_regimes_crises(ax, dates, label_y=0.965)

        ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle="-", alpha=0.6)
        ax.axhline(
            mc_med,
            color="#94a3b8",
            linewidth=1.2,
            linestyle=":",
            label="MC Random Median" if ax_idx == 0 else "_nolegend_",
        )

        if dates:
            if ds_key == "increasing":
                mc_x = dates[int(len(dates) * 0.97)]
                mc_ha = "right"
                mc_dy = -14
            elif ds_key == "modern_regimes":
                mc_x = dates[int(len(dates) * 0.015)]
                mc_ha = "left"
                mc_dy = 7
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
                fontsize=7.9,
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
        needs_ylabel = ax_idx == 0 or (is_hero and ax_idx == 1)
        ax.set_ylabel("Cumulative Net Return (%)" if needs_ylabel else "")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        _configure_date_axis(
            ax,
            dates,
            mdates,
            target_ticks=10 if (is_hero and ax_idx == 0) else 5,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(6, max(3, math.ceil(len(labels) / 2)))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.3,
        handlelength=2.2,
    )
    cost_bps = float(summary.get("cost_bps", 10.0))
    fig.suptitle(
        f"Cumulative Net Return Comparison Across Market Regimes "
        f"({cost_bps:g} bps One-Way Cost, Strictly Causal)",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    if is_hero:
        fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.105)
    else:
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
    datasets: Sequence[str] | None = None,
    dpi: int = 200,
) -> Path:
    _, plt, mdates, mtick = _import_matplotlib()
    _setup_style(plt)

    raw_ds_list = resolve_datasets(summary, datasets)
    fig, axes, ds_list, is_hero = _create_regime_figure_axes(
        plt,
        raw_ds_list,
        dpi=dpi,
        row_height=5.5,
        hero_figsize=(15.5, 9.4),
        sharey=True,
    )

    dd_candidates: list[tuple[str, str, str, float]] = [
        ("equal_weight", "#1e293b", "--", 2.0),
        ("composite_lb_ftrl", "#be123c", "-", 1.6),
        ("block_ram", "#ea580c", "-", 1.95),
        ("online_schur", "#b45309", "-", 2.0),
        ("tsmom_vol_scaled", "#0284c7", "-", 2.2),
        ("ls_tsmom", "#c026d3", "-", 2.35),
        ("bocpd_schur", "#0ea5e9", "-.", 2.0),
        ("contextual_meta", "#7c3aed", "-", 1.9),
        ("aci_cvar_eg", "#0d9488", "-", 2.1),
    ]

    min_dd_seen = -50.0
    for ax_idx, (ax, (ds_key, ds_title)) in enumerate(zip(axes, ds_list, strict=True)):
        strat_metrics = {
            str(s["strategy_name"]): s for s in summary["datasets"][ds_key]["strategies"]
        }
        dates: list[datetime] = []
        for strat, color, ls, lw in dd_candidates:
            if strat not in strat_metrics:
                continue
            dates, cum_net = _load_backtest_trace(input_dir, ds_key, strat)
            dd = _compute_drawdown_pct(cum_net)
            if dd:
                min_dd_seen = min(min_dd_seen, min(dd))
            ax.plot(
                dates,
                dd,
                label=_strategy_label(strat, short=True),
                color=color,
                linestyle=ls,
                linewidth=lw,
                alpha=0.92,
            )
            if (
                strat == "ls_tsmom"
                or (strat == "tsmom_vol_scaled" and "ls_tsmom" not in strat_metrics)
                or (
                    strat == "aci_cvar_eg"
                    and "ls_tsmom" not in strat_metrics
                    and "tsmom_vol_scaled" not in strat_metrics
                )
            ):
                ax.fill_between(dates, dd, 0.0, color=color, alpha=0.14)

        if ds_key == "modern_regimes":
            _shade_modern_regimes_crises(ax, dates, label_y=0.96)

        ax.axhline(
            -15.0,
            color="#0f766e",
            linewidth=1.15,
            linestyle=":",
            label=("DD Brake Trigger (-15%)" if ax_idx == 0 else "_nolegend_"),
        )

        lines = ["Max Drawdown"]
        for key, disp in (
            ("ls_tsmom", "L/S TSMOM   "),
            ("tsmom_vol_scaled", "TSMOM (Vol) "),
            ("bocpd_schur", "BOCPD-Schur "),
            ("online_schur", "Online Schur"),
            ("aci_cvar_eg", "ACI-CVaR EG "),
            ("block_ram", "Block-RAM   "),
            ("equal_weight", "Equal-Weight"),
        ):
            if key in strat_metrics:
                mdd = float(strat_metrics[key]["max_drawdown"]) * 100.0
                lines.append(f"• {disp}: -{mdd:4.1f}%")
        box_x = 0.985 if ds_key == "modern_regimes" else 0.03
        box_ha = "right" if ds_key == "modern_regimes" else "left"
        ax.text(
            box_x,
            0.05,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=7.8,
            va="bottom",
            ha=box_ha,
            family="DejaVu Sans Mono",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.38",
                "facecolor": "#f8fafc",
                "edgecolor": "#cbd5e1",
                "alpha": 0.94,
            },
        )

        ax.set_title(ds_title, pad=10)
        needs_ylabel = ax_idx == 0 or (is_hero and ax_idx == 1)
        ax.set_ylabel("Underwater Drawdown (%)" if needs_ylabel else "")
        if is_hero and ax_idx in (2, 3):
            ax.tick_params(labelleft=False)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        _configure_date_axis(
            ax,
            dates,
            mdates,
            target_ticks=10 if (is_hero and ax_idx == 0) else 5,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    y_floor = max(-85.0, math.floor((min_dd_seen - 4.0) / 5.0) * 5.0)
    for ax in axes:
        ax.set_ylim(y_floor, 3.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(labels)),
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.4,
    )
    fig.suptitle(
        "Underwater Drawdown Curves: L/S CTA, Block-RAM, BOCPD-Schur & Conformal Risk Controls",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    if is_hero:
        fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.105)
    else:
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.93))
    out = output_dir / "drawdown_and_risk_controls.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_risk_return_frontier(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    datasets: Sequence[str] | None = None,
    dpi: int = 200,
) -> Path:
    _, plt, _, mtick = _import_matplotlib()
    _setup_style(plt)

    raw_ds_list = resolve_datasets(summary, datasets)
    fig, axes, ds_list, is_hero = _create_regime_figure_axes(
        plt,
        raw_ds_list,
        dpi=dpi,
        row_height=6.2,
        hero_figsize=(15.5, 9.6),
    )

    families_present: list[str] = []
    max_strats = 0

    for ax_idx, (ax, (ds_key, ds_title)) in enumerate(zip(axes, ds_list, strict=True)):
        strats = summary["datasets"][ds_key]["strategies"]
        max_strats = max(max_strats, len(strats))
        vols = [float(s["annualized_volatility"]) * 100.0 for s in strats]
        cagrs = [float(s["cagr"]) * 100.0 for s in strats]

        x_pad = max(1.8, (max(vols) - min(vols)) * 0.16)
        y_pad = max(1.8, (max(cagrs) - min(cagrs)) * 0.22)
        x_min, x_max = max(0.0, min(vols) - x_pad), max(vols) + x_pad
        y_min, y_max = min(cagrs) - y_pad, max(cagrs) + y_pad

        x_grid = _linspace(max(1.0, x_min), x_max, 100)
        for sr in (0.5, 1.0, 1.5):
            y_ray = [sr * x for x in x_grid]
            if any(y_min <= y <= y_max for y in y_ray):
                ax.plot(x_grid, y_ray, color="#cbd5e1", linestyle="--", linewidth=0.9, zorder=1)
                idx_label = int(len(x_grid) * (0.48 if ds_key == "big" else 0.62))
                if y_min + 0.8 <= y_ray[idx_label] <= y_max - 1.0:
                    ax.text(
                        x_grid[idx_label],
                        y_ray[idx_label] + (y_max - y_min) * 0.015,
                        f"CAGR/Vol={sr:.1f}",
                        fontsize=7.2,
                        color="#94a3b8",
                        ha="center",
                    )

        ax.axhline(0.0, color="#94a3b8", linewidth=0.9, zorder=1)
        if x_min <= 15.0 <= x_max:
            ax.axvline(15.0, color="#10b981", linewidth=1.1, linestyle=":", alpha=0.8, zorder=1)
            vol_lbl_y = (
                y_min + (y_max - y_min) * 0.04
                if ds_key in ("big", "modern_regimes")
                else y_max - (y_max - y_min) * 0.04
            )
            vol_lbl_va = "bottom" if ds_key in ("big", "modern_regimes") else "top"
            ax.text(
                15.0 + (x_max - x_min) * 0.012,
                vol_lbl_y,
                "15% Vol Target",
                fontsize=7.2,
                color="#059669",
                alpha=0.72,
                rotation=90,
                va=vol_lbl_va,
                zorder=1,
            )

        by_name: dict[str, tuple[float, float]] = {}
        all_pts: list[tuple[float, float]] = []
        for s in strats:
            name = str(s["strategy_name"])
            fam = _strategy_family(name)
            if fam not in families_present:
                families_present.append(fam)
            vol = float(s["annualized_volatility"]) * 100.0
            cagr = float(s["cagr"]) * 100.0
            mdd = float(s["max_drawdown"]) * 100.0
            by_name[name] = (vol, cagr)
            all_pts.append((vol, cagr))
            marker = "D" if name == "equal_weight" else "o"
            size = 48.0 + min(mdd, 80.0) * 2.5
            ax.scatter(
                vol,
                cagr,
                s=size,
                color=_family_color(fam),
                marker=marker,
                edgecolors="#ffffff",
                linewidths=1.0,
                alpha=0.92,
                zorder=4,
            )

        # Build prioritized label list and auto-place with collision avoidance
        priority_slice = (
            FRONTIER_PRIORITY_STRATEGIES[:11]
            if (is_hero and ax_idx > 0)
            else FRONTIER_PRIORITY_STRATEGIES
        )
        targets: list[tuple[str, str, float, float]] = []
        for strat_id in priority_slice:
            if strat_id in by_name:
                vx, cy = by_name[strat_id]
                targets.append((strat_id, _strategy_label(strat_id, short=True), vx, cy))

        placements = place_non_overlapping_labels(
            targets,
            all_pts,
            x_bounds=(x_min, x_max),
            y_bounds=(y_min, y_max),
            panel_width_pts=760.0 if (is_hero and ax_idx == 0) else 320.0,
            panel_height_pts=265.0 if is_hero else 290.0,
        )

        for strat_id, (lbl, offset, ha) in placements.items():
            vx, cy = by_name[strat_id]
            ax.annotate(
                lbl,
                xy=(vx, cy),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#1e293b",
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": "#ffffff",
                    "edgecolor": "none",
                    "alpha": 0.84,
                },
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75},
                zorder=5,
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(ds_title, pad=10)
        ax.set_xlabel("Annualized Volatility (%)")
        needs_ylabel = ax_idx == 0 or (is_hero and ax_idx == 1)
        ax.set_ylabel("CAGR (%)" if needs_ylabel else "")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ordered_families = [f for f in FAMILY_COLORS if f in families_present]
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="D" if fam == "Baseline" else "o",
            color="w",
            label=fam,
            markerfacecolor=_family_color(fam),
            markersize=8.2,
        )
        for fam in ordered_families
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(7, len(legend_handles)),
        bbox_to_anchor=(0.5, 0.008),
        title="Strategy Family (marker area proportional to Max Drawdown)",
        title_fontsize=8.6,
    )
    cost_bps = float(summary.get("cost_bps", 10.0))
    fig.suptitle(
        f"Risk-Return Frontier Across All {max_strats} Strategies "
        f"(Annualized Volatility vs. CAGR, {cost_bps:g} bps Cost)",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    if is_hero:
        fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.145)
    else:
        fig.tight_layout(rect=(0.0, 0.145, 1.0, 0.93))
    out = output_dir / "risk_return_frontier.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_metrics_and_turnover_breakdown(
    summary: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    *,
    datasets: Sequence[str] | None = None,
    dpi: int = 200,
) -> Path:
    _, plt, _, mtick = _import_matplotlib()
    _setup_style(plt)

    raw_ds_list = resolve_datasets(summary, datasets)
    if _use_hero_20y_layout(raw_ds_list):
        hero_pair = next(item for item in raw_ds_list if item[0] == "modern_regimes")
        ds_list = [hero_pair, *[item for item in raw_ds_list if item[0] != "modern_regimes"]]
    else:
        ds_list = raw_ds_list
    n_ds = len(ds_list)
    first_ds_key = ds_list[0][0]
    strategy_order = [
        str(s["strategy_name"]) for s in summary["datasets"][first_ds_key]["strategies"]
    ]
    n_strats = len(strategy_order)
    fig_height = max(11.4, 5.6 + 0.36 * n_strats)

    fig = plt.figure(figsize=(max(16.5, 5.2 * n_ds), fig_height), dpi=dpi)
    n_cols = n_ds * 2
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.35, 1.0], hspace=0.28, wspace=0.34)

    top_axes = [fig.add_subplot(gs[0, 2 * i : 2 * i + 2]) for i in range(n_ds)]
    y_pos = list(range(n_strats))

    for ax_idx, (ax, (ds_key, _ds_title)) in enumerate(zip(top_axes, ds_list, strict=True)):
        by_name = {str(s["strategy_name"]): s for s in summary["datasets"][ds_key]["strategies"]}
        sharpes = [float(by_name[name]["sharpe_ratio"]) for name in strategy_order]
        colors = [_family_color(_strategy_family(name)) for name in strategy_order]
        ew_sharpe = float(by_name["equal_weight"]["sharpe_ratio"])

        bars = ax.barh(y_pos, sharpes, color=colors, height=0.70, alpha=0.9, edgecolor="#ffffff")
        ax.axvline(ew_sharpe, color="#1e293b", linestyle="--", linewidth=1.15)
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
                fontsize=7.2,
                color="#1e293b",
                bbox={
                    "boxstyle": "round,pad=0.06",
                    "facecolor": "#ffffff",
                    "edgecolor": "none",
                    "alpha": 0.78,
                },
            )

        ax.set_yticks(y_pos)
        if ax_idx == 0:
            ax.set_yticklabels(
                [_strategy_label(n, short=True) for n in strategy_order],
                fontsize=8.0,
            )
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        x_lo = min(-0.65, min(sharpes) - 0.24) if min(sharpes) < 0 else 0.0
        x_hi = max(sharpes) + 0.30
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Sharpe Ratio (Net)")
        neff = summary["datasets"][ds_key]["strategies"][0].get("effective_trials")
        neff_str = f" (N_eff={float(neff):.2f})" if neff is not None else ""
        panel_label = str(
            DATASET_METADATA.get(ds_key, {}).get("short_label", ds_key.replace("_", " ").title())
        )
        ax.set_title(f"Net Sharpe — {panel_label}{neff_str}", pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom-left: Transaction-cost drag & daily turnover on primary universe
    half_col = max(1, n_cols // 2)
    ax_cost = fig.add_subplot(gs[1, 0:half_col])
    if "modern_regimes" in summary["datasets"] and any(k == "modern_regimes" for k, _ in ds_list):
        cost_ds_key = "modern_regimes"
    elif "big" in summary["datasets"] and any(k == "big" for k, _ in ds_list):
        cost_ds_key = "big"
    else:
        cost_ds_key = ds_list[-1][0]
    cost_strats = summary["datasets"][cost_ds_key]["strategies"]
    cost_sorted = sorted(cost_strats, key=lambda s: float(s["total_cost_drag"]), reverse=True)
    # Show top highest-drag + key featured/v7 strategies to keep bars legible
    if len(cost_sorted) > 14:
        selected_names = [str(s["strategy_name"]) for s in cost_sorted[:5]]
        for must_have in (
            "ls_tsmom",
            "block_ram",
            "tsmom_vol_scaled",
            "bocpd_schur",
            "contextual_meta",
            "online_schur",
            "composite_lb_ftrl",
            "aci_cvar_eg",
            "equal_weight",
        ):
            if must_have not in selected_names and any(
                str(s["strategy_name"]) == must_have for s in cost_sorted
            ):
                selected_names.append(must_have)
        cost_rows = [s for s in cost_sorted if str(s["strategy_name"]) in selected_names]
    else:
        cost_rows = cost_sorted

    names_cost = [_strategy_label(str(s["strategy_name"]), short=True) for s in cost_rows]
    gross_pct = [float(s["cumulative_gross_return"]) * 100.0 for s in cost_rows]
    net_pct = [float(s["cumulative_return"]) * 100.0 for s in cost_rows]
    turn_pct = [float(s["mean_daily_turnover"]) * 100.0 for s in cost_rows]
    y_c = list(range(len(cost_rows)))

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

    min_bar = min(min(net_pct), min(gross_pct), 0.0)
    max_bar = max(max(gross_pct), max(net_pct), 0.0)
    bar_span = max(80.0, max_bar - min_bar)

    for idx, (g_val, n_val, t_val) in enumerate(zip(gross_pct, net_pct, turn_pct, strict=True)):
        drag = g_val - n_val
        x_anchor = max(g_val, n_val, 0.0) + bar_span * 0.015
        ax_cost.text(
            x_anchor,
            idx,
            f"drag: -{drag:.1f}pp | turn: {t_val:.2f}%/d",
            va="center",
            ha="left",
            fontsize=7.4,
            color="#334155",
        )

    ax_cost.set_yticks(y_c)
    ax_cost.set_yticklabels(names_cost, fontsize=8.0)
    ax_cost.invert_yaxis()
    ax_cost.set_xlim(min_bar - max(8.0, bar_span * 0.04), max_bar + max(68.0, bar_span * 0.44))
    ax_cost.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_cost.set_xlabel("Cumulative Return (%) — Sorted by Cost Drag")
    cost_ds_label = str(
        DATASET_METADATA.get(cost_ds_key, {}).get(
            "short_label", cost_ds_key.replace("_", " ").title()
        )
    )
    ax_cost.set_title(
        f"Transaction-Cost Drag & Daily Turnover ({cost_ds_label}, {cost_bps:g} bps)",
        pad=10,
    )
    ax_cost.legend(loc="lower right", fontsize=8.0)
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)

    # Bottom-right: Epsilon-Greedy exploration sensitivity
    ax_eps = fig.add_subplot(gs[1, half_col:n_cols])
    ds_palette = ("#0284c7", "#2563eb", "#dc2626", "#059669", "#9333ea")
    ds_markers = ("D", "o", "s", "^", "v")
    eps_min_y = 0.0
    eps_max_y = 20.0
    eps_ticks: list[float] = []

    for idx, (ds_key, _ds_title) in enumerate(ds_list):
        csv_path = input_dir / f"epsilon_greedy_{ds_key}_stocks.csv"
        if not csv_path.is_file():
            continue
        sweep = _load_epsilon_sweep(input_dir, ds_key)
        epsilons = sorted(sweep.keys())
        eps_ticks = epsilons
        finals = [sweep[e][1][-1] * 100.0 for e in epsilons]
        ew_final = next(
            float(s["cumulative_return"]) * 100.0
            for s in summary["datasets"][ds_key]["strategies"]
            if s["strategy_name"] == "equal_weight"
        )
        eps_min_y = min(eps_min_y, min(finals), ew_final)
        eps_max_y = max(eps_max_y, max(finals), ew_final)
        color = ds_palette[idx % len(ds_palette)]
        marker = ds_markers[idx % len(ds_markers)]
        ds_short = str(DATASET_METADATA.get(ds_key, {}).get("short_label", ds_key))
        ax_eps.plot(
            epsilons,
            finals,
            marker=marker,
            markersize=7.0,
            linewidth=2.1,
            color=color,
            label=f"Eps-Greedy ({ds_short})",
        )
        ax_eps.axhline(
            ew_final,
            color=color,
            linestyle=":",
            linewidth=1.15,
            alpha=0.75,
            label=f"EW ({ds_short}: {ew_final:+.0f}%)",
        )
        for e_val, f_val in zip(epsilons, finals, strict=True):
            dx = 0
            dy = 8
            if ds_key == "modern_regimes":
                if abs(e_val - 0.1) < 1e-6:
                    dx, dy = -12, -13
                elif abs(e_val - 0.2) < 1e-6 or abs(e_val - 0.3) < 1e-6:
                    dx, dy = 0, -14
                elif abs(e_val - 0.4) < 1e-6:
                    dx, dy = -14, -14
                elif abs(e_val - 0.5) < 1e-6:
                    dx, dy = 0, -15
            elif ds_key == "mixed":
                if abs(e_val - 0.1) < 1e-6 or abs(e_val - 0.2) < 1e-6:
                    dx, dy = 0, -13
                elif abs(e_val - 0.3) < 1e-6:
                    dx, dy = 0, 9
                elif abs(e_val - 0.4) < 1e-6:
                    dx, dy = 16, -12
                elif abs(e_val - 0.5) < 1e-6:
                    dx, dy = -16, 4
            elif ds_key == "increasing":
                if abs(e_val - 0.4) < 1e-6:
                    dx, dy = 0, 9
            elif ds_key == "big":
                if abs(e_val - 0.1) < 1e-6:
                    dx, dy = 12, 8
                elif abs(e_val - 0.2) < 1e-6:
                    dx, dy = 0, -13
                elif abs(e_val - 0.5) < 1e-6:
                    dx, dy = 0, 9
            ax_eps.annotate(
                f"{f_val:+.0f}%",
                xy=(e_val, f_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                color=color,
                fontweight="bold",
            )

    ax_eps.axhline(0.0, color="#64748b", linewidth=0.9, alpha=0.6)
    if eps_ticks:
        ax_eps.set_xticks(eps_ticks)
    eps_span = max(80.0, eps_max_y - eps_min_y)
    ax_eps.set_ylim(eps_min_y - max(24.0, eps_span * 0.12), eps_max_y + max(42.0, eps_span * 0.24))
    ax_eps.set_xlabel("Exploration Rate (epsilon)")
    ax_eps.set_ylabel("Net Cumulative Return (%)")
    ax_eps.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_eps.set_title(
        f"Epsilon-Greedy Exploration Sensitivity vs. Equal-Weight ({cost_bps:g} bps Cost)",
        pad=10,
    )
    ax_eps.legend(loc="upper right", fontsize=7.2, ncol=2)
    ax_eps.spines["top"].set_visible(False)
    ax_eps.spines["right"].set_visible(False)

    fig.suptitle(
        f"Risk-Adjusted Performance ({n_strats} Strategies), "
        "Transaction-Cost Drag & Exploration Sensitivity",
        fontsize=14.0,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.925, bottom=0.055)
    out = output_dir / "metrics_and_turnover_breakdown.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def generate_all_charts(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_dir: Path | str = DEFAULT_IMAGES_DIR,
    *,
    datasets: Sequence[str] | None = None,
    dpi: int = 200,
) -> list[Path]:
    """Generate all four static Matplotlib comparison charts from backtest outputs."""
    src_dir = Path(input_dir)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_summary(src_dir)

    return [
        plot_cumulative_returns(summary, src_dir, dst_dir, datasets=datasets, dpi=dpi),
        plot_drawdowns(summary, src_dir, dst_dir, datasets=datasets, dpi=dpi),
        plot_risk_return_frontier(summary, dst_dir, datasets=datasets, dpi=dpi),
        plot_metrics_and_turnover_breakdown(summary, src_dir, dst_dir, datasets=datasets, dpi=dpi),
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
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated list of dataset keys to plot (default: all available).",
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

    ds_filter = (
        [part.strip() for part in args.datasets.split(",") if part.strip()]
        if args.datasets
        else None
    )

    generated = generate_all_charts(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        datasets=ds_filter,
        dpi=args.dpi,
    )
    for path in generated:
        print(f"Generated chart: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
