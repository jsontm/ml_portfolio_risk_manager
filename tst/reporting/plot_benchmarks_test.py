"""Tests for regenerable Matplotlib benchmark plotting script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.reporting.plot_benchmarks import (
    _box_overlap_area,
    _compute_drawdown_pct,
    _use_hero_20y_layout,
    generate_all_charts,
    place_non_overlapping_labels,
    resolve_datasets,
)
from src.reporting.plot_benchmarks import (
    main as plot_main,
)

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def test_compute_drawdown_pct_exact() -> None:
    # Wealth path: 1.0 -> 1.1 -> 0.99 (-10% from 1.1) -> 1.21 (new peak) -> 1.089 (-10%)
    dd = _compute_drawdown_pct([0.10, -0.01, 0.21, 0.089])
    assert dd[0] == pytest.approx(0.0, abs=1e-12)
    assert dd[1] == pytest.approx(-10.0, abs=1e-12)
    assert dd[2] == pytest.approx(0.0, abs=1e-12)
    assert dd[3] == pytest.approx(-10.0, abs=1e-12)


def test_resolve_datasets_ordering_etf_labels_and_validation() -> None:
    summary = {
        "datasets": {
            "custom_etfs": {"tickers": ["SPY", "TLT"], "n_periods": 500},
            "modern_regimes": {
                "tickers": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC"],
                "n_periods": 5011,
            },
            "big": {"tickers": ["AAPL", "MSFT"], "n_periods": 949},
            "increasing": {"tickers": ["AAPL"], "n_periods": 999},
        }
    }
    ordered = resolve_datasets(summary)
    assert [k for k, _ in ordered] == ["increasing", "big", "modern_regimes", "custom_etfs"]
    assert "2 stocks, 949d" in ordered[1][1]
    assert "9 ETFs, 5011d" in ordered[2][1]
    assert ordered[3][1] == "Custom Etfs (2 ETFs, 500d)"
    assert _use_hero_20y_layout(ordered) is True

    subset = resolve_datasets(summary, ["big", "custom_etfs"])
    assert [k for k, _ in subset] == ["big", "custom_etfs"]
    assert _use_hero_20y_layout(subset) is False

    with pytest.raises(ValueError, match="not found"):
        resolve_datasets(summary, ["nonexistent"])


def test_place_non_overlapping_labels_avoids_collisions_on_cluster() -> None:
    # Five tightly clustered strategies in the middle of the chart
    targets = [
        ("s1", "LB-FTRL", 20.0, 15.0),
        ("s2", "AdaHedge Meta", 20.3, 14.8),
        ("s3", "EG (Helmbold)", 19.8, 14.6),
        ("s4", "Equal-Weight", 20.1, 14.2),
        ("s5", "TReg FTRL", 20.2, 13.8),
    ]
    all_pts = [(x, y) for _, _, x, y in targets]
    x_bounds = (10.0, 35.0)
    y_bounds = (-10.0, 30.0)
    pw, ph = 350.0, 290.0

    placed = place_non_overlapping_labels(
        targets,
        all_pts,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        panel_width_pts=pw,
        panel_height_pts=ph,
    )
    assert set(placed.keys()) == {"s1", "s2", "s3", "s4", "s5"}

    # Reconstruct normalized label boxes and verify pairwise non-overlap & in-bounds
    boxes: list[tuple[float, float, float, float]] = []
    box_h = 14.5 / ph
    for sid, lbl, x_val, y_val in targets:
        _, (dx, dy), ha = placed[sid]
        u0 = (x_val - x_bounds[0]) / (x_bounds[1] - x_bounds[0])
        v0 = (y_val - y_bounds[0]) / (y_bounds[1] - y_bounds[0])
        box_w = (len(lbl) * 5.2 + 12.0) / pw
        du, dv = dx / pw, dy / ph
        if ha == "left":
            bx0, bx1 = u0 + du, u0 + du + box_w
        elif ha == "right":
            bx1, bx0 = u0 + du, u0 + du - box_w
        else:
            bx0, bx1 = u0 + du - 0.5 * box_w, u0 + du + 0.5 * box_w
        by0, by1 = v0 + dv - 0.5 * box_h, v0 + dv + 0.5 * box_h
        assert bx0 >= 0.0 and bx1 <= 1.0
        assert by0 >= 0.0 and by1 <= 1.0
        boxes.append((bx0, by0, bx1, by1))

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert _box_overlap_area(boxes[i], boxes[j]) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="optional matplotlib dependency not installed")
def test_generate_all_charts_and_cli(tmp_path: Path) -> None:
    generated = generate_all_charts(output_dir=tmp_path, dpi=72)
    assert len(generated) == 4
    expected_names = {
        "cumulative_returns_comparison.png",
        "drawdown_and_risk_controls.png",
        "risk_return_frontier.png",
        "metrics_and_turnover_breakdown.png",
    }
    assert {p.name for p in generated} == expected_names
    for path in generated:
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    cli_dir = tmp_path / "cli_out"
    exit_code = plot_main(
        ["--output-dir", str(cli_dir), "--datasets", "increasing,big", "--dpi", "72"]
    )
    assert exit_code == 0
    assert {p.name for p in cli_dir.glob("*.png")} == expected_names


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="optional matplotlib dependency not installed")
def test_generate_all_charts_hero_4ds_layout(tmp_path: Path) -> None:
    import json

    in_dir = tmp_path / "in_4ds"
    out_dir = tmp_path / "out_4ds"
    in_dir.mkdir()

    strats = [
        ("equal_weight", "equal_weight_{ds}_stocks.csv"),
        ("tsmom_vol_scaled", "tsmom_vol_scaled_{ds}_stocks.csv"),
        ("bocpd_schur", "bocpd_schur_{ds}_stocks.csv"),
        ("contextual_meta", "contextual_meta_{ds}_stocks.csv"),
        ("online_schur", "online_schur_{ds}_stocks.csv"),
    ]
    datasets_cfg = {
        "increasing": (["AAPL", "MSFT"], ["2015-01-05", "2017-01-05", "2019-01-05"]),
        "mixed": (["AAPL", "MSFT"], ["2015-01-05", "2017-01-05", "2019-01-05"]),
        "big": (["AAPL", "MSFT"], ["2015-01-05", "2017-01-05", "2019-01-05"]),
        "modern_regimes": (
            ["SPY", "QQQ", "TLT", "GLD"],
            ["2007-01-03", "2008-10-15", "2020-03-23", "2022-06-15", "2026-12-04"],
        ),
    }

    summary: dict[str, object] = {"cost_bps": 10.0, "datasets": {}}
    ds_map = summary["datasets"]
    assert isinstance(ds_map, dict)

    for ds_key, (tickers, dates) in datasets_cfg.items():
        strat_rows = []
        for idx, (sname, tmpl) in enumerate(strats):
            csv_path = in_dir / tmpl.format(ds=ds_key)
            lines = ["date,cumulative_net_return"]
            for t_i, dt in enumerate(dates):
                val = 0.05 * t_i * (1.0 + 0.1 * idx) - (0.08 if t_i == 1 else 0.0)
                lines.append(f"{dt},{val:.6f}")
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            strat_rows.append(
                {
                    "strategy_name": sname,
                    "cumulative_return": 0.20 + 0.05 * idx,
                    "cumulative_gross_return": 0.23 + 0.05 * idx,
                    "cagr": 0.06 + 0.01 * idx,
                    "annualized_volatility": 0.10 + 0.015 * idx,
                    "sharpe_ratio": 0.50 + 0.05 * idx,
                    "max_drawdown": 0.15 + 0.02 * idx,
                    "mean_daily_turnover": 0.003 + 0.001 * idx,
                    "total_cost_drag": 0.03,
                    "effective_trials": 4.2,
                }
            )
        eps_path = in_dir / f"epsilon_greedy_{ds_key}_stocks.csv"
        eps_lines = ["epsilon,date,cumulative_net_return"]
        for eps in (0.1, 0.3, 0.5):
            for t_i, dt in enumerate(dates):
                eps_lines.append(f"{eps},{dt},{0.02 * t_i - 0.05 * eps:.6f}")
        eps_path.write_text("\n".join(eps_lines) + "\n", encoding="utf-8")

        ds_map[ds_key] = {
            "tickers": tickers,
            "n_periods": len(dates),
            "mc_median_return": 0.18,
            "strategies": strat_rows,
        }

    (in_dir / "summary_report.json").write_text(json.dumps(summary), encoding="utf-8")
    generated = generate_all_charts(input_dir=in_dir, output_dir=out_dir, dpi=72)
    assert len(generated) == 4
    for path in generated:
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
