"""Tests for regenerable Matplotlib benchmark plotting script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.reporting.plot_benchmarks import (
    _box_overlap_area,
    _compute_drawdown_pct,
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


def test_resolve_datasets_ordering_and_validation() -> None:
    summary = {
        "datasets": {
            "custom_etfs": {"tickers": ["SPY", "TLT"], "n_periods": 500},
            "big": {"tickers": ["AAPL", "MSFT"], "n_periods": 949},
            "increasing": {"tickers": ["AAPL"], "n_periods": 999},
        }
    }
    ordered = resolve_datasets(summary)
    assert [k for k, _ in ordered] == ["increasing", "big", "custom_etfs"]
    assert "949d" in ordered[1][1]
    assert "Custom Etfs" in ordered[2][1]

    subset = resolve_datasets(summary, ["big", "custom_etfs"])
    assert [k for k, _ in subset] == ["big", "custom_etfs"]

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
