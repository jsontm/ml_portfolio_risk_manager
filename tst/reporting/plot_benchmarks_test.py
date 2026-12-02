"""Tests for regenerable Matplotlib benchmark plotting script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.reporting.plot_benchmarks import (
    _compute_drawdown_pct,
    generate_all_charts,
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
    exit_code = plot_main(["--output-dir", str(cli_dir), "--dpi", "72"])
    assert exit_code == 0
    assert {p.name for p in cli_dir.glob("*.png")} == expected_names
