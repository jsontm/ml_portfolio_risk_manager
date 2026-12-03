"""Tests for pure-stdlib web explorer JSON export (chunked v2 bundle and legacy v1 single-file)."""

from __future__ import annotations

import json
from pathlib import Path

from src.reporting.export_web_data import (
    build_web_explorer_payload,
    export_web_data,
    export_web_data_bundle,
)
from src.reporting.export_web_data import (
    main as export_main,
)


def test_build_legacy_web_explorer_payload_structure() -> None:
    payload = build_web_explorer_payload()
    assert payload["schema_version"] == 1
    assert payload["repo_url"] == "https://github.com/jsontm/ml_portfolio_risk_manager"
    assert payload["dataset_order"] == ["increasing", "mixed", "big"]

    for ds_key in ("increasing", "mixed", "big"):
        ds = payload["datasets"][ds_key]
        assert len(ds["dates"]) == ds["n_periods"]
        assert len(ds["strategies"]) >= 13
        assert len(ds["epsilon_sweep"]) == 5
        for strat in ds["strategies"]:
            trace = ds["traces"][strat["id"]]
            assert len(trace) == ds["n_periods"]


def test_export_legacy_single_file_and_cli(tmp_path: Path) -> None:
    out_file = tmp_path / "explorer.json"
    written = export_web_data(output_path=out_file)
    assert written == out_file
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert "big" in parsed["datasets"]
    assert list(tmp_path.glob("*.tmp")) == []

    cli_out = tmp_path / "cli_explorer.json"
    exit_code = export_main(["--output", str(cli_out)])
    assert exit_code == 0
    assert cli_out.is_file()


def test_export_chunked_v2_bundle_payload_budgets_and_invariants(tmp_path: Path) -> None:
    written = export_web_data_bundle(
        output_dir=tmp_path,
        dataset_names=("increasing", "big"),
        bps_presets=(0.0, 10.0, 25.0, 50.0),
        mc_trials=30,
        seed=42,
    )
    assert "manifest.json" in written
    assert "ds_big.json" in written
    assert "weights_big.json" in written

    # Payload size budgets: manifest < 30 KB, ds < 600 KB, weights < 300 KB.
    assert written["manifest.json"].stat().st_size < 30_000
    assert written["ds_big.json"].stat().st_size < 600_000
    assert written["weights_big.json"].stat().st_size < 300_000

    manifest = json.loads(written["manifest.json"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["bps_presets"] == ["0", "10", "25", "50"]
    assert manifest["default_bps"] == "10"
    assert len(manifest["strategies"]) == 20
    assert len(manifest["presets"]["featured"]) == 7

    ds_big = json.loads(written["ds_big.json"].read_text(encoding="utf-8"))
    assert ds_big["schema_version"] == 2
    assert set(ds_big["by_bps"].keys()) == {"0", "10", "25", "50"}

    # Verify cost-aware strategies and MC medians reflect real bps impact.
    mc_0 = ds_big["by_bps"]["0"]["mc_median_return"]
    mc_50 = ds_big["by_bps"]["50"]["mc_median_return"]
    assert mc_50 < mc_0

    for bps_key in ("0", "10", "25", "50"):
        snap = ds_big["by_bps"][bps_key]
        assert len(snap["strategies"]) == 20
        for strat in snap["strategies"]:
            assert len(snap["traces_bps"][strat["id"]]) == ds_big["n_periods"]
            assert strat["deflated_sharpe_ratio"] is not None

    # Verify quantized weekly weights sum to exact 1000 permille at every timestamp.
    weights_big = json.loads(written["weights_big.json"].read_text(encoding="utf-8"))
    assert weights_big["schema_version"] == 2
    assert weights_big["unit"] == "permille"
    n_weeks = len(weights_big["dates"])
    assert 150 <= n_weeks <= 210
    for strat_id, w_obj in weights_big["strategies"].items():
        labels = w_obj["labels"]
        series = w_obj["series"]
        assert len(labels) == len(series)
        assert labels[-1] == "Cash"
        assert len(labels) <= 8  # Top-6 + Other + Cash
        for t in range(n_weeks):
            col_sum = sum(band[t] for band in series)
            assert col_sum == 1000, f"{strat_id} weights summed to {col_sum} != 1000 at t={t}"


def test_reprice_backtest_result_exact_parity() -> None:
    import pytest

    from src.data.synthetic import generate_regime_stress_dataset
    from src.model.portfolio_oco import ExponentiatedGradientPortfolio
    from src.reporting.export_web_data import _reprice_backtest_result
    from src.reporting.metrics import run_portfolio_backtest

    ds = generate_regime_stress_dataset(seed=7, n_assets=5)
    base = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds, cost_bps=0.0)
    direct = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds, cost_bps=50.0)
    repriced = _reprice_backtest_result(base, 50.0)
    assert repriced.net_returns == pytest.approx(direct.net_returns, abs=1e-14)
    assert repriced.cumulative_net_returns == pytest.approx(
        direct.cumulative_net_returns, abs=1e-14
    )

