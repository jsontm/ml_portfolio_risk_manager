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

    # Payload size budgets: manifest < 30 KB, ds < 750 KB (25 strategies x 4 bps), weights < 350 KB.
    assert written["manifest.json"].stat().st_size < 30_000
    assert written["ds_big.json"].stat().st_size < 750_000
    assert written["weights_big.json"].stat().st_size < 350_000

    manifest = json.loads(written["manifest.json"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["bps_presets"] == ["0", "10", "25", "50"]
    assert manifest["default_bps"] == "10"
    assert len(manifest["strategies"]) == 25
    assert len(manifest["presets"]["featured"]) == 8

    ds_big = json.loads(written["ds_big.json"].read_text(encoding="utf-8"))
    assert ds_big["schema_version"] == 2
    assert set(ds_big["by_bps"].keys()) == {"0", "10", "25", "50"}

    # Verify cost-aware strategies and MC medians reflect real bps impact.
    mc_0 = ds_big["by_bps"]["0"]["mc_median_return"]
    mc_50 = ds_big["by_bps"]["50"]["mc_median_return"]
    assert mc_50 < mc_0

    for bps_key in ("0", "10", "25", "50"):
        snap = ds_big["by_bps"][bps_key]
        assert len(snap["strategies"]) == 25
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


def test_modern_regimes_csv_end_to_end_cli_and_web_bundle(tmp_path: Path) -> None:
    import csv

    import pytest

    from src.cli import main as cli_main
    from src.data.synthetic import generate_regime_stress_dataset
    from src.reporting.main_report import available_datasets, load_named_dataset

    missing_csv = tmp_path / "does_not_exist.csv"
    assert available_datasets(modern_etfs_csv=missing_csv) == ["increasing", "mixed", "big"]
    with pytest.raises(FileNotFoundError, match=r"fetch_modern_etfs\.py"):
        load_named_dataset("modern_regimes", modern_etfs_csv=missing_csv)

    # Materialize a realistic synthetic modern ETF CSV with RF_PCT_ANN spanning 2020-2023.
    synth = generate_regime_stress_dataset(seed=11, n_assets=7)
    csv_path = tmp_path / "modern_regimes_etfs.csv"
    etf_names = ("SPY", "QQQ", "IWM", "TLT", "IEF", "GLD", "VNQ")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["date", *etf_names, "RF_PCT_ANN"])
        for i, dt in enumerate(synth.price_dates):
            prices = [f"{synth.prices[t][i]:.6f}" for t in synth.tickers]
            rf_daily = (
                0.0
                if i == 0 or synth.risk_free_returns is None
                else synth.risk_free_returns[i - 1]
            )
            rf_ann_pct = ((1.0 + rf_daily) ** 252.0 - 1.0) * 100.0
            writer.writerow([dt, *prices, f"{rf_ann_pct:.4f}"])

    assert available_datasets(modern_etfs_csv=csv_path) == [
        "increasing",
        "mixed",
        "big",
        "modern_regimes",
    ]

    # Verify CLI --dataset modern_regimes runs cleanly with RF_PCT_ANN.
    cli_out = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--dataset",
            "modern_regimes",
            "--modern-etfs-csv",
            str(csv_path),
            "--cost-bps",
            "10",
            "--mc-trials",
            "10",
            "--output-dir",
            str(cli_out),
            "--no-write",
        ]
    )
    assert rc == 0

    # Verify chunked v2 web export auto-detects modern_regimes and emits has_risk_free=True.
    web_dir = tmp_path / "web_out"
    written = export_web_data_bundle(
        output_dir=web_dir,
        dataset_names=("modern_regimes",),
        bps_presets=(0.0, 10.0),
        mc_trials=15,
        seed=42,
        modern_etfs_csv=csv_path,
    )
    assert "manifest.json" in written
    assert "ds_modern_regimes.json" in written
    assert "weights_modern_regimes.json" in written

    manifest = json.loads(written["manifest.json"].read_text(encoding="utf-8"))
    assert manifest["dataset_order"] == ["modern_regimes"]
    assert manifest["datasets"]["modern_regimes"]["has_risk_free"] is True
    assert manifest["datasets"]["modern_regimes"]["short_label"] == "Modern ETFs (9)"

    ds_modern = json.loads(written["ds_modern_regimes.json"].read_text(encoding="utf-8"))
    assert ds_modern["has_risk_free"] is True
    assert ds_modern["n_periods"] == synth.n_periods
    assert set(ds_modern["by_bps"].keys()) == {"0", "10"}
    assert len(ds_modern["by_bps"]["10"]["strategies"]) == 25


