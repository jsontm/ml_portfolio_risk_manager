"""Integration tests for main_report benchmark runner and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.cli import main as cli_main
from src.reporting.main_report import run_dataset_benchmark


def test_increasing_opg_and_rda_produce_distinct_headed_csvs(tmp_path: Path) -> None:
    """Regression test: ftrl_increasing_stocks_rda.csv must run RDA and differ from OPG."""
    report = run_dataset_benchmark(
        "increasing",
        cost_bps=10.0,
        mc_trials=50,
        seed=42,
        output_dir=tmp_path,
        max_entries=120,
        write_outputs=True,
    )
    assert report.dataset_name == "increasing"
    assert report.n_periods == 119

    opg_path = tmp_path / "ftrl_increasing_stocks_opg.csv"
    rda_path = tmp_path / "ftrl_increasing_stocks_rda.csv"
    eg_path = tmp_path / "epsilon_greedy_increasing_stocks.csv"
    assert opg_path.is_file()
    assert rda_path.is_file()
    assert eg_path.is_file()

    with opg_path.open("r", encoding="utf-8", newline="") as f_opg:
        opg_rows = list(csv.reader(f_opg))
    with rda_path.open("r", encoding="utf-8", newline="") as f_rda:
        rda_rows = list(csv.reader(f_rda))

    assert opg_rows[0][0] == "date"
    assert rda_rows[0][0] == "date"
    assert len(opg_rows) == 120
    assert len(rda_rows) == 120
    assert opg_rows[1:] != rda_rows[1:]

    metrics_by_name = {m.strategy_name: m for m in report.metrics}
    assert "ftrl_opg" in metrics_by_name
    assert "ftrl_rda" in metrics_by_name
    assert (
        metrics_by_name["ftrl_opg"].cumulative_return
        != metrics_by_name["ftrl_rda"].cumulative_return
    )


def test_cli_json_mode_and_summary_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli_main(
        [
            "--dataset",
            "increasing",
            "--cost-bps",
            "10",
            "--mc-trials",
            "50",
            "--max-entries",
            "60",
            "--output-dir",
            str(tmp_path),
            "--json",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["cost_bps"] == 10.0
    assert payload["mc_trials"] == 50
    assert "increasing" in payload["datasets"]
    inc = payload["datasets"]["increasing"]
    assert inc["n_periods"] == 59
    strategy_names = {s["strategy_name"] for s in inc["strategies"]}
    assert {
        "equal_weight",
        "ftl_best_asset",
        "ftl_simplex_bcrp",
        "simplex_ftrl_entropic",
        "simplex_ftrl_euclidean",
        "exponentiated_gradient",
        "ftrl_opg",
        "ftrl_rda",
        "ftrl_xiao_rda",
        "ftrl_fobos",
        "risk_managed_eg",
        "risk_managed_ftrl_entropic",
        "epsilon_greedy_0.1",
    }.issubset(strategy_names)

    summary_file = tmp_path / "summary_report.json"
    assert summary_file.is_file()
    assert json.loads(summary_file.read_text(encoding="utf-8")) == payload

    # Verify v2 strategies and multiple-testing metrics are present in default suite="all".
    assert {
        "log_barrier_ftrl",
        "soft_bayes",
        "damped_ons",
        "turnover_reg_ftrl_opg",
        "aci_risk_eg",
        "tsallis_inf_bandit",
        "adahedge_meta",
    }.issubset(strategy_names)
    for strat in inc["strategies"]:
        assert strat["deflated_sharpe_ratio"] is not None
        assert strat["effective_trials"] is not None

    # Verify --suite legacy preserves the exact 13 v1 strategies and --cost-sweep works.
    exit_sweep = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-sweep",
            "0,25",
            "--mc-trials",
            "20",
            "--max-entries",
            "40",
            "--no-write",
            "--json",
        ]
    )
    assert exit_sweep == 0
    sweep_out = json.loads(capsys.readouterr().out)
    assert sweep_out["cost_sweep_bps"] == [0.0, 25.0]
    assert len(sweep_out["runs"]["0"]["datasets"]["increasing"]["strategies"]) == 13
    assert len(sweep_out["runs"]["25"]["datasets"]["increasing"]["strategies"]) == 13

