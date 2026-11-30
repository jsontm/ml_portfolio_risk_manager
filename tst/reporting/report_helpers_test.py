"""Tests for report_helpers legacy formatters, headed CSV writers, and JSON summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.epsilon_greedy import EpsilonGreedy, StockHistoryArm
from src.model.follow_the_regularized_leader import FollowTheRegularizedLeader
from src.model.portfolio_oco import EpsilonGreedyPortfolio, EqualWeightPortfolio
from src.reporting.metrics import run_portfolio_backtest
from src.reporting.report_helpers import (
    epsilon_greedy_output_formatted,
    ftrl_output_formatted,
    write_backtest_csv,
    write_epsilon_sweep_csv,
    write_summary_json,
)


def test_ftrl_output_formatted_binarizes_logistic_targets() -> None:
    models = [
        FollowTheRegularizedLeader(alpha=0.1, beta=1.0, l1=0.0, l2=0.5, features=1, reg_func="OPG"),
        FollowTheRegularizedLeader(alpha=0.1, beta=1.0, l1=0.0, l2=0.5, features=1, reg_func="OPG"),
    ]
    # Negative returns would raise ValueError if fed directly into logistic loss unbinarized.
    stock_set = [
        [-0.02, -0.01, -0.03, -0.01],
        [0.02, 0.03, 0.01, 0.04],
    ]
    steps, chosen, rewards, cum_rewards = ftrl_output_formatted(models, stock_set, 4)
    assert steps == [1, 2, 3, 4]
    assert len(chosen) == 4
    assert len(rewards) == 4
    # After day 0 (stock 0 down, stock 1 up), stock 1 has higher predicted probability.
    assert chosen[1] == 1
    assert chosen[2] == 1
    assert chosen[3] == 1
    # Verify exact multiplicative compounding.
    wealth = 1.0
    for r, c in zip(rewards, cum_rewards, strict=True):
        wealth *= 1.0 + r
        assert c == pytest.approx(wealth - 1.0, abs=1e-12)


def test_epsilon_greedy_output_formatted_seeded_reproducibility() -> None:
    arms = [StockHistoryArm([0.01, 0.02, -0.01, 0.03]), StockHistoryArm([-0.02, 0.01, 0.02, -0.01])]
    eg1 = EpsilonGreedy(0.2, seed=11)
    eg2 = EpsilonGreedy(0.2, seed=11)
    res1 = epsilon_greedy_output_formatted(eg1, arms, 4)
    res2 = epsilon_greedy_output_formatted(eg2, arms, 4)
    assert res1 == res2
    assert res1[0] == [1, 2, 3, 4]


def test_headed_csv_and_summary_json_writers(tmp_path: Path) -> None:
    ds = AlignedStockDataset.from_tickers(["AAPL", "MSFT"], max_entries=10)
    ew_res = run_portfolio_backtest(EqualWeightPortfolio(), ds, cost_bps=5.0)

    csv_path = write_backtest_csv(tmp_path / "ew.csv", ew_res)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [
        "date",
        "step",
        "chosen_asset",
        "chosen_ticker",
        "gross_return",
        "net_return",
        "turnover",
        "transaction_cost",
        "cumulative_gross_return",
        "cumulative_net_return",
        "cash_weight",
    ]
    assert len(rows) == ds.n_periods + 1
    assert rows[1][0] == ds.dates[0]

    eg_res = run_portfolio_backtest(EpsilonGreedyPortfolio(epsilon=0.1, seed=1), ds, cost_bps=5.0)
    sweep_path = write_epsilon_sweep_csv(tmp_path / "eg_sweep.csv", [(0.1, eg_res), (0.2, eg_res)])
    with sweep_path.open("r", encoding="utf-8", newline="") as handle:
        sweep_rows = list(csv.reader(handle))
    assert sweep_rows[0][0] == "epsilon"
    assert len(sweep_rows) == 2 * ds.n_periods + 1

    json_path = write_summary_json(tmp_path / "summary.json", {"ok": True, "n": ds.n_periods})
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"ok": True, "n": ds.n_periods}
