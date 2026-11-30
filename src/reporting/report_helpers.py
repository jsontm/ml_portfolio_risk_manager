"""Reporting helpers for legacy strategy outputs, headed CSVs, and JSON summaries."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.model.epsilon_greedy import EpsilonGreedy, StockHistoryArm
from src.model.follow_the_regularized_leader import FollowTheRegularizedLeader
from src.reporting.metrics import BacktestResult


def epsilon_greedy_output_formatted(
    epsilon_greedy_instance: EpsilonGreedy,
    arms: Sequence[StockHistoryArm],
    number_of_entries: int,
) -> tuple[list[int], list[int], list[float], list[float]]:
    """Run an Epsilon-Greedy bandit over historical stock arms and return step traces."""
    if number_of_entries < 0:
        raise ValueError(f"number_of_entries must be >= 0, got {number_of_entries!r}.")
    if not arms:
        raise ValueError("arms must be non-empty.")

    iterator: list[int] = [0] * number_of_entries
    chosen_arms: list[int] = [0] * number_of_entries
    rewards: list[float] = [0.0] * number_of_entries
    cumulative_rewards: list[float] = [0.0] * number_of_entries
    epsilon_greedy_instance.initialize(len(arms))

    wealth = 1.0
    for i in range(number_of_entries):
        iterator[i] = i + 1
        chosen_arm = epsilon_greedy_instance.arm_selection()
        chosen_arms[i] = chosen_arm
        reward = arms[chosen_arm].draw(i)
        rewards[i] = reward

        wealth *= 1.0 + reward
        cumulative_rewards[i] = wealth - 1.0
        epsilon_greedy_instance.update(chosen_arm, reward)

    return iterator, chosen_arms, rewards, cumulative_rewards


def ftrl_output_formatted(
    ftrl_model_set: Sequence[FollowTheRegularizedLeader],
    stock_set: Sequence[Sequence[float]],
    number_of_entries: int,
    *,
    binarize_logistic: bool = True,
) -> tuple[list[int], list[int], list[float], list[float]]:
    """Run per-stock FTRL models causally over historical returns and return step traces.

    When a model uses ``loss == 'logistic'`` and ``binarize_logistic=True``, continuous
    returns ``r_t`` are binarized to ``1.0 if r_t > 0.0 else 0.0`` so targets match the
    logistic likelihood instead of feeding raw returns into log-loss.
    """
    if number_of_entries < 0:
        raise ValueError(f"number_of_entries must be >= 0, got {number_of_entries!r}.")
    if not stock_set or len(ftrl_model_set) != len(stock_set):
        raise ValueError("ftrl_model_set and stock_set must be non-empty with equal length.")

    n_stocks = len(stock_set)
    iterator: list[int] = [0] * number_of_entries
    chosen_stocks: list[int] = [0] * number_of_entries
    rewards: list[float] = [0.0] * number_of_entries
    cumulative_rewards: list[float] = [0.0] * number_of_entries

    wealth = 1.0
    for i in range(number_of_entries):
        iterator[i] = i + 1
        # 1. Predict strictly before seeing day i returns.
        predictions = [model.predict() for model in ftrl_model_set]
        best_idx = max(range(n_stocks), key=predictions.__getitem__)
        chosen_stocks[i] = best_idx

        # 2. Realize returns on day i.
        possible_rewards = [float(stock_set[j][i]) for j in range(n_stocks)]
        day_reward = possible_rewards[best_idx]
        rewards[i] = day_reward
        wealth *= 1.0 + day_reward
        cumulative_rewards[i] = wealth - 1.0

        # 3. Update models strictly after return realization.
        for j, model in enumerate(ftrl_model_set):
            raw_r = possible_rewards[j]
            target = (
                (1.0 if raw_r > 0.0 else 0.0)
                if (model.loss == "logistic" and binarize_logistic)
                else raw_r
            )
            model.update(predictions[j], target)

    return iterator, chosen_stocks, rewards, cumulative_rewards


def write_backtest_csv(path: Path | str, result: BacktestResult) -> Path:
    """Write a headed daily backtest trace CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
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
        )
        for idx, date in enumerate(result.dates):
            asset_idx = result.chosen_assets[idx]
            writer.writerow(
                [
                    date,
                    idx + 1,
                    asset_idx,
                    result.tickers[asset_idx],
                    f"{result.gross_returns[idx]:.6f}",
                    f"{result.net_returns[idx]:.6f}",
                    f"{result.turnovers[idx]:.6f}",
                    f"{result.transaction_costs[idx]:.6f}",
                    f"{result.cumulative_gross_returns[idx]:.6f}",
                    f"{result.cumulative_net_returns[idx]:.6f}",
                    f"{result.cash_weights[idx]:.6f}",
                ]
            )
    return target


def write_epsilon_sweep_csv(
    path: Path | str,
    results_by_epsilon: Sequence[tuple[float, BacktestResult]],
) -> Path:
    """Write a headed CSV covering an Epsilon-Greedy sweep across multiple epsilon values."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "epsilon",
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
            ]
        )
        for epsilon, result in results_by_epsilon:
            for idx, date in enumerate(result.dates):
                asset_idx = result.chosen_assets[idx]
                writer.writerow(
                    [
                        f"{epsilon:g}",
                        date,
                        idx + 1,
                        asset_idx,
                        result.tickers[asset_idx],
                        f"{result.gross_returns[idx]:.6f}",
                        f"{result.net_returns[idx]:.6f}",
                        f"{result.turnovers[idx]:.6f}",
                        f"{result.transaction_costs[idx]:.6f}",
                        f"{result.cumulative_gross_returns[idx]:.6f}",
                        f"{result.cumulative_net_returns[idx]:.6f}",
                    ]
                )
    return target


def write_summary_json(path: Path | str, summary: Mapping[str, Any]) -> Path:
    """Atomically write the structured benchmark summary JSON report."""
    target = Path(path)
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
            json.dump(summary, tmp_file, indent=2)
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
