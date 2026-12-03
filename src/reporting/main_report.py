"""Modular benchmark runner generating headed CSVs and summary_report.json."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.api_calls import DEFAULT_DATA_DIR, REPO_ROOT
from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import (
    EpsilonGreedyPortfolio,
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    FollowTheLeaderPortfolio,
    FTRLPredictorPortfolio,
    PortfolioStrategy,
    RiskManagedPortfolio,
    SimplexFTRLPortfolio,
)
from src.reporting.metrics import (
    BacktestResult,
    PortfolioMetrics,
    apply_multiple_testing_adjustments,
    compute_portfolio_metrics,
    run_portfolio_backtest,
    simulate_random_choice_baseline,
)
from src.reporting.report_helpers import (
    write_backtest_csv,
    write_epsilon_sweep_csv,
    write_summary_json,
)

DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "src" / "data" / "output"
EPSILON_SWEEP_VALUES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)

DATASETS: dict[str, tuple[tuple[str, ...], int]] = {
    "increasing": (("AAPL", "GOOGL", "AMZN", "INTC", "MSFT"), 1000),
    "mixed": (("TWTR", "AABA", "GE", "FIT", "TSLA"), 950),
    "big": (
        (
            "AAPL",
            "GOOGL",
            "AMZN",
            "INTC",
            "MSFT",
            "TWTR",
            "AABA",
            "GE",
            "FIT",
            "TSLA",
            "QCOM",
            "SNE",
            "CSCO",
            "ATVI",
            "XLNX",
        ),
        950,
    ),
}


@dataclass(frozen=True)
class DatasetBenchmarkReport:
    """Structured results for one dataset across all benchmarked strategies."""

    dataset_name: str
    tickers: tuple[str, ...]
    start_date: str
    end_date: str
    n_periods: int
    cost_bps: float
    mc_trials: int
    mc_median_return: float
    mc_mean_return: float
    anomaly_count: int
    metrics: tuple[PortfolioMetrics, ...]
    written_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "tickers": list(self.tickers),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "n_periods": self.n_periods,
            "cost_bps": self.cost_bps,
            "mc_trials": self.mc_trials,
            "mc_median_return": self.mc_median_return,
            "mc_mean_return": self.mc_mean_return,
            "anomaly_count": self.anomaly_count,
            "strategies": [m.to_dict() for m in self.metrics],
            "written_files": list(self.written_files),
        }


def build_default_strategies(
    *,
    seed: int = 42,
    cost_bps: float = 0.0,
) -> list[tuple[str, PortfolioStrategy]]:
    """Build the canonical portfolio strategy suite with output CSV filename keys."""
    return [
        ("equal_weight", EqualWeightPortfolio(name="equal_weight")),
        ("ftl", FollowTheLeaderPortfolio(mode="best_asset", name="ftl_best_asset")),
        ("ftl_simplex", FollowTheLeaderPortfolio(mode="simplex", name="ftl_simplex_bcrp")),
        (
            "simplex_ftrl_entropic",
            SimplexFTRLPortfolio(regularizer="entropic", eta=0.5, name="simplex_ftrl_entropic"),
        ),
        (
            "simplex_ftrl_euclidean",
            SimplexFTRLPortfolio(regularizer="euclidean", eta=0.5, name="simplex_ftrl_euclidean"),
        ),
        (
            "exponentiated_gradient",
            ExponentiatedGradientPortfolio(eta=0.5, name="exponentiated_gradient"),
        ),
        (
            "ftrl_opg",
            FTRLPredictorPortfolio(
                reg_func="FTRL_PROXIMAL",
                loss="huber",
                alpha=0.1,
                beta=1.0,
                l1=0.005,
                l2=0.5,
                huber_delta=0.05,
                allocation="softmax",
                temperature=10.0,
                name="ftrl_opg",
            ),
        ),
        (
            "ftrl_rda",
            FTRLPredictorPortfolio(
                reg_func="RDA",
                loss="huber",
                alpha=0.1,
                beta=1.0,
                l1=0.005,
                l2=0.5,
                huber_delta=0.05,
                allocation="softmax",
                temperature=10.0,
                name="ftrl_rda",
            ),
        ),
        (
            "ftrl_xiao_rda",
            FTRLPredictorPortfolio(
                reg_func="XIAO_RDA",
                loss="huber",
                alpha=0.1,
                beta=1.0,
                l1=0.001,
                l2=0.5,
                huber_delta=0.05,
                allocation="softmax",
                temperature=10.0,
                name="ftrl_xiao_rda",
            ),
        ),
        (
            "ftrl_fobos",
            FTRLPredictorPortfolio(
                reg_func="FOBOS",
                loss="huber",
                alpha=0.1,
                beta=1.0,
                l1=0.005,
                l2=0.5,
                huber_delta=0.05,
                allocation="softmax",
                temperature=10.0,
                name="ftrl_fobos",
            ),
        ),
        (
            "risk_managed_eg",
            RiskManagedPortfolio(
                ExponentiatedGradientPortfolio(eta=0.5, name="eg_inner"),
                max_weight=0.35,
                target_annual_vol=0.15,
                max_drawdown=0.15,
                drawdown_scale=0.25,
                recovery_drawdown=0.075,
                vol_on_unscaled=True,
                cost_bps_hint=cost_bps,
                name="risk_managed_eg",
            ),
        ),
        (
            "risk_managed_ftrl_entropic",
            RiskManagedPortfolio(
                SimplexFTRLPortfolio(regularizer="entropic", eta=0.5, name="ftrl_entropic_inner"),
                max_weight=0.35,
                target_annual_vol=0.15,
                max_drawdown=0.15,
                drawdown_scale=0.25,
                recovery_drawdown=0.075,
                vol_on_unscaled=True,
                cost_bps_hint=cost_bps,
                name="risk_managed_ftrl_entropic",
            ),
        ),
        (
            "epsilon_greedy_0.1",
            EpsilonGreedyPortfolio(
                epsilon=0.1,
                seed=seed,
                initial_exploration=True,
                name="epsilon_greedy_0.1",
            ),
        ),
    ]


def _csv_filename_for(dataset_name: str, strategy_key: str) -> str:
    if strategy_key == "ftl":
        return f"ftl_{dataset_name}_stocks.csv"
    if strategy_key == "ftrl_opg":
        return f"ftrl_{dataset_name}_stocks_opg.csv"
    if strategy_key == "ftrl_rda":
        return f"ftrl_{dataset_name}_stocks_rda.csv"
    return f"{strategy_key}_{dataset_name}_stocks.csv"


def run_dataset_benchmark(
    dataset_name: str,
    *,
    cost_bps: float = 0.0,
    mc_trials: int = 500,
    seed: int = 42,
    data_dir: Path | str | None = None,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    max_entries: int | None = None,
    write_outputs: bool = True,
) -> DatasetBenchmarkReport:
    """Run all canonical strategies and baselines on a calendar-aligned dataset."""
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset_name!r}; expected one of {sorted(DATASETS.keys())}."
        )

    tickers, default_entries = DATASETS[dataset_name]
    effective_entries = max_entries if max_entries is not None else default_entries
    dataset = AlignedStockDataset.from_tickers(
        tickers,
        max_entries=effective_entries,
        data_dir=data_dir or DEFAULT_DATA_DIR,
        auto_fetch=False,
    )

    mc_returns = simulate_random_choice_baseline(
        dataset.return_matrix,
        n_trials=mc_trials,
        cost_bps=cost_bps,
        seed=seed,
    )
    sorted_mc = sorted(mc_returns)
    mid = len(sorted_mc) // 2
    mc_median = (
        sorted_mc[mid]
        if len(sorted_mc) % 2 == 1
        else 0.5 * (sorted_mc[mid - 1] + sorted_mc[mid])
    )
    mc_mean = sum(mc_returns) / float(len(mc_returns))

    strategies = build_default_strategies(seed=seed, cost_bps=cost_bps)
    results_by_key: dict[str, BacktestResult] = {}
    for key, strategy in strategies:
        results_by_key[key] = run_portfolio_backtest(strategy, dataset, cost_bps=cost_bps)

    ew_result = results_by_key["equal_weight"]
    metrics_list: list[PortfolioMetrics] = []
    written_files: list[str] = []
    out_path = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR

    ordered_results: list[BacktestResult] = []
    for key, _ in strategies:
        res = results_by_key[key]
        ordered_results.append(res)
        metrics = compute_portfolio_metrics(
            res,
            dataset=dataset,
            equal_weight_result=ew_result,
            mc_random_cum_returns=mc_returns,
        )
        metrics_list.append(metrics)
        if write_outputs and key != "epsilon_greedy_0.1":
            csv_path = write_backtest_csv(
                out_path / _csv_filename_for(dataset_name, key),
                res,
            )
            written_files.append(csv_path.name)

    metrics_list = apply_multiple_testing_adjustments(
        ordered_results,
        metrics_list,
        benchmark_name="equal_weight",
    )

    # Epsilon-greedy multi-epsilon sweep CSV
    sweep_results: list[tuple[float, BacktestResult]] = []
    for offset, eps in enumerate(EPSILON_SWEEP_VALUES):
        eg_strategy = EpsilonGreedyPortfolio(
            epsilon=eps,
            seed=seed + offset,
            initial_exploration=True,
            name=f"epsilon_greedy_{eps:g}",
        )
        eg_res = run_portfolio_backtest(eg_strategy, dataset, cost_bps=cost_bps)
        sweep_results.append((eps, eg_res))

    if write_outputs:
        sweep_path = write_epsilon_sweep_csv(
            out_path / f"epsilon_greedy_{dataset_name}_stocks.csv",
            sweep_results,
        )
        written_files.append(sweep_path.name)

    return DatasetBenchmarkReport(
        dataset_name=dataset_name,
        tickers=dataset.tickers,
        start_date=dataset.start_date,
        end_date=dataset.end_date,
        n_periods=dataset.n_periods,
        cost_bps=cost_bps,
        mc_trials=mc_trials,
        mc_median_return=mc_median,
        mc_mean_return=mc_mean,
        anomaly_count=len(dataset.anomalies),
        metrics=tuple(metrics_list),
        written_files=tuple(written_files),
    )


def run_benchmark_suite(
    dataset_names: Sequence[str] | None = None,
    *,
    cost_bps: float = 0.0,
    mc_trials: int = 500,
    seed: int = 42,
    data_dir: Path | str | None = None,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    max_entries: int | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run benchmarks over selected datasets and optionally persist ``summary_report.json``."""
    names = list(dataset_names) if dataset_names is not None else list(DATASETS.keys())
    reports = [
        run_dataset_benchmark(
            name,
            cost_bps=cost_bps,
            mc_trials=mc_trials,
            seed=seed,
            data_dir=data_dir,
            output_dir=output_dir,
            max_entries=max_entries,
            write_outputs=write_outputs,
        )
        for name in names
    ]

    summary: dict[str, Any] = {
        "cost_bps": cost_bps,
        "mc_trials": mc_trials,
        "seed": seed,
        "datasets": {report.dataset_name: report.to_dict() for report in reports},
    }

    if write_outputs:
        out_path = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        write_summary_json(out_path / "summary_report.json", summary)

    return summary


if __name__ == "__main__":
    run_benchmark_suite()
