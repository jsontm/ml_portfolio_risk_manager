"""Reporting, backtesting metrics, and benchmark runners."""

from src.reporting.evalues import (
    EProcessResult,
    adjust_e_values_ebh,
    block_symmetric_e_process,
    numeraire_betting_e_process,
)
from src.reporting.main_report import (
    DATASETS,
    DatasetBenchmarkReport,
    build_default_strategies,
    run_benchmark_suite,
    run_dataset_benchmark,
)
from src.reporting.metrics import (
    BacktestResult,
    CostModel,
    PortfolioMetrics,
    compute_portfolio_metrics,
    paired_t_test,
    regularized_incomplete_beta,
    run_portfolio_backtest,
    simulate_random_choice_baseline,
    student_t_two_sided_p_value,
)
from src.reporting.report_helpers import (
    epsilon_greedy_output_formatted,
    ftrl_output_formatted,
    write_backtest_csv,
    write_epsilon_sweep_csv,
    write_summary_json,
)

__all__ = [
    "DATASETS",
    "BacktestResult",
    "CostModel",
    "DatasetBenchmarkReport",
    "EProcessResult",
    "PortfolioMetrics",
    "adjust_e_values_ebh",
    "block_symmetric_e_process",
    "build_default_strategies",
    "compute_portfolio_metrics",
    "epsilon_greedy_output_formatted",
    "ftrl_output_formatted",
    "numeraire_betting_e_process",
    "paired_t_test",
    "regularized_incomplete_beta",
    "run_benchmark_suite",
    "run_dataset_benchmark",
    "run_portfolio_backtest",
    "simulate_random_choice_baseline",
    "student_t_two_sided_p_value",
    "write_backtest_csv",
    "write_epsilon_sweep_csv",
    "write_summary_json",
]
