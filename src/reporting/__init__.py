"""Reporting, backtesting metrics, and benchmark runners."""

from src.reporting.capacity import (
    DEFAULT_CAPACITY_STRATEGIES,
    CapacityPoint,
    CapacityReport,
    StrategyCapacityCurve,
    format_capacity_report,
    run_capacity_sweep,
)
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
from src.reporting.overfitting import (
    STATEFUL_CSCV_CAVEAT,
    CSCVResult,
    MinBTLResult,
    compute_cscv_pbo,
    compute_min_btl,
    compute_return_moments,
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
    "DEFAULT_CAPACITY_STRATEGIES",
    "STATEFUL_CSCV_CAVEAT",
    "BacktestResult",
    "CSCVResult",
    "CapacityPoint",
    "CapacityReport",
    "CostModel",
    "DatasetBenchmarkReport",
    "EProcessResult",
    "MinBTLResult",
    "PortfolioMetrics",
    "StrategyCapacityCurve",
    "adjust_e_values_ebh",
    "block_symmetric_e_process",
    "build_default_strategies",
    "compute_cscv_pbo",
    "compute_min_btl",
    "compute_portfolio_metrics",
    "compute_return_moments",
    "epsilon_greedy_output_formatted",
    "format_capacity_report",
    "ftrl_output_formatted",
    "numeraire_betting_e_process",
    "paired_t_test",
    "regularized_incomplete_beta",
    "run_benchmark_suite",
    "run_capacity_sweep",
    "run_dataset_benchmark",
    "run_portfolio_backtest",
    "simulate_random_choice_baseline",
    "student_t_two_sided_p_value",
    "write_backtest_csv",
    "write_epsilon_sweep_csv",
    "write_summary_json",
]
