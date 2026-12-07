"""Modular benchmark runner generating headed CSVs and summary_report.json."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.data.api_calls import DEFAULT_DATA_DIR, REPO_ROOT
from src.data.json_functions import AlignedStockDataset
from src.model.hierarchical import OnlineSchurPortfolio
from src.model.learning_augmented import BlockRAMPortfolio
from src.model.modern_ops import (
    AdaHedgeMetaPortfolio,
    CompositeCostLBFTRLPortfolio,
    DampedOnlineNewtonPortfolio,
    LogBarrierFTRLPortfolio,
    MultiScaleDiscountedLBFTRLPortfolio,
    SoftBayesPortfolio,
    TsallisINFPortfolio,
    VolumetricBarrierFTRLPortfolio,
)
from src.model.overlays import (
    AdaptiveConformalRiskPortfolio,
    TurnoverRegularizedPortfolio,
)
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
from src.model.regime_ml import (
    BOCPDAdaptiveSchurPortfolio,
    ContextualMetaPortfolio,
)
from src.model.risk_parity import OnlineERCPortfolio
from src.model.signals import LongShortTSMOMPortfolio, OnlineTSMOMPortfolio
from src.reporting.attribution import (
    build_attribution_report_dict,
    compute_suite_attribution,
)
from src.reporting.metrics import (
    BacktestResult,
    CostModel,
    PortfolioMetrics,
    apply_multiple_testing_adjustments,
    compute_portfolio_metrics,
    run_portfolio_backtest,
    simulate_random_choice_baseline,
)
from src.reporting.overfitting import (
    compute_cscv_pbo,
    compute_min_btl,
    compute_return_moments,
)
from src.reporting.report_helpers import (
    write_backtest_csv,
    write_epsilon_sweep_csv,
    write_summary_json,
)
from src.reporting.walk_forward import (
    SelectionMetric,
    WindowMode,
    resolve_default_walk_forward_schedule,
    run_embargoed_walk_forward,
)

DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "src" / "data" / "output"
DEFAULT_MODERN_ETFS_CSV: Path = REPO_ROOT / "src" / "data" / "CSV" / "modern_regimes_etfs.csv"
MODERN_REGIMES_KEY: str = "modern_regimes"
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


def available_datasets(modern_etfs_csv: Path | str | None = None) -> list[str]:
    """Return ordered benchmark dataset keys currently available on disk."""
    names = list(DATASETS.keys())
    csv_path = Path(modern_etfs_csv) if modern_etfs_csv is not None else DEFAULT_MODERN_ETFS_CSV
    if csv_path.is_file():
        names.append(MODERN_REGIMES_KEY)
    return names


def _csv_has_column(csv_path: Path, column_name: str) -> bool:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline()
    columns = [col.strip() for col in header_line.split(",")]
    return column_name in columns


def load_named_dataset(
    dataset_name: str,
    *,
    data_dir: Path | str | None = None,
    modern_etfs_csv: Path | str | None = None,
    max_entries: int | None = None,
) -> AlignedStockDataset:
    """Load a named benchmark universe from bundled JSON caches or modern ETF CSV."""
    if dataset_name == MODERN_REGIMES_KEY:
        csv_path = (
            Path(modern_etfs_csv) if modern_etfs_csv is not None else DEFAULT_MODERN_ETFS_CSV
        )
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Modern ETF CSV dataset not found at {csv_path}. "
                "Generate it with `python3 scripts/fetch_modern_etfs.py --start-date 2007-01-01`."
            )
        rf_col = "RF_PCT_ANN" if _csv_has_column(csv_path, "RF_PCT_ANN") else None
        return AlignedStockDataset.from_adjusted_csv(
            csv_path,
            risk_free_column=rf_col,
            risk_free_mode="annual_pct",
            max_entries=max_entries,
        )

    if dataset_name not in DATASETS:
        valid = [*DATASETS.keys(), MODERN_REGIMES_KEY]
        raise ValueError(f"Unknown dataset {dataset_name!r}; expected one of {valid}.")

    tickers, default_entries = DATASETS[dataset_name]
    effective_entries = max_entries if max_entries is not None else default_entries
    return AlignedStockDataset.from_tickers(
        tickers,
        max_entries=effective_entries,
        data_dir=data_dir or DEFAULT_DATA_DIR,
        auto_fetch=False,
    )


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
    has_risk_free: bool = False
    execution_lag: int = 0
    include_cash_asset: bool = False
    cost_model: CostModel | None = None
    pbo_report: dict[str, Any] | None = None
    walk_forward_report: dict[str, Any] | None = None
    attribution_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
            "has_risk_free": self.has_risk_free,
            "execution_lag": self.execution_lag,
            "include_cash_asset": self.include_cash_asset,
            "strategies": [m.to_dict() for m in self.metrics],
            "written_files": list(self.written_files),
        }
        if self.cost_model is not None and not self.cost_model.is_linear_only:
            payload["cost_model"] = self.cost_model.to_dict()
        if self.pbo_report is not None:
            payload["pbo_report"] = self.pbo_report
        if self.walk_forward_report is not None:
            payload["walk_forward_report"] = self.walk_forward_report
        if self.attribution_report is not None:
            payload["attribution_report"] = self.attribution_report
        return payload


def build_default_strategies(
    *,
    seed: int = 42,
    cost_bps: float = 0.0,
    suite: Literal["all", "legacy"] = "all",
) -> list[tuple[str, PortfolioStrategy]]:
    """Build the canonical portfolio strategy suite with output CSV filename keys.

    ``suite="legacy"`` returns the 13 v1 strategies; ``suite="all"`` (default) appends
    the 18 modern v2-v6 OPS, risk-parity, hierarchical Schur, time-series momentum,
    BOCPD regime-adaptive, bandit, overlay, and contextual meta-allocator strategies
    (hard-capped at 31 total).
    """
    if suite not in {"all", "legacy"}:
        raise ValueError(f"suite must be 'all' or 'legacy', got {suite!r}.")

    legacy: list[tuple[str, PortfolioStrategy]] = [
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
    if suite == "legacy":
        return legacy

    # Scale turnover regularization penalty gently with transaction cost regime.
    kl_penalty = max(0.05, 0.008 * max(10.0, cost_bps))
    modern_additions: list[tuple[str, PortfolioStrategy]] = [
        (
            "log_barrier_ftrl",
            LogBarrierFTRLPortfolio(
                eta=1.5,
                optimism="multiplicative",
                name="log_barrier_ftrl",
            ),
        ),
        (
            "composite_lb_ftrl",
            CompositeCostLBFTRLPortfolio(
                eta=1.5,
                cost_bps_hint=cost_bps,
                optimism="multiplicative",
                name="composite_lb_ftrl",
            ),
        ),
        (
            "dynamic_lb_ftrl",
            MultiScaleDiscountedLBFTRLPortfolio(
                half_lives=(63.0, 189.0, 504.0, None),
                eta=1.5,
                cost_bps_hint=cost_bps,
                ref_horizon=252.0,
                share_alpha=0.002,
                aggregation="bayes",
                optimism="multiplicative",
                name="dynamic_lb_ftrl",
            ),
        ),
        (
            "soft_bayes",
            SoftBayesPortfolio(eta=0.5, adaptive_lr=True, name="soft_bayes"),
        ),
        (
            "damped_ons",
            DampedOnlineNewtonPortfolio(
                beta=0.25,
                damping=4.0,
                scale_damping_by_dim=True,
                refresh_interval=250,
                name="damped_ons",
            ),
        ),
        (
            "ls_tsmom",
            LongShortTSMOMPortfolio(
                long_horizons=(21, 63, 126, 252),
                short_horizons=(63, 126, 252),
                vol_half_life=63.0,
                target_annual_vol=0.12,
                long_signal_scale=1.5,
                short_signal_scale=1.25,
                short_deadzone=0.35,
                short_vol_fraction=0.85,
                max_long_weight=0.35,
                max_single_short=0.20,
                max_short_gross=0.50,
                max_gross_leverage=1.0,
                short_borrow_bps=50.0,
                min_obs=21,
                rebalance_every=5,
                trade_smoothing=0.25,
                name="ls_tsmom",
            ),
        ),
        (
            "vb_ftrl",
            VolumetricBarrierFTRLPortfolio(
                beta=0.5,
                damping_per_asset=0.5,
                log_barrier_weight=0.05,
                vol_barrier_weight=0.30,
                barrier_mu=1.0,
                scale_barrier_by_dim=True,
                name="vb_ftrl",
            ),
        ),
        (
            "online_erc",
            OnlineERCPortfolio(
                ewma_decay=0.5 ** (1.0 / 63.0),
                shrinkage=0.25,
                rebalance_every=10,
                name="online_erc",
            ),
        ),
        (
            "online_schur",
            OnlineSchurPortfolio(
                gamma=0.5,
                space="corr",
                ewma_decay=0.5 ** (1.0 / 63.0),
                shrinkage=0.25,
                rebalance_every=21,
                name="online_schur",
            ),
        ),
        (
            "tsmom_vol_scaled",
            OnlineTSMOMPortfolio(
                horizons=(21, 63, 126, 252),
                vol_half_life=63.0,
                target_annual_vol=0.12,
                signal_scale=1.5,
                min_obs=21,
                rebalance_every=5,
                trade_smoothing=0.25,
                max_weight=0.35,
                name="tsmom_vol_scaled",
            ),
        ),
        (
            "turnover_reg_ftrl_opg",
            TurnoverRegularizedPortfolio(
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
                    name="ftrl_opg_inner",
                ),
                turnover_penalty=kl_penalty,
                mode="l1_kl",
                name="turnover_reg_ftrl_opg",
            ),
        ),
        (
            "aci_risk_eg",
            AdaptiveConformalRiskPortfolio(
                ExponentiatedGradientPortfolio(eta=0.5, name="eg_aci_inner"),
                target_alpha=0.05,
                var_budget=0.018,
                risk_measure="var",
                max_weight=0.35,
                cal_window=120,
                min_cal_observations=20,
                min_exposure=0.15,
                exposure_deadband=0.05,
                name="aci_risk_eg",
            ),
        ),
        (
            "aci_cvar_eg",
            AdaptiveConformalRiskPortfolio(
                ExponentiatedGradientPortfolio(eta=0.5, name="eg_aci_cvar_inner"),
                target_alpha=0.05,
                var_budget=0.024,
                risk_measure="cvar",
                reentry_smoothing=0.35,
                max_weight=0.35,
                cal_window=120,
                min_cal_observations=20,
                min_exposure=0.15,
                exposure_deadband=0.05,
                name="aci_cvar_eg",
            ),
        ),
        (
            "tsallis_inf_bandit",
            TsallisINFPortfolio(
                eta=1.0,
                return_clip=0.15,
                min_hold_days=1,
                coupling="maximal",
                seed=seed,
                name="tsallis_inf_bandit",
            ),
        ),
        (
            "block_ram",
            BlockRAMPortfolio(
                block_days=10,
                hysteresis_z=0.20,
                robustness_floor=0.90,
                max_bucket_share=0.35,
                contraction_gamma=0.0,
                horizons=(21, 63, 126),
                vol_half_life=63.0,
                min_obs=21,
                name="block_ram",
            ),
        ),
        (
            "fixed_share_adahedge",
            AdaHedgeMetaPortfolio(
                [
                    ExponentiatedGradientPortfolio(eta=0.5, name="fs_meta_eg"),
                    CompositeCostLBFTRLPortfolio(
                        eta=1.5,
                        cost_bps_hint=cost_bps,
                        optimism="multiplicative",
                        name="fs_meta_comp_lb",
                    ),
                    SoftBayesPortfolio(eta=0.5, adaptive_lr=True, name="fs_meta_soft_bayes"),
                    AdaptiveConformalRiskPortfolio(
                        ExponentiatedGradientPortfolio(eta=0.5, name="fs_meta_aci_inner"),
                        target_alpha=0.05,
                        var_budget=0.024,
                        risk_measure="cvar",
                        reentry_smoothing=0.35,
                        max_weight=0.35,
                        cal_window=120,
                        min_cal_observations=20,
                        min_exposure=0.15,
                        exposure_deadband=0.05,
                        name="fs_meta_aci_cvar",
                    ),
                ],
                cost_bps_hint=cost_bps,
                share_alpha=0.015,
                name="fixed_share_adahedge",
            ),
        ),
        (
            "bocpd_schur",
            BOCPDAdaptiveSchurPortfolio(
                gamma=0.5,
                space="corr",
                slow_half_life=63.0,
                fast_half_life=15.0,
                shrinkage=0.25,
                rebalance_every=21,
                stress_cooldown=5,
                min_exposure=0.35,
                stress_ewma_alpha=0.25,
                hazard_rate=1.0 / 126.0,
                max_run_length=250,
                short_run_window=21,
                max_active_bins=24,
                name="bocpd_schur",
            ),
        ),
        (
            "contextual_meta",
            ContextualMetaPortfolio(
                [
                    CompositeCostLBFTRLPortfolio(
                        eta=1.5,
                        cost_bps_hint=cost_bps,
                        optimism="multiplicative",
                        name="ctx_meta_comp_lb",
                    ),
                    OnlineSchurPortfolio(
                        gamma=0.5,
                        space="corr",
                        ewma_decay=0.5 ** (1.0 / 63.0),
                        shrinkage=0.25,
                        rebalance_every=21,
                        name="ctx_meta_schur",
                    ),
                    OnlineTSMOMPortfolio(
                        horizons=(21, 63, 126, 252),
                        vol_half_life=63.0,
                        target_annual_vol=0.12,
                        signal_scale=1.5,
                        min_obs=21,
                        rebalance_every=5,
                        trade_smoothing=0.25,
                        max_weight=0.35,
                        name="ctx_meta_tsmom",
                    ),
                    AdaptiveConformalRiskPortfolio(
                        ExponentiatedGradientPortfolio(eta=0.5, name="ctx_meta_aci_inner"),
                        target_alpha=0.05,
                        var_budget=0.024,
                        risk_measure="cvar",
                        reentry_smoothing=0.35,
                        max_weight=0.35,
                        cal_window=120,
                        min_cal_observations=20,
                        min_exposure=0.15,
                        exposure_deadband=0.05,
                        name="ctx_meta_aci_cvar",
                    ),
                ],
                cost_bps_hint=cost_bps,
                learning_rate=0.30,
                adagrad_beta=0.05,
                l2_reg=2.5,
                rebalance_every=5,
                meta_l1_penalty=0.06,
                min_expert_weight=0.05,
                name="contextual_meta",
            ),
        ),
    ]
    return legacy + modern_additions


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
    cost_model: CostModel | None = None,
    execution_lag: int = 0,
    include_cash_asset: bool = False,
    mc_trials: int = 500,
    seed: int = 42,
    suite: Literal["all", "legacy"] = "all",
    data_dir: Path | str | None = None,
    modern_etfs_csv: Path | str | None = None,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    max_entries: int | None = None,
    write_outputs: bool = True,
    include_pbo: bool = False,
    include_walk_forward: bool = False,
    wf_train_days: int | None = None,
    wf_test_days: int | None = None,
    wf_embargo_days: int = 21,
    wf_metric: SelectionMetric = "sharpe",
    wf_window_mode: WindowMode = "expanding",
    wf_top_m: int = 1,
    include_attribution: bool = False,
) -> DatasetBenchmarkReport:
    """Run all canonical strategies and baselines on a calendar-aligned dataset."""
    dataset = load_named_dataset(
        dataset_name,
        data_dir=data_dir,
        modern_etfs_csv=modern_etfs_csv,
        max_entries=max_entries,
    )
    if include_cash_asset:
        dataset = dataset.with_cash_asset()

    effective_linear_bps = cost_model.linear_bps if cost_model is not None else cost_bps

    mc_returns = simulate_random_choice_baseline(
        dataset.return_matrix,
        n_trials=mc_trials,
        cost_bps=effective_linear_bps,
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

    strategies = build_default_strategies(
        seed=seed, cost_bps=effective_linear_bps, suite=suite
    )
    results_by_key: dict[str, BacktestResult] = {}
    for key, strategy in strategies:
        results_by_key[key] = run_portfolio_backtest(
            strategy,
            dataset,
            cost_bps=effective_linear_bps,
            cost_model=cost_model,
            execution_lag=execution_lag,
        )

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

    pbo_payload: dict[str, Any] | None = None
    if include_pbo:
        non_ew_results = [r for r in ordered_results if r.strategy_name != "equal_weight"]
        non_ew_metrics = [m for m in metrics_list if m.strategy_name != "equal_weight"]
        if len(non_ew_results) >= 2 and dataset.n_periods >= 200:
            cscv = compute_cscv_pbo(
                {r.strategy_name: r.net_returns for r in non_ew_results},
                risk_free_returns=dataset.risk_free_returns,
                n_blocks=10,
                min_obs=200,
            )
            top_metric = max(non_ew_metrics, key=lambda m: m.sharpe_ratio)
            top_result = next(
                r for r in non_ew_results if r.strategy_name == top_metric.strategy_name
            )
            skew, ex_kurt, ac1 = compute_return_moments(
                top_result.net_returns,
                risk_free_returns=dataset.risk_free_returns,
            )
            min_btl = compute_min_btl(
                top_metric.sharpe_ratio,
                n_trials=len(non_ew_results),
                effective_trials=top_metric.effective_trials,
                observed_years=float(dataset.n_periods) / 252.0,
                skewness=skew,
                excess_kurtosis=ex_kurt,
                ac1=ac1,
            )
            pbo_payload = {
                "cscv": cscv.to_dict(),
                "top_strategy": top_metric.strategy_name,
                "min_btl": min_btl.to_dict(),
            }
        else:
            pbo_payload = {
                "cscv": None,
                "top_strategy": None,
                "min_btl": None,
                "skipped_reason": (
                    f"Insufficient observations ({dataset.n_periods} < 200) or strategies "
                    f"({len(non_ew_results)} < 2) for reliable S=10 CSCV PBO."
                ),
            }

    wf_payload: dict[str, Any] | None = None
    if include_walk_forward:
        non_ew_map = {
            r.strategy_name: r for r in ordered_results if r.strategy_name != "equal_weight"
        }
        def_train, def_test, _ = resolve_default_walk_forward_schedule(dataset.n_periods)
        eff_train = wf_train_days if wf_train_days is not None else def_train
        eff_test = wf_test_days if wf_test_days is not None else def_test
        try:
            wf_res = run_embargoed_walk_forward(
                dataset,
                non_ew_map,
                dataset_name=dataset_name,
                equal_weight_result=ew_result,
                min_train_days=eff_train,
                test_days=eff_test,
                embargo_days=wf_embargo_days,
                selection_metric=wf_metric,
                window_mode=wf_window_mode,
                top_m=wf_top_m,
                cost_bps=effective_linear_bps,
                cost_model=cost_model,
            )
            wf_payload = wf_res.to_dict()
        except ValueError as exc:
            wf_payload = {
                "dataset": dataset_name,
                "skipped_reason": str(exc),
            }

    attribution_payload: dict[str, Any] | None = None
    if include_attribution:
        try:
            factor_set, attrs = compute_suite_attribution(
                dataset,
                ordered_results,
                dataset_name=dataset_name,
            )
            attribution_payload = build_attribution_report_dict(factor_set, attrs)
        except ValueError as exc:
            attribution_payload = {
                "dataset": dataset_name,
                "skipped_reason": str(exc),
            }

    # Epsilon-greedy multi-epsilon sweep CSV
    sweep_results: list[tuple[float, BacktestResult]] = []
    for offset, eps in enumerate(EPSILON_SWEEP_VALUES):
        eg_strategy = EpsilonGreedyPortfolio(
            epsilon=eps,
            seed=seed + offset,
            initial_exploration=True,
            name=f"epsilon_greedy_{eps:g}",
        )
        eg_res = run_portfolio_backtest(
            eg_strategy,
            dataset,
            cost_bps=effective_linear_bps,
            cost_model=cost_model,
            execution_lag=execution_lag,
        )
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
        cost_bps=effective_linear_bps,
        mc_trials=mc_trials,
        mc_median_return=mc_median,
        mc_mean_return=mc_mean,
        anomaly_count=len(dataset.anomalies),
        metrics=tuple(metrics_list),
        written_files=tuple(written_files),
        has_risk_free=dataset.risk_free_returns is not None,
        execution_lag=execution_lag,
        include_cash_asset=include_cash_asset,
        cost_model=cost_model,
        pbo_report=pbo_payload,
        walk_forward_report=wf_payload,
        attribution_report=attribution_payload,
    )


def run_benchmark_suite(
    dataset_names: Sequence[str] | None = None,
    *,
    cost_bps: float = 0.0,
    cost_model: CostModel | None = None,
    execution_lag: int = 0,
    include_cash_asset: bool = False,
    mc_trials: int = 500,
    seed: int = 42,
    suite: Literal["all", "legacy"] = "all",
    data_dir: Path | str | None = None,
    modern_etfs_csv: Path | str | None = None,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    max_entries: int | None = None,
    write_outputs: bool = True,
    include_pbo: bool = False,
    include_walk_forward: bool = False,
    wf_train_days: int | None = None,
    wf_test_days: int | None = None,
    wf_embargo_days: int = 21,
    wf_metric: SelectionMetric = "sharpe",
    wf_window_mode: WindowMode = "expanding",
    wf_top_m: int = 1,
    include_attribution: bool = False,
) -> dict[str, Any]:
    """Run benchmarks over selected datasets and optionally persist ``summary_report.json``."""
    names = (
        list(dataset_names)
        if dataset_names is not None
        else available_datasets(modern_etfs_csv=modern_etfs_csv)
    )
    reports = [
        run_dataset_benchmark(
            name,
            cost_bps=cost_bps,
            cost_model=cost_model,
            execution_lag=execution_lag,
            include_cash_asset=include_cash_asset,
            mc_trials=mc_trials,
            seed=seed,
            suite=suite,
            data_dir=data_dir,
            modern_etfs_csv=modern_etfs_csv,
            output_dir=output_dir,
            max_entries=max_entries,
            write_outputs=write_outputs,
            include_pbo=include_pbo,
            include_walk_forward=include_walk_forward,
            wf_train_days=wf_train_days,
            wf_test_days=wf_test_days,
            wf_embargo_days=wf_embargo_days,
            wf_metric=wf_metric,
            wf_window_mode=wf_window_mode,
            wf_top_m=wf_top_m,
            include_attribution=include_attribution,
        )
        for name in names
    ]

    effective_linear_bps = cost_model.linear_bps if cost_model is not None else cost_bps
    summary: dict[str, Any] = {
        "cost_bps": effective_linear_bps,
        "execution_lag": execution_lag,
        "include_cash_asset": include_cash_asset,
        "mc_trials": mc_trials,
        "seed": seed,
        "suite": suite,
        "datasets": {report.dataset_name: report.to_dict() for report in reports},
    }
    if cost_model is not None and not cost_model.is_linear_only:
        summary["cost_model"] = cost_model.to_dict()

    if write_outputs:
        out_path = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        write_summary_json(out_path / "summary_report.json", summary)

    return summary


if __name__ == "__main__":
    run_benchmark_suite()
