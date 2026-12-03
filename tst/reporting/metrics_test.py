"""Tests for backtester causality, turnover/costs, Student-t p-values, and PortfolioMetrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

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
    compute_portfolio_metrics,
    paired_t_test,
    run_portfolio_backtest,
    simulate_random_choice_baseline,
    student_t_two_sided_p_value,
)


def _make_synthetic_dataset(rows: Sequence[tuple[float, ...]]) -> AlignedStockDataset:
    n_periods = len(rows)
    n_assets = len(rows[0])
    tickers = tuple(f"S{i}" for i in range(n_assets))
    price_dates = tuple(f"2020-01-{d:02d}" for d in range(1, n_periods + 2))
    dates = price_dates[1:]

    prices: dict[str, tuple[float, ...]] = {}
    returns: dict[str, tuple[float, ...]] = {}
    for asset_idx, ticker in enumerate(tickers):
        p = [100.0]
        r_list = []
        for row in rows:
            ret = row[asset_idx]
            r_list.append(ret)
            p.append(p[-1] * (1.0 + ret))
        prices[ticker] = tuple(p)
        returns[ticker] = tuple(r_list)

    return AlignedStockDataset(
        tickers=tickers,
        price_dates=price_dates,
        dates=dates,
        prices=prices,
        returns=returns,
        return_matrix=tuple(rows),
        anomalies=(),
        uses_adjusted_close=dict.fromkeys(tickers, True),
    )


def test_student_t_two_sided_p_value_exact_reference_values() -> None:
    # df = 1 (Cauchy): exact analytical p = 1 - (2 / pi) * arctan(|t|)
    for t_val in (0.5, 1.0, 3.0, 12.706204736432095):
        expected = 1.0 - (2.0 / math.pi) * math.atan(abs(t_val))
        assert student_t_two_sided_p_value(t_val, df=1) == pytest.approx(expected, abs=1e-12)

    # Known two-sided 5% critical values for df = 10 and df = 100
    assert student_t_two_sided_p_value(2.2281388519649385, df=10) == pytest.approx(0.05, abs=1e-10)
    assert student_t_two_sided_p_value(-2.2281388519649385, df=10) == pytest.approx(0.05, abs=1e-10)
    assert student_t_two_sided_p_value(1.9839715184496334, df=100) == pytest.approx(0.05, abs=1e-10)

    # Boundary values
    assert student_t_two_sided_p_value(0.0, df=10) == 1.0
    assert student_t_two_sided_p_value(math.inf, df=10) == 0.0
    assert student_t_two_sided_p_value(-math.inf, df=10) == 0.0


def test_paired_t_test_hand_computed_and_edge_cases() -> None:
    a = [0.02, 0.03, 0.01, 0.04, 0.05]
    b = [0.01, 0.01, 0.02, 0.01, 0.02]
    # diffs = [0.01, 0.02, -0.01, 0.03, 0.03], mean = 0.016
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    mean_d = sum(diffs) / len(diffs)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (len(diffs) - 1)
    expected_t = mean_d / math.sqrt(var_d / len(diffs))
    expected_p = student_t_two_sided_p_value(expected_t, df=4)

    t_stat, p_val = paired_t_test(a, b)
    assert t_stat == pytest.approx(expected_t, abs=1e-12)
    assert p_val == pytest.approx(expected_p, abs=1e-12)

    # Identical series -> t = 0, p = 1
    assert paired_t_test(a, a) == (0.0, 1.0)
    # Constant positive shift -> t = +inf, p = 0
    t_inf, p_zero = paired_t_test([x + 0.01 for x in a], a)
    assert math.isinf(t_inf) and t_inf > 0.0
    assert p_zero == 0.0


def _all_strategies() -> list[PortfolioStrategy]:
    return [
        EqualWeightPortfolio(),
        FollowTheLeaderPortfolio(mode="best_asset"),
        FollowTheLeaderPortfolio(mode="simplex"),
        SimplexFTRLPortfolio(regularizer="entropic", eta=0.5),
        SimplexFTRLPortfolio(regularizer="euclidean", eta=0.5),
        ExponentiatedGradientPortfolio(eta=0.5),
        FTRLPredictorPortfolio(reg_func="FTRL_PROXIMAL", loss="logistic"),
        FTRLPredictorPortfolio(reg_func="RDA", loss="huber"),
        FTRLPredictorPortfolio(reg_func="XIAO_RDA", loss="squared"),
        FTRLPredictorPortfolio(reg_func="FOBOS", loss="huber"),
        EpsilonGreedyPortfolio(epsilon=0.2, seed=42),
        RiskManagedPortfolio(
            ExponentiatedGradientPortfolio(eta=0.5),
            max_weight=0.45,
            target_annual_vol=0.15,
            max_drawdown=0.10,
        ),
    ]


def test_strict_zero_lookahead_perturbation_across_all_strategies() -> None:
    """Perturbing future returns from day t0 onward must not affect weights up to day t0."""
    base_rows = [
        (0.01, -0.02, 0.005),
        (-0.015, 0.025, 0.01),
        (0.03, 0.005, -0.01),
        (-0.02, 0.01, 0.02),
        (0.015, -0.01, 0.005),
        (-0.04, -0.03, 0.01),
        (0.02, 0.02, -0.015),
        (0.01, -0.005, 0.025),
        (-0.01, 0.03, -0.02),
        (0.005, -0.015, 0.01),
        (0.025, 0.01, -0.005),
        (-0.02, -0.01, 0.03),
    ]
    t0 = 6
    perturbed_rows = list(base_rows)
    for t in range(t0, len(perturbed_rows)):
        perturbed_rows[t] = (-0.30, 0.50, -0.25)

    ds_base = _make_synthetic_dataset(base_rows)
    ds_pert = _make_synthetic_dataset(perturbed_rows)

    for strat_a, strat_b in zip(_all_strategies(), _all_strategies(), strict=True):
        res_a = run_portfolio_backtest(strat_a, ds_base, cost_bps=10.0)
        res_b = run_portfolio_backtest(strat_b, ds_pert, cost_bps=10.0)

        # Decisions on days 0..t0 (including weights chosen for day t0) must be bit-for-bit equal.
        assert res_a.weights_history[: t0 + 1] == res_b.weights_history[: t0 + 1], (
            f"Lookahead leakage detected in {strat_a.name} weights at or before t0={t0}"
        )
        assert res_a.net_returns[:t0] == res_b.net_returns[:t0], (
            f"Lookahead leakage detected in {strat_a.name} returns before t0={t0}"
        )


class _SwitchingTestStrategy:
    """Deterministic strategy switching [1, 0] -> [0, 1] -> [0, 1] for exact cost tests."""

    def __init__(self, schedule: list[list[float]]) -> None:
        self._schedule = schedule
        self._step = 0

    @property
    def name(self) -> str:
        return "switching_test"

    def reset(self, n_assets: int) -> None:
        self._step = 0

    def select_weights(self) -> list[float]:
        return list(self._schedule[self._step])

    def update(self, asset_returns: object) -> None:
        self._step += 1


def test_drifted_turnover_and_transaction_cost_accounting() -> None:
    rows = [(0.10, 0.00), (0.00, 0.05), (0.00, 0.05)]
    ds = _make_synthetic_dataset(rows)

    # Buy-and-hold asset 0: zero turnover and zero cost drag.
    bah = _SwitchingTestStrategy([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    res_bah = run_portfolio_backtest(bah, ds, cost_bps=25.0)
    assert res_bah.turnovers == pytest.approx((0.0, 0.0, 0.0), abs=1e-15)
    assert res_bah.cumulative_net_returns[-1] == pytest.approx(
        res_bah.cumulative_gross_returns[-1], abs=1e-15
    )

    # Full switch on day 1 from [1, 0] to [0, 1]: exact one-way turnover = 1.0, cost = 10 bps.
    switcher = _SwitchingTestStrategy([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    res_sw = run_portfolio_backtest(switcher, ds, cost_bps=10.0)
    assert res_sw.turnovers == pytest.approx((0.0, 1.0, 0.0), abs=1e-15)
    assert res_sw.transaction_costs == pytest.approx((0.0, 0.001, 0.0), abs=1e-15)
    assert res_sw.net_returns[1] == pytest.approx((1.05) * (1.0 - 0.001) - 1.0, abs=1e-15)

    ew_res = run_portfolio_backtest(EqualWeightPortfolio(), ds, cost_bps=10.0)
    mc = simulate_random_choice_baseline(ds.return_matrix, n_trials=50, cost_bps=10.0, seed=7)
    metrics = compute_portfolio_metrics(
        res_sw,
        dataset=ds,
        equal_weight_result=ew_res,
        mc_random_cum_returns=mc,
    )
    assert metrics.total_cost_drag > 0.0
    assert metrics.cvar_95 >= metrics.var_95 - 1e-12
    assert metrics.best_stock_return is not None
    assert metrics.regret_vs_best_stock == pytest.approx(
        metrics.best_stock_return - metrics.cumulative_return, abs=1e-12
    )
    assert metrics.mc_random_p_value is not None
    assert 0.0 < metrics.mc_random_p_value <= 1.0
    assert metrics.paired_p_value_vs_ew is not None
    assert 0.0 <= metrics.paired_p_value_vs_ew <= 1.0
    assert metrics.newey_west_p_value_vs_ew is not None
    assert 0.0 <= metrics.newey_west_p_value_vs_ew <= 1.0
    assert metrics.probabilistic_sharpe_ratio is not None
    assert 0.0 <= metrics.probabilistic_sharpe_ratio <= 1.0


def test_normal_cdf_and_ppf_precision() -> None:
    from src.reporting.metrics import standard_normal_cdf, standard_normal_ppf

    assert standard_normal_cdf(0.0) == pytest.approx(0.5, abs=1e-15)
    assert standard_normal_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    for p in (1e-6, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-6):
        z = standard_normal_ppf(p)
        assert standard_normal_cdf(z) == pytest.approx(p, abs=1e-12)


def test_newey_west_hac_reduces_to_paired_at_lag0_and_widens_on_ar1() -> None:
    import random

    from src.reporting.metrics import newey_west_paired_t_test

    rng = random.Random(123)
    # Build strongly positively autocorrelated excess series d_t = 0.75 * d_{t-1} + eps_t + 0.001
    diffs: list[float] = []
    val = 0.0
    for _ in range(300):
        val = 0.75 * val + rng.gauss(0.001, 0.01)
        diffs.append(val)
    zeros = [0.0] * len(diffs)

    t_iid, p_iid = paired_t_test(diffs, zeros)
    t_lag0, p_lag0 = newey_west_paired_t_test(diffs, zeros, max_lag=0)
    assert t_lag0 == pytest.approx(t_iid, rel=1e-12)
    assert p_lag0 == pytest.approx(p_iid, rel=1e-12)

    t_hac, p_hac = newey_west_paired_t_test(diffs, zeros)
    # Positive autocorrelation inflates long-run variance, reducing |t| vs IID t-test.
    assert abs(t_hac) < abs(t_iid)
    assert p_hac > p_iid


def test_psr_dsr_effective_trials_and_fdr_properties() -> None:
    import random

    from src.reporting.metrics import (
        adjust_p_values_fdr,
        apply_multiple_testing_adjustments,
        deflated_sharpe_ratio,
        effective_independent_trials,
        probabilistic_sharpe_ratio,
    )

    # 1. Exact effective independent trials bounds: identical -> 1.0, orthogonal -> K.
    s1 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    s2 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
    s3 = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    assert effective_independent_trials([s1, s1, s1, s1]) == pytest.approx(1.0, abs=1e-12)
    assert effective_independent_trials([s1, s2, s3]) == pytest.approx(3.0, abs=1e-12)

    # 2. PSR on positive-mean Gaussian returns > 0.95; DSR decreases as N_eff grows.
    rng = random.Random(99)
    rets = [rng.gauss(0.0015, 0.01) for _ in range(500)]
    psr = probabilistic_sharpe_ratio(rets, adjust_autocorrelation=False)
    assert psr > 0.95
    dsr_1 = deflated_sharpe_ratio(
        rets, sr_variance_daily=0.002, n_trials_eff=1.0, adjust_autocorrelation=False
    )
    dsr_5 = deflated_sharpe_ratio(
        rets, sr_variance_daily=0.002, n_trials_eff=5.0, adjust_autocorrelation=False
    )
    dsr_20 = deflated_sharpe_ratio(
        rets, sr_variance_daily=0.002, n_trials_eff=20.0, adjust_autocorrelation=False
    )
    assert dsr_1 == pytest.approx(psr, rel=1e-12)
    assert dsr_20 < dsr_5 < dsr_1

    # 3. BH and BY FDR monotonicity and BY >= BH conservatism.
    p_vals = [0.005, 0.02, 0.04, 0.50]
    q_bh = adjust_p_values_fdr(p_vals, method="bh")
    q_by = adjust_p_values_fdr(p_vals, method="by")
    assert q_bh == pytest.approx([0.02, 0.04, 0.05333333333333334, 0.50], rel=1e-12)
    for qb, qy, p in zip(q_bh, q_by, p_vals, strict=True):
        assert p <= qb <= qy <= 1.0

    # 4. apply_multiple_testing_adjustments excludes equal_weight from FDR q-values.
    ds = _make_synthetic_dataset([(0.01, -0.005, 0.002)] * 30 + [(-0.005, 0.02, 0.003)] * 30)
    ew_res = run_portfolio_backtest(EqualWeightPortfolio(), ds)
    alt_res = run_portfolio_backtest(ExponentiatedGradientPortfolio(eta=0.5), ds)
    m_ew = compute_portfolio_metrics(ew_res, dataset=ds, equal_weight_result=ew_res)
    m_alt = compute_portfolio_metrics(alt_res, dataset=ds, equal_weight_result=ew_res)
    adjusted = apply_multiple_testing_adjustments([ew_res, alt_res], [m_ew, m_alt])
    assert adjusted[0].bh_q_value_vs_ew is None
    assert adjusted[0].by_q_value_vs_ew is None
    assert adjusted[1].bh_q_value_vs_ew is not None
    assert adjusted[1].by_q_value_vs_ew is not None
    assert adjusted[1].deflated_sharpe_ratio is not None
    assert adjusted[1].effective_trials == pytest.approx(1.0, abs=1e-12)

