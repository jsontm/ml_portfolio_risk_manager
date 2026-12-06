"""Tests for nonparametric e-CUSUM / e-SR changepoint e-detectors and EDetectorRiskOverlay."""

from __future__ import annotations

import math
import random

import pytest

from src.data.json_functions import AlignedStockDataset
from src.model.overlays import EDetectorRiskOverlay
from src.model.portfolio_oco import EqualWeightPortfolio
from src.reporting.evalues import (
    bounded_mean_e_detector,
    correlation_flip_e_detector,
    e_cusum_detector,
    e_sr_detector,
    reverse_numeraire_decay_detector,
    sign_alpha_decay_detector,
    var_calibration_break_detector,
)
from src.reporting.main_report import load_named_dataset
from src.reporting.metrics import run_portfolio_backtest


def test_e_cusum_and_e_sr_exact_recursions_and_convex_mixture() -> None:
    """Verify exact hand-computed scalar and 2D convex-mixture recursions and C_t <= R_t."""
    factors_1d = [0.8, 1.5, 2.0, 0.5, 3.0]
    # Exact manual e-CUSUM: C_t = max(C_{t-1}, 1) * f_t, C_0 = 0
    # t=0: 1*0.8 = 0.8; t=1: 1*1.5 = 1.5; t=2: 1.5*2.0 = 3.0; t=3: 3.0*0.5 = 1.5; t=4: 1.5*3.0 = 4.5
    cs = e_cusum_detector(factors_1d, threshold=2.5, return_trace=True)
    assert cs.final_value == pytest.approx(4.5, rel=1e-12)
    assert cs.max_value == pytest.approx(4.5, rel=1e-12)
    assert cs.first_alarm_index == 2
    assert cs.alarm_count == 2  # t=2 (3.0) and t=4 (4.5)

    # Exact manual e-SR: R_t = (R_{t-1} + 1) * f_t, R_0 = 0
    # t=0: 0.8; t=1: 1.8*1.5 = 2.7; t=2: 3.7*2.0 = 7.4; t=3: 8.4*0.5 = 4.2; t=4: 5.2*3.0 = 15.6
    sr = e_sr_detector(factors_1d, threshold=2.5, return_trace=True)
    assert sr.final_value == pytest.approx(15.6, rel=1e-12)
    assert sr.max_value == pytest.approx(15.6, rel=1e-12)
    assert sr.first_alarm_index == 1
    assert sr.alarm_count == 4
    assert sr.log10_trace is not None and cs.log10_trace is not None
    for c_log, r_log in zip(cs.log10_trace, sr.log10_trace, strict=True):
        assert c_log <= r_log + 1e-12

    # Verify 2D grid uses exact uniform convex averaging (1/K) * sum_k M_{t,k}, never max_k.
    grid = [(0.5, 2.0), (1.0, 2.0)]
    # Col 0 e-SR: R0=0.5, R1=(0.5+1)*1.0=1.5
    # Col 1 e-SR: R0=2.0, R1=(2.0+1)*2.0=6.0
    # Uniform mix at t=1: 0.5 * (1.5 + 6.0) = 3.75 (NOT max = 6.0!)
    sr_mix = e_sr_detector(grid, threshold=10.0)
    assert sr_mix.final_value == pytest.approx(3.75, rel=1e-12)
    assert sr_mix.first_alarm_index is None

    # Zero factor resets cleanly without NaN or crashing.
    sr_zero = e_sr_detector([2.0, 0.0, 3.0], threshold=10.0)
    assert sr_zero.final_value == pytest.approx(3.0, rel=1e-12)


def test_garch_dependent_null_arl_control_and_no_overflow() -> None:
    """Convex-averaged e-SR and e-CUSUM maintain ARL >= threshold under GARCH(1,1) dependence."""
    rng = random.Random(2026)
    threshold = 50.0
    horizon = 500
    n_paths = 160
    sr_stop_times: list[int] = []
    cs_stop_times: list[int] = []

    for _ in range(n_paths):
        # Dependent GARCH(1,1) volatility clustering with zero-mean heavy-tailed signs:
        # conditional P(r_t < 0 | F_{t-1}) = 0.50 exactly despite strong serial vol clustering.
        h_var = 0.0002
        obs: list[float] = []
        for _ in range(horizon):
            u = rng.random() - 0.5
            z = -math.copysign(1.0, u) * math.log(max(1e-12, 1.0 - 2.0 * abs(u)))
            r_t = math.sqrt(h_var) * z
            h_var = 1e-6 + 0.12 * (r_t * r_t) + 0.85 * h_var
            obs.append(1.0 if r_t < 0.0 else 0.0)

        res_sr = bounded_mean_e_detector(
            obs,
            null_mean=0.50,
            detector="e_sr",
            threshold=threshold,
        )
        res_cs = bounded_mean_e_detector(
            obs,
            null_mean=0.50,
            detector="e_cusum",
            threshold=threshold,
        )
        sr_t = (res_sr.first_alarm_index + 1) if res_sr.first_alarm_index is not None else horizon
        cs_t = (res_cs.first_alarm_index + 1) if res_cs.first_alarm_index is not None else horizon
        assert cs_t >= sr_t  # Deterministic dominance C_t <= R_t => N^{CS} >= N^{SR}
        sr_stop_times.append(sr_t)
        cs_stop_times.append(cs_t)

    # Under E[N] >= threshold = 50 (right-censoring at 500 only lowers the sample mean),
    # empirical mean stopping time must satisfy E[N^{CS}] >= E[N^{SR}] >= threshold.
    mean_sr = sum(sr_stop_times) / float(n_paths)
    mean_cs = sum(cs_stop_times) / float(n_paths)
    assert mean_sr >= threshold
    assert mean_cs >= mean_sr

    # Verify log-space recursion never overflows float64 on a 10,000-step sustained shift.
    long_shift = [0.95] * 10_000
    long_res = bounded_mean_e_detector(
        long_shift,
        null_mean=0.50,
        detector="e_sr",
        threshold=500.0,
        return_trace=True,
    )
    assert math.isfinite(long_res.final_value)
    assert long_res.first_alarm_index is not None and long_res.first_alarm_index < 25


def test_var_calibration_break_and_alpha_decay_detection_power() -> None:
    """Bounded e-SR/e-CUSUM catch VaR breaks and alpha decay fast with zero pre-change alarms."""
    rng = random.Random(42)

    # 1. VaR calibration break: 4.5% exceedance rate for 300d, then jumps to 25% for 120d.
    losses: list[float] = []
    pred_vars: list[float] = []
    for t in range(420):
        p_exc = 0.045 if t < 300 else 0.25
        pred_vars.append(0.02)
        losses.append(0.03 if rng.random() < p_exc else 0.005)
    var_res = var_calibration_break_detector(losses, pred_vars, alpha=0.05, threshold=500.0)
    assert var_res.first_alarm_index is not None
    assert 300 <= var_res.first_alarm_index <= 360

    # 2. Sign alpha decay: 46% underperformance for 250d, then decays to 78% underperformance.
    strat_r: list[float] = []
    bench_r: list[float] = []
    for t in range(370):
        p_under = 0.46 if t < 250 else 0.78
        bench_r.append(0.001)
        strat_r.append(-0.002 if rng.random() < p_under else 0.004)
    decay_res = sign_alpha_decay_detector(
        strat_r,
        bench_r,
        detector="e_cusum",
        threshold=500.0,
    )
    assert decay_res.first_alarm_index is not None
    assert 250 <= decay_res.first_alarm_index <= 310

    # 3. Reverse-numeraire decay handles deep tail losses cleanly without boundedness assumptions.
    rev_strat = [0.001] * 100 + [-0.03] * 120
    rev_bench = [0.001] * 100 + [0.015] * 120
    rev_strat[110] = -0.35  # Heavy-tailed shock well outside [-0.1, 0.1]
    rev_res = reverse_numeraire_decay_detector(rev_strat, rev_bench, threshold=100.0)
    assert rev_res.first_alarm_index is not None
    assert 100 <= rev_res.first_alarm_index <= 165


def test_real_20y_modern_regimes_spy_tlt_correlation_flip_detection() -> None:
    """On 20Y modern_regimes, e-SR has zero 2007-2021 false alarms and catches 2022 flip."""
    ds = load_named_dataset("modern_regimes")
    spy = ds.returns["SPY"]
    tlt = ds.returns["TLT"]

    res = correlation_flip_e_detector(
        spy,
        tlt,
        detector="e_sr",
        threshold=500.0,
        dates=ds.dates,
        return_trace=True,
    )
    assert res.first_alarm_date is not None
    assert res.first_alarm_date.startswith("2022-"), (
        f"Expected first stock-bond flip alarm in 2022 (zero false alarms 2007-2021), "
        f"got {res.first_alarm_date!r}."
    )
    assert res.final_value > 1e5
    assert res.log10_trace is not None and len(res.log10_trace) == ds.n_periods


def _build_overlay_dataset(rows: list[tuple[float, ...]]) -> AlignedStockDataset:
    n_periods = len(rows)
    tickers = ("A", "B", "C", "D")
    prices: dict[str, list[float]] = {t: [100.0] for t in tickers}
    for row in rows:
        for j, t in enumerate(tickers):
            prices[t].append(prices[t][-1] * max(1e-6, 1.0 + row[j]))
    price_dates = tuple(
        f"{2021 + (i // 336):04d}-{((i % 336) // 28) + 1:02d}-{(i % 28) + 1:02d}"
        for i in range(n_periods + 1)
    )
    return AlignedStockDataset(
        tickers=tickers,
        price_dates=price_dates,
        dates=price_dates[1:],
        prices={t: tuple(v) for t, v in prices.items()},
        returns={tickers[j]: tuple(r[j] for r in rows) for j in range(4)},
        return_matrix=tuple(rows),
        anomalies=(),
        uses_adjusted_close={t: True for t in tickers},
        risk_free_returns=(0.0001,) * n_periods,
    )


def test_edetector_risk_overlay_causality_throttling_and_recovery() -> None:
    """EDetectorRiskOverlay is strictly causal, throttles sustained selloffs, and recovers."""
    # Synthetic market: 60 calm alternating days -> 60 broad-selloff days -> 80 calm recovery days.
    rows: list[tuple[float, ...]] = []
    for t in range(200):
        if t < 60:
            rows.append(
                (0.004, -0.002, 0.003, -0.001)
                if t % 2 == 0
                else (-0.002, 0.004, -0.001, 0.003)
            )
        elif t < 120:
            rows.append((-0.012, -0.010, -0.008, -0.009))
        else:
            rows.append(
                (0.005, 0.004, 0.003, 0.006)
                if t % 3 != 0
                else (-0.002, 0.003, 0.002, -0.001)
            )

    ds = _build_overlay_dataset(rows)
    overlay = EDetectorRiskOverlay(
        EqualWeightPortfolio(),
        threshold=50.0,
        min_exposure=0.35,
        reentry_smoothing=0.30,
    )
    res = run_portfolio_backtest(overlay, ds, cost_bps=10.0)

    # Calm start: stays fully invested.
    assert sum(res.weights_history[50]) == pytest.approx(1.0, abs=1e-9)
    # Sustained broad selloff: throttles down toward min_exposure=0.35.
    min_crisis_exp = min(sum(res.weights_history[t]) for t in range(60, 120))
    assert min_crisis_exp <= 0.45
    # Calm recovery: rebounds cleanly back above 0.90 (never trapped in permanent cash).
    assert sum(res.weights_history[-1]) >= 0.90

    # Zero-lookahead perturbation test at t_cut = 75.
    rows_pert = list(rows)
    for t in range(75, len(rows_pert)):
        rows_pert[t] = (0.15, 0.15, 0.15, 0.15)
    ds_pert = _build_overlay_dataset(rows_pert)
    res_pert = run_portfolio_backtest(
        EDetectorRiskOverlay(EqualWeightPortfolio(), threshold=50.0, min_exposure=0.35),
        ds_pert,
        cost_bps=10.0,
    )
    for t in range(76):
        assert res.weights_history[t] == pytest.approx(res_pert.weights_history[t], abs=1e-15)


def test_edetector_validation_guards() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        e_sr_detector([])
    with pytest.raises(ValueError, match="threshold"):
        e_cusum_detector([1.0], threshold=1.0)
    with pytest.raises(ValueError, match="null_mean"):
        bounded_mean_e_detector([0.5], null_mean=1.0)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        bounded_mean_e_detector([1.2], null_mean=0.5)
    with pytest.raises(ValueError, match="null_tail_breadth"):
        EDetectorRiskOverlay(EqualWeightPortfolio(), null_tail_breadth=0.0)
