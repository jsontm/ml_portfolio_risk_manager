"""Tests for PR 3: anytime-valid Numeraire betting e-processes and Wang-Ramdas e-BH."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from src.cli import main as cli_main
from src.data.synthetic import generate_regime_stress_dataset
from src.model.portfolio_oco import EqualWeightPortfolio, ExponentiatedGradientPortfolio
from src.reporting.evalues import (
    adjust_e_values_ebh,
    block_symmetric_e_process,
    numeraire_betting_e_process,
)
from src.reporting.export_web_data import export_web_data_bundle
from src.reporting.metrics import (
    apply_multiple_testing_adjustments,
    compute_portfolio_metrics,
    run_portfolio_backtest,
)


def test_numeraire_ratio_matches_exact_telescoping_wealth_ratio() -> None:
    """mode='ratio' must equal exact W_T^strat / W_T^bench with consistent log10_trace."""
    strat_r = [0.012, -0.008, 0.021, -0.004, 0.015, 0.009]
    bench_r = [0.006, -0.005, 0.010, -0.002, 0.004, 0.003]

    res = numeraire_betting_e_process(strat_r, bench_r, mode="ratio", return_trace=True)
    w_s = 1.0
    w_b = 1.0
    for rs, rb in zip(strat_r, bench_r, strict=True):
        w_s *= 1.0 + rs
        w_b *= 1.0 + rb

    expected = w_s / w_b
    assert math.isclose(res.e_value, expected, rel_tol=1e-12)
    assert res.max_e_value >= max(1.0, res.e_value)
    assert res.anytime_p_value == pytest.approx(min(1.0, 1.0 / res.max_e_value), rel=1e-12)
    assert res.n_steps == len(strat_r)
    assert res.null_hypothesis == "numeraire_growth_optimality"
    assert res.log10_trace is not None
    assert len(res.log10_trace) == len(strat_r)
    assert math.isclose(res.log10_trace[-1], math.log10(expected), abs_tol=1e-12)


def test_numeraire_betting_monte_carlo_calibration_gaussian_and_skewed_null() -> None:
    """Verify E[E_T] <= 1.05 and Ville P(sup E_t >= 20) <= 0.05 on Gaussian AND skewed nulls.

    Explicitly tests the negatively skewed zero-mean distribution (+0.5% w.p. 0.90,
    -4.5% w.p. 0.10) that breaks naive de la Pena e-processes.
    """
    n_trials = 2_000
    horizon = 100
    rng = random.Random(2026)

    for dist_name in ("gaussian", "neg_skewed"):
        for mode in ("ratio", "mixture"):
            e_vals: list[float] = []
            exceed_20 = 0
            bench = [0.0] * horizon

            for _ in range(n_trials):
                if dist_name == "gaussian":
                    strat = [max(-0.5, rng.gauss(0.0, 0.015)) for _ in range(horizon)]
                else:
                    strat = [0.005 if rng.random() < 0.90 else -0.045 for _ in range(horizon)]
                res = numeraire_betting_e_process(strat, bench, mode=mode)
                e_vals.append(res.e_value)
                if res.max_e_value >= 20.0:
                    exceed_20 += 1

            mean_e = sum(e_vals) / float(n_trials)
            false_pos_rate = float(exceed_20) / float(n_trials)
            assert mean_e <= 1.05, f"{dist_name}/{mode}: mean E_T={mean_e:.4f} > 1.05"
            assert false_pos_rate <= 0.05, (
                f"{dist_name}/{mode}: Ville FPR={false_pos_rate:.4f} > 0.05"
            )


def test_numeraire_betting_power_under_positive_alpha() -> None:
    """Under strong positive relative drift, both ratio and mixture cross Ville's threshold."""
    rng = random.Random(11)
    bench = [rng.gauss(0.0002, 0.01) for _ in range(800)]
    strat = [rb + 0.006 for rb in bench]

    for mode in ("ratio", "mixture"):
        res = numeraire_betting_e_process(strat, bench, mode=mode)
        assert res.e_value > 25.0
        assert res.anytime_p_value < 0.04


def test_block_symmetric_e_process_calibration_predictability_and_skewness() -> None:
    """Secondary block_symmetric_e_process is calibrated under H_0^sym and strictly causal."""
    rng = random.Random(77)
    n_trials = 600
    horizon = 150
    bench = [0.0] * horizon
    e_vals: list[float] = []
    exceed_20 = 0

    for _ in range(n_trials):
        # Exact symmetric zero-mean heavy-tailed Laplace-like increments.
        strat = [
            (1.0 if rng.random() < 0.5 else -1.0) * rng.expovariate(1.0 / 0.012)
            for _ in range(horizon)
        ]
        res = block_symmetric_e_process(strat, bench, block_size=5)
        assert res.null_hypothesis == "conditional_symmetry_blocks"
        e_vals.append(res.e_value)
        if res.max_e_value >= 20.0:
            exceed_20 += 1

    assert sum(e_vals) / float(n_trials) <= 1.05
    assert float(exceed_20) / float(n_trials) <= 0.05

    # Strict predictability: perturbing future blocks leaves prefix trace unchanged.
    base_s = [0.003 * math.sin(0.2 * t) for t in range(100)]
    pert_s = list(base_s)
    for t in range(50, 100):
        pert_s[t] = 0.08
    r_base = block_symmetric_e_process(base_s, [0.0] * 100, block_size=5, return_trace=True)
    r_pert = block_symmetric_e_process(pert_s, [0.0] * 100, block_size=5, return_trace=True)
    assert r_base.log10_trace is not None and r_pert.log10_trace is not None
    assert r_base.log10_trace[:10] == r_pert.log10_trace[:10]

    # Sample skewness is surfaced for negatively skewed returns.
    skewed = [0.005 if i % 10 != 0 else -0.045 for i in range(150)]
    r_skew = block_symmetric_e_process(skewed, [0.0] * 150, block_size=1)
    assert r_skew.sample_skewness is not None
    assert r_skew.sample_skewness < -1.0


def test_adjust_e_values_ebh_exact_wang_ramdas_values() -> None:
    """e-BH q-values match exact Wang & Ramdas (JRSS-B 2022) formula and monotonicity."""
    # Hand-computed: m=4, sorted desc [20, 10, 1, 0.5]
    # raw m/(k*e_(k)) = [4/20=0.2, 4/20=0.2, 4/3=1.333->1, 4/2=2->1]
    qs = adjust_e_values_ebh([1.0, 20.0, 10.0, 0.5])
    assert qs == pytest.approx([1.0, 0.2, 0.2, 1.0], abs=1e-12)

    # Suffix-minimum step-up behavior: m=4, e=[40, 25, 25, 0]
    # k=1: 4/(1*40)=0.10, k=2: 4/(2*25)=0.08, k=3: 4/(3*25)=0.05333..., k=4: 1.0
    # Suffix min pushes 0.05333... to ranks 1, 2, 3!
    qs2 = adjust_e_values_ebh([40.0, 25.0, 25.0, 0.0])
    expected_top3 = 4.0 / 75.0
    assert qs2 == pytest.approx([expected_top3, expected_top3, expected_top3, 1.0], abs=1e-12)

    assert adjust_e_values_ebh([]) == []
    with pytest.raises(ValueError, match="finite and >= 0"):
        adjust_e_values_ebh([1.0, -0.5])


def test_metrics_multiple_testing_export_and_cli_integration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """e_value_vs_ew, max_e_value_vs_ew, and ebh_q_value_vs_ew flow end-to-end."""
    ds = generate_regime_stress_dataset(seed=13, n_assets=5)
    ew = run_portfolio_backtest(EqualWeightPortfolio(name="equal_weight"), ds, cost_bps=10.0)
    eg1 = run_portfolio_backtest(
        ExponentiatedGradientPortfolio(eta=0.5, name="eg_fast"), ds, cost_bps=10.0
    )
    eg2 = run_portfolio_backtest(
        ExponentiatedGradientPortfolio(eta=0.1, name="eg_slow"), ds, cost_bps=10.0
    )

    results = [ew, eg1, eg2]
    raw_metrics = [
        compute_portfolio_metrics(r, dataset=ds, equal_weight_result=ew) for r in results
    ]
    adjusted = apply_multiple_testing_adjustments(
        results, raw_metrics, benchmark_name="equal_weight"
    )

    by_name = {m.strategy_name: m for m in adjusted}
    # Benchmark has exact E=1 and is excluded from the m=K-1 e-BH family.
    assert by_name["equal_weight"].e_value_vs_ew == pytest.approx(1.0, abs=1e-12)
    assert by_name["equal_weight"].max_e_value_vs_ew == pytest.approx(1.0, abs=1e-12)
    assert by_name["equal_weight"].ebh_q_value_vs_ew is None

    for key in ("eg_fast", "eg_slow"):
        m = by_name[key]
        assert m.e_value_vs_ew is not None and m.e_value_vs_ew > 0.0
        assert m.max_e_value_vs_ew is not None and m.max_e_value_vs_ew >= max(1.0, m.e_value_vs_ew)
        assert m.ebh_q_value_vs_ew is not None and 0.0 <= m.ebh_q_value_vs_ew <= 1.0

    # Verify serialization in export_web_data_bundle and CLI table output.
    written = export_web_data_bundle(
        output_dir=tmp_path,
        dataset_names=("increasing",),
        bps_presets=(10.0,),
        mc_trials=20,
        seed=42,
    )
    ds_inc = json.loads(written["ds_increasing.json"].read_text(encoding="utf-8"))
    for strat in ds_inc["by_bps"]["10"]["strategies"]:
        assert strat["e_value_vs_ew"] is not None
        assert strat["max_e_value_vs_ew"] is not None
        if strat["id"] == "equal_weight":
            assert strat["ebh_q_value_vs_ew"] is None
        else:
            assert strat["ebh_q_value_vs_ew"] is not None

    rc = cli_main(
        [
            "--dataset",
            "increasing",
            "--suite",
            "legacy",
            "--cost-bps",
            "10",
            "--max-entries",
            "50",
            "--mc-trials",
            "15",
            "--no-write",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "E-Val" in out
    assert "q(eBH)" in out
