"""Export compact chunked JSON datasets powering the interactive web backtest explorer.

Uses Python stdlib only (zero external dependencies). Supports two modes:
  1. **Chunked v4 bundle** (default, ``schema_version: 4``): writes ``manifest.json``,
     per-dataset metadata ``ds_<id>_meta.json``, lazy per-bps ``ds_<id>_bps<B>.json``
     files across honest backend transaction-cost presets (default ``0, 10, 25, 50 bps``)
     using log-wealth integer delta-bps encoding (``traces_log_bps_delta``) plus optional
     delta-encoded annualized risk-free yields (``rf_ann_bps_delta``), and on-demand
     adaptive-cadence delta-permille ``weights_<id>.json`` allocation timelines + signed
     causal Euler risk budgets.
  2. **Legacy single-file JSON** (``--output <file>``, ``schema_version: 1``): reads
     pre-generated CSVs and ``summary_report.json`` for backward-compatible tooling.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import operator
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.api_calls import REPO_ROOT
from src.data.json_functions import AlignedStockDataset
from src.model.portfolio_oco import EpsilonGreedyPortfolio
from src.reporting.attribution import build_dataset_factors
from src.reporting.main_report import (
    DEFAULT_OUTPUT_DIR,
    EPSILON_SWEEP_VALUES,
    available_datasets,
    build_default_strategies,
    load_named_dataset,
)
from src.reporting.metrics import (
    BacktestResult,
    PortfolioMetrics,
    apply_multiple_testing_adjustments,
    compute_portfolio_metrics,
    run_portfolio_backtest,
    simulate_random_choice_baseline_multi_bps,
)
from src.reporting.walk_forward import (
    SelectionMetric,
    WindowMode,
    resolve_default_walk_forward_schedule,
    run_embargoed_walk_forward,
)

DEFAULT_WEB_DATA_DIR: Path = REPO_ROOT / "web" / "data"
DEFAULT_WEB_DATA_PATH: Path = DEFAULT_WEB_DATA_DIR / "backtest_explorer.json"
DEFAULT_BPS_PRESETS: tuple[float, ...] = (0.0, 10.0, 25.0, 50.0)
BUNDLE_SCHEMA_VERSION: int = 4

# Hard fail-closed static JSON payload budgets (bytes) verified in unit tests & Pages CI.
MANIFEST_BUDGET_BYTES: int = 25_000
DATASET_META_BUDGET_BYTES: int = 120_000
DATASET_BPS_BUDGET_BYTES: int = 614_400  # 600 KiB
WEIGHTS_PAYLOAD_BUDGET_BYTES: int = 350_000
FACTORS_BUDGET_BYTES: int = 100_000

_DS_META_RE = re.compile(r"ds_[a-z0-9_]+_meta\.json")
_DS_BPS_RE = re.compile(r"ds_[a-z0-9_]+_bps[0-9]+(?:\.[0-9]+)?\.json")
_WEIGHTS_RE = re.compile(r"weights_[a-z0-9_]+\.json")
_FACTORS_RE = re.compile(r"factors_[a-z0-9_]+\.json")


def encode_delta_bps(values: Sequence[float], *, scale: float = 10_000.0) -> list[int]:
    """Encode cumulative return series as lossless integer first-difference basis points."""
    prev = 0
    deltas: list[int] = []
    for val in values:
        cur = round(float(val) * scale)
        deltas.append(cur - prev)
        prev = cur
    return deltas


def decode_delta_bps(deltas: Sequence[int], *, scale: float = 10_000.0) -> list[float]:
    """Reconstruct exact cumulative return series from integer delta-bps first differences."""
    acc = 0
    out: list[float] = []
    for d in deltas:
        acc += int(d)
        out.append(float(acc) / scale)
    return out


def encode_log_bps_delta(values: Sequence[float], *, scale: float = 10_000.0) -> list[int]:
    """Encode cumulative return series as log-wealth integer delta-bps first differences.

    Stores ``round(scale * ln(max(1e-12, 1 + cum_ret)))`` diffs so daily integers stay
    compact (``±50..300``) even across 20-year compounded wealth (``W_t > 10x``) while
    preserving uniform 0.5-bps relative precision through deep drawdowns.
    """
    prev = 0
    deltas: list[int] = []
    for val in values:
        wealth = max(1e-12, 1.0 + float(val))
        cur = round(math.log(wealth) * scale)
        deltas.append(cur - prev)
        prev = cur
    return deltas


def decode_log_bps_delta(deltas: Sequence[int], *, scale: float = 10_000.0) -> list[float]:
    """Reconstruct cumulative return series from log-wealth delta-bps first differences."""
    acc = 0
    out: list[float] = []
    for d in deltas:
        acc += int(d)
        out.append(math.expm1(float(acc) / scale))
    return out


def encode_delta_permille(values: Sequence[int]) -> list[int]:
    """Encode permille integer weight series (0..1000) as lossless first differences."""
    prev = 0
    deltas: list[int] = []
    for val in values:
        cur = int(val)
        deltas.append(cur - prev)
        prev = cur
    return deltas


def decode_delta_permille(deltas: Sequence[int]) -> list[int]:
    """Reconstruct exact permille integer weight series from first differences."""
    acc = 0
    out: list[int] = []
    for d in deltas:
        acc += int(d)
        out.append(acc)
    return out


def encode_rf_ann_bps_delta(
    rf_daily: Sequence[float],
    *,
    trading_days: int = 252,
) -> list[int]:
    """Encode daily risk-free returns as delta-encoded annualized integer basis points."""
    prev = 0
    deltas: list[int] = []
    td = float(trading_days)
    for r_d in rf_daily:
        ann_bps = round((((1.0 + float(r_d)) ** td) - 1.0) * 10_000.0)
        deltas.append(ann_bps - prev)
        prev = ann_bps
    return deltas


def decode_rf_ann_bps_delta(
    deltas: Sequence[int],
    *,
    trading_days: int = 252,
) -> list[float]:
    """Reconstruct daily risk-free returns from delta-encoded annualized basis points."""
    acc = 0
    out: list[float] = []
    inv_td = 1.0 / float(trading_days)
    for d in deltas:
        acc += int(d)
        ann = max(-0.9999, float(acc) / 10_000.0)
        out.append(((1.0 + ann) ** inv_td) - 1.0)
    return out


def encode_factor_bps(values: Sequence[float], *, scale: float = 10_000.0) -> list[int]:
    """Encode daily excess factor returns as signed integer basis points."""
    return [round(float(val) * scale) for val in values]


def decode_factor_bps(values_bps: Sequence[int], *, scale: float = 10_000.0) -> list[float]:
    """Reconstruct daily excess factor returns from signed integer basis points."""
    inv_scale = 1.0 / scale
    return [float(int(v)) * inv_scale for v in values_bps]


def _budget_for_bundle_filename(fname: str) -> int | None:
    if fname == "manifest.json":
        return MANIFEST_BUDGET_BYTES
    if _DS_META_RE.fullmatch(fname):
        return DATASET_META_BUDGET_BYTES
    if _DS_BPS_RE.fullmatch(fname):
        return DATASET_BPS_BUDGET_BYTES
    if _WEIGHTS_RE.fullmatch(fname):
        return WEIGHTS_PAYLOAD_BUDGET_BYTES
    if _FACTORS_RE.fullmatch(fname):
        return FACTORS_BUDGET_BYTES
    return None


def verify_bundle_budgets(written_paths: Mapping[str, Path]) -> dict[str, int]:
    """Verify static JSON bundle sizes fail-closed against schema v4 hard ceilings."""
    sizes: dict[str, int] = {}
    violations: list[str] = []
    for fname, fpath in sorted(written_paths.items()):
        size = fpath.stat().st_size
        sizes[fname] = size
        limit = _budget_for_bundle_filename(fname)
        if limit is None:
            violations.append(f"{fname}: unrecognized schema v4 bundle file (fail-closed)")
        elif size > limit:
            violations.append(f"{fname}: {size:,d} B exceeds budget {limit:,d} B")
    if violations:
        raise ValueError("Web bundle payload budget exceeded: " + "; ".join(violations))
    return sizes


DATASET_METADATA: dict[str, dict[str, Any]] = {
    "increasing": {
        "short_label": "Bull / Tech (5)",
        "title": "Bull / Large-Cap Tech",
        "subtitle": "5 mega-cap tech equities across a sustained 4-year bull cycle",
        "regime_presets": [
            {"id": "full", "label": "Full", "start": None, "end": None},
            {
                "id": "2015_2016",
                "label": "2015-16 Chop",
                "start": "2015-05-01",
                "end": "2016-06-30",
            },
            {
                "id": "2017_bull",
                "label": "2017-18 Rally",
                "start": "2017-01-03",
                "end": "2018-09-28",
            },
            {
                "id": "q4_2018",
                "label": "Q4 2018 Selloff",
                "start": "2018-09-20",
                "end": "2019-04-18",
            },
        ],
    },
    "mixed": {
        "short_label": "Mixed / Bear (5)",
        "title": "Mixed / Bear Dispersion",
        "subtitle": "5 high-dispersion equities including prolonged drawdown regimes",
        "regime_presets": [
            {"id": "full", "label": "Full", "start": None, "end": None},
            {
                "id": "2015_2016",
                "label": "2015-16 Drawdown",
                "start": "2015-07-14",
                "end": "2016-12-30",
            },
            {
                "id": "2017_2018",
                "label": "2017-18 Dispersion",
                "start": "2017-01-03",
                "end": "2018-09-28",
            },
            {
                "id": "q4_2018",
                "label": "Q4 2018 Stress",
                "start": "2018-09-20",
                "end": "2019-04-26",
            },
        ],
    },
    "big": {
        "short_label": "Multi-Regime (15)",
        "title": "Aligned Multi-Regime Universe",
        "subtitle": "15 equities intersected to an exact common trading calendar",
        "regime_presets": [
            {"id": "full", "label": "Full", "start": None, "end": None},
            {
                "id": "2015_2016",
                "label": "2015-16 Chop",
                "start": "2015-07-14",
                "end": "2016-06-30",
            },
            {
                "id": "2017_2018",
                "label": "2017-18 Bull",
                "start": "2017-01-03",
                "end": "2018-09-28",
            },
            {
                "id": "q4_2018",
                "label": "Q4 2018 Selloff",
                "start": "2018-09-20",
                "end": "2019-04-18",
            },
        ],
    },
    "modern_regimes": {
        "short_label": "Modern ETFs (9)",
        "title": "Modern Cross-Asset ETFs (2007-2026)",
        "subtitle": (
            "9 liquid cross-asset ETFs (equities, Treasuries, gold, commodities, REITs) "
            "across 20 years with time-varying 3M T-bill yields (FRED DTB3 / Yahoo ^IRX)"
        ),
        "regime_presets": [
            {"id": "full", "label": "Full", "start": None, "end": None},
            {
                "id": "gfc_2008",
                "label": "2008 GFC",
                "start": "2008-01-02",
                "end": "2009-06-30",
            },
            {
                "id": "covid_2020",
                "label": "2020 COVID",
                "start": "2020-01-02",
                "end": "2020-12-31",
            },
            {
                "id": "rate_shock_2022",
                "label": "2022 Rates",
                "start": "2022-01-03",
                "end": "2022-12-30",
            },
            {
                "id": "cycle_2023_26",
                "label": "2023-26 AI",
                "start": "2023-01-03",
                "end": None,
            },
        ],
    },
}

STRATEGY_METADATA: dict[str, dict[str, Any]] = {
    "equal_weight": {
        "label": "Equal-Weight (1/N)",
        "short_label": "Equal-Weight",
        "family": "Baseline",
        "csv_template": "equal_weight_{ds}_stocks.csv",
        "featured": True,
        "dashed": True,
    },
    "ftl_best_asset": {
        "label": "FTL (Best Asset)",
        "short_label": "FTL Best",
        "family": "FTL",
        "csv_template": "ftl_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "ftl_simplex_bcrp": {
        "label": "FTL Simplex BCRP",
        "short_label": "FTL BCRP",
        "family": "FTL",
        "csv_template": "ftl_simplex_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "simplex_ftrl_entropic": {
        "label": "Simplex FTRL (Entropic)",
        "short_label": "FTRL-Ent",
        "family": "Simplex OCO",
        "csv_template": "simplex_ftrl_entropic_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "simplex_ftrl_euclidean": {
        "label": "Simplex FTRL (Euclidean)",
        "short_label": "FTRL-Euc",
        "family": "Simplex OCO",
        "csv_template": "simplex_ftrl_euclidean_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "exponentiated_gradient": {
        "label": "Exponentiated Gradient",
        "short_label": "EG (Helmbold)",
        "family": "Simplex OCO",
        "csv_template": "exponentiated_gradient_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "log_barrier_ftrl": {
        "label": "Log-Barrier FTRL (2023)",
        "short_label": "LB-FTRL",
        "family": "Modern OPS",
        "csv_template": "log_barrier_ftrl_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "composite_lb_ftrl": {
        "label": "Composite Cost LB-FTRL",
        "short_label": "Comp LB-FTRL",
        "family": "Friction-Aware",
        "csv_template": "composite_lb_ftrl_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "dynamic_lb_ftrl": {
        "label": "Multi-Scale Dynamic LB-FTRL",
        "short_label": "Dynamic LB-FTRL",
        "family": "Modern OPS",
        "csv_template": "dynamic_lb_ftrl_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "soft_bayes": {
        "label": "Soft-Bayes (ALT 2017)",
        "short_label": "Soft-Bayes",
        "family": "Modern OPS",
        "csv_template": "soft_bayes_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "damped_ons": {
        "label": "Damped ONS (Dim-Scaled)",
        "short_label": "Damped ONS",
        "family": "Modern OPS",
        "csv_template": "damped_ons_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "vb_ftrl": {
        "label": "Volumetric-Barrier FTRL (2025)",
        "short_label": "VB-FTRL",
        "family": "Modern OPS",
        "csv_template": "vb_ftrl_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "block_ram": {
        "label": "Block-RAM Learning-Augmented OPS (2025)",
        "short_label": "Block-RAM",
        "family": "Modern OPS",
        "csv_template": "block_ram_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "online_erc": {
        "label": "Online Risk Parity (Spinu ERC)",
        "short_label": "Online ERC",
        "family": "Risk Parity",
        "csv_template": "online_erc_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "online_schur": {
        "label": "Online Schur Allocation (Ward)",
        "short_label": "Online Schur",
        "family": "Risk Parity",
        "csv_template": "online_schur_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "tsmom_vol_scaled": {
        "label": "Multi-Horizon TSMOM (Vol-Scaled)",
        "short_label": "TSMOM (Vol)",
        "family": "Trend & Regime",
        "csv_template": "tsmom_vol_scaled_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "ls_tsmom": {
        "label": "Long-Short Multi-Horizon CTA (<=1x Gross)",
        "short_label": "L/S TSMOM",
        "family": "Long-Short",
        "csv_template": "ls_tsmom_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "bocpd_schur": {
        "label": "BOCPD-Adaptive Schur (Directional)",
        "short_label": "BOCPD-Schur",
        "family": "Trend & Regime",
        "csv_template": "bocpd_schur_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "fixed_share_adahedge": {
        "label": "Fixed-Share AdaHedge (Def)",
        "short_label": "FS-AdaHedge",
        "family": "Meta-Allocator",
        "csv_template": "fixed_share_adahedge_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "contextual_meta": {
        "label": "Contextual Softmax Meta (L2-FTRL)",
        "short_label": "Context Meta",
        "family": "Meta-Allocator",
        "csv_template": "contextual_meta_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "ftrl_opg": {
        "label": "FTRL-Proximal (OPG)",
        "short_label": "FTRL-OPG",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_{ds}_stocks_opg.csv",
        "featured": False,
        "dashed": False,
    },
    "turnover_reg_ftrl_opg": {
        "label": "Turnover-Reg FTRL (L1-KL)",
        "short_label": "TReg FTRL",
        "family": "Friction-Aware",
        "csv_template": "turnover_reg_ftrl_opg_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "ftrl_rda": {
        "label": "FTRL (RDA)",
        "short_label": "FTRL-RDA",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_{ds}_stocks_rda.csv",
        "featured": False,
        "dashed": False,
    },
    "ftrl_xiao_rda": {
        "label": "FTRL (Xiao-RDA)",
        "short_label": "Xiao-RDA",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_xiao_rda_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "ftrl_fobos": {
        "label": "FTRL (FOBOS / OPGD)",
        "short_label": "FOBOS",
        "family": "FTRL Predictor",
        "csv_template": "ftrl_fobos_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "risk_managed_eg": {
        "label": "Risk-Managed EG (Vol+DD)",
        "short_label": "Risk-Mgd EG",
        "family": "Risk-Managed",
        "csv_template": "risk_managed_eg_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "risk_managed_ftrl_entropic": {
        "label": "Risk-Managed FTRL-Ent",
        "short_label": "Risk-Mgd FTRL",
        "family": "Risk-Managed",
        "csv_template": "risk_managed_ftrl_entropic_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "aci_risk_eg": {
        "label": "ACI Conformal VaR EG (DtACI)",
        "short_label": "ACI-VaR EG",
        "family": "Conformal Risk",
        "csv_template": "aci_risk_eg_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "aci_cvar_eg": {
        "label": "ACI Conformal CVaR EG (Smooth)",
        "short_label": "ACI-CVaR EG",
        "family": "Conformal Risk",
        "csv_template": "aci_cvar_eg_{ds}_stocks.csv",
        "featured": True,
        "dashed": False,
    },
    "epsilon_greedy_0.1": {
        "label": "Epsilon-Greedy (e=0.1)",
        "short_label": "Eps-Greedy",
        "family": "Bandit",
        "csv_template": "epsilon_greedy_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
    "tsallis_inf_bandit": {
        "label": "Tsallis-INF (Max-Coupled)",
        "short_label": "Tsallis-INF",
        "family": "Bandit",
        "csv_template": "tsallis_inf_bandit_{ds}_stocks.csv",
        "featured": False,
        "dashed": False,
    },
}

WEB_PRESETS: dict[str, list[str]] = {
    "featured": [
        "equal_weight",
        "composite_lb_ftrl",
        "dynamic_lb_ftrl",
        "block_ram",
        "online_erc",
        "tsmom_vol_scaled",
        "ls_tsmom",
        "bocpd_schur",
        "contextual_meta",
        "aci_cvar_eg",
    ],
    "modern_ops": [
        "equal_weight",
        "log_barrier_ftrl",
        "composite_lb_ftrl",
        "dynamic_lb_ftrl",
        "soft_bayes",
        "damped_ons",
        "vb_ftrl",
        "block_ram",
        "fixed_share_adahedge",
        "contextual_meta",
    ],
    "risk": [
        "equal_weight",
        "online_erc",
        "online_schur",
        "tsmom_vol_scaled",
        "ls_tsmom",
        "bocpd_schur",
        "exponentiated_gradient",
        "risk_managed_eg",
        "risk_managed_ftrl_entropic",
        "aci_risk_eg",
        "aci_cvar_eg",
        "fixed_share_adahedge",
    ],
    "regime": [
        "equal_weight",
        "tsmom_vol_scaled",
        "ls_tsmom",
        "bocpd_schur",
        "contextual_meta",
        "online_schur",
        "aci_cvar_eg",
        "fixed_share_adahedge",
    ],
    "friction": [
        "equal_weight",
        "log_barrier_ftrl",
        "composite_lb_ftrl",
        "dynamic_lb_ftrl",
        "ftrl_opg",
        "turnover_reg_ftrl_opg",
        "ftl_simplex_bcrp",
    ],
    "bandits": [
        "equal_weight",
        "epsilon_greedy_0.1",
        "tsallis_inf_bandit",
        "ftl_best_asset",
    ],
    "all": list(STRATEGY_METADATA.keys()),
}


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> Path:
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
            json.dump(payload, tmp_file, separators=(",", ":"))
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


def _round_opt(val: float | None, decimals: int) -> float | None:
    if val is None:
        return None
    return round(float(val), decimals)


def _serialize_strategy_metrics(m: PortfolioMetrics) -> dict[str, Any]:
    meta = STRATEGY_METADATA[m.strategy_name]
    return {
        "id": m.strategy_name,
        "label": meta["label"],
        "short_label": meta["short_label"],
        "family": meta["family"],
        "featured": meta["featured"],
        "dashed": meta["dashed"],
        "cumulative_return": round(m.cumulative_return, 6),
        "cumulative_gross_return": round(m.cumulative_gross_return, 6),
        "cagr": round(m.cagr, 6),
        "annualized_volatility": round(m.annualized_volatility, 6),
        "sharpe_ratio": round(m.sharpe_ratio, 4),
        "sortino_ratio": round(m.sortino_ratio, 4),
        "max_drawdown": round(m.max_drawdown, 6),
        "calmar_ratio": round(m.calmar_ratio, 4),
        "var_95": round(m.var_95, 6),
        "cvar_95": round(m.cvar_95, 6),
        "mean_daily_turnover": round(m.mean_daily_turnover, 6),
        "total_cost_drag": round(m.total_cost_drag, 6),
        "regret_vs_best_stock": _round_opt(m.regret_vs_best_stock, 6),
        "excess_return_vs_ew": _round_opt(m.excess_return_vs_ew, 6),
        "paired_p_value_vs_ew": _round_opt(m.paired_p_value_vs_ew, 4),
        "newey_west_t_stat_vs_ew": _round_opt(m.newey_west_t_stat_vs_ew, 3),
        "newey_west_p_value_vs_ew": _round_opt(m.newey_west_p_value_vs_ew, 4),
        "bh_q_value_vs_ew": _round_opt(m.bh_q_value_vs_ew, 4),
        "by_q_value_vs_ew": _round_opt(m.by_q_value_vs_ew, 4),
        "e_value_vs_ew": _round_opt(m.e_value_vs_ew, 4),
        "max_e_value_vs_ew": _round_opt(m.max_e_value_vs_ew, 4),
        "ebh_q_value_vs_ew": _round_opt(m.ebh_q_value_vs_ew, 4),
        "probabilistic_sharpe_ratio": _round_opt(m.probabilistic_sharpe_ratio, 4),
        "deflated_sharpe_ratio": _round_opt(m.deflated_sharpe_ratio, 4),
        "effective_trials": _round_opt(m.effective_trials, 3),
        "mc_random_p_value": _round_opt(m.mc_random_p_value, 4),
    }


def _quantize_weekly_weights(
    result: BacktestResult,
    *,
    sample_step: int = 5,
    top_k: int = 6,
) -> tuple[list[str], dict[str, Any]]:
    """Downsample weights and quantize Top-K assets + Other + Cash to permille.

    For long-only strategies, every column sums to exact ``1000`` permille with
    nonnegative entries. For signed long-short strategies (``allow_short=True`` or any
    negative weight), assets are ranked by ``mean(|w_a|)``, signed risky sleeves plus
    self-financing cash ``c_t = 1 - sum_i w_{t,i}`` still satisfy exact ``sum == 1000``,
    and ``"signed": True`` is emitted so the web renderer draws a diverging chart around
    the ``0%`` baseline.
    """
    n_periods = len(result.dates)
    indices = list(range(0, n_periods, sample_step))
    if indices[-1] != n_periods - 1:
        indices.append(n_periods - 1)

    dates = [result.dates[i] for i in indices]
    n_assets = len(result.tickers)
    is_signed = result.allow_short or any(
        w < -1e-9 for row in result.weights_history for w in row
    )

    # Rank assets by average absolute allocation weight across the full horizon.
    mean_weights = [
        sum(abs(row[a]) if is_signed else row[a] for row in result.weights_history)
        / float(n_periods)
        for a in range(n_assets)
    ]
    top_indices = sorted(range(n_assets), key=mean_weights.__getitem__, reverse=True)[:top_k]
    other_indices = [a for a in range(n_assets) if a not in top_indices]

    labels: list[str] = [result.tickers[a] for a in top_indices]
    has_other = len(other_indices) > 0
    if has_other:
        labels.append("Other")
    labels.append("Cash")

    n_bands = len(labels)
    series: list[list[int]] = [[] for _ in range(n_bands)]

    for idx in indices:
        w_row = result.weights_history[idx]
        raw_vals: list[float] = [w_row[a] for a in top_indices]
        if has_other:
            raw_vals.append(sum(w_row[a] for a in other_indices))
        raw_vals.append(result.cash_weights[idx])

        if is_signed:
            quantized = _quantize_signed_permille(raw_vals, target_sum=1000)
        else:
            # Largest-remainder permille quantization so every column sums to exactly 1000.
            scaled = [max(0.0, v) * 1000.0 for v in raw_vals]
            floors = [int(v) for v in scaled]
            rem = 1000 - sum(floors)
            if rem > 0:
                order = sorted(
                    range(n_bands),
                    key=lambda b: scaled[b] - float(floors[b]),
                    reverse=True,
                )
                for b in order[:rem]:
                    floors[b] += 1
            elif rem < 0:
                order = sorted(range(n_bands), key=lambda b: floors[b], reverse=True)
                for b in order[: (-rem)]:
                    if floors[b] > 0:
                        floors[b] -= 1
            quantized = floors

        for b in range(n_bands):
            series[b].append(quantized[b])

    out: dict[str, Any] = {
        "labels": labels,
        "series_delta_permille": [encode_delta_permille(band) for band in series],
    }
    if is_signed:
        out["signed"] = True
    return dates, out


def _quantize_signed_permille(values: Sequence[float], *, target_sum: int = 1000) -> list[int]:
    """Quantize signed fractions summing to ~1.0 into exact-sum signed permille integers."""
    n = len(values)
    if n == 0:
        return []
    scaled = [float(v) * float(target_sum) for v in values]
    rounded = [round(v) for v in scaled]
    diff = target_sum - sum(rounded)
    if diff > 0:
        order = sorted(range(n), key=lambda i: scaled[i] - float(rounded[i]), reverse=True)
        for idx in order[:diff]:
            rounded[idx] += 1
    elif diff < 0:
        order = sorted(range(n), key=lambda i: scaled[i] - float(rounded[i]))
        for idx in order[: (-diff)]:
            rounded[idx] -= 1
    return rounded


def precompute_causal_ewma_covariances(
    dataset: AlignedStockDataset,
    *,
    ewma_decay: float = 0.5 ** (1.0 / 63.0),
    shrinkage: float = 0.25,
    diag_floor: float = 1e-6,
    trading_days: int = 252,
) -> list[list[list[float]] | None]:
    """Precompute strictly causal shrunk annualized 63d-EWMA covariances ``Sigma_t``.

    Entry ``t`` uses ONLY returns from ``0 .. t - 1`` (matching :class:`OnlineERCPortfolio`
    and :class:`OnlineSchurPortfolio` with zero lookahead) and is ``None`` during warmup.
    """
    n_periods = dataset.n_periods
    d = dataset.n_assets
    if n_periods == 0 or d == 0:
        return []

    min_cov_obs = min(max(20, d), max(2, n_periods // 5))
    td = float(trading_days)
    one_minus_s = 1.0 - shrinkage
    one_minus_lam = 1.0 - ewma_decay

    ewma_cov = [[0.0] * d for _ in range(d)]
    covs_by_day: list[list[list[float]] | None] = [None] * n_periods

    for t in range(n_periods):
        if t >= min_cov_obs:
            shrunk = [[0.0] * d for _ in range(d)]
            for i in range(d):
                row_in = ewma_cov[i]
                row_out = shrunk[i]
                row_out[i] = max(diag_floor, row_in[i] * td + diag_floor)
                for j in range(i + 1, d):
                    val = one_minus_s * (row_in[j] * td)
                    row_out[j] = val
                    shrunk[j][i] = val
            covs_by_day[t] = shrunk

        # Update causal EWMA covariance strictly AFTER recording Sigma_t for day t.
        row = dataset.return_matrix[t]
        if t == 0:
            for i in range(d):
                ri = float(row[i])
                row_i = ewma_cov[i]
                for j in range(i, d):
                    val = ri * float(row[j])
                    row_i[j] = val
                    ewma_cov[j][i] = val
        else:
            for i in range(d):
                ri = float(row[i])
                row_i = ewma_cov[i]
                for j in range(i, d):
                    val = ewma_decay * row_i[j] + one_minus_lam * (ri * float(row[j]))
                    row_i[j] = val
                    ewma_cov[j][i] = val

    return covs_by_day


def compute_euler_risk_budget(
    result: BacktestResult,
    causal_covs: Sequence[list[list[float]] | None],
    regime_presets: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute signed causal Euler Risk Contributions & Diversification Ratio per regime.

    Guards 100%-cash states (``w^T Sigma w <= 1e-10``) so zero-variance days never divide
    by zero, and preserves negative hedging risk contributions (e.g., ``TLT`` in 2020)
    while maintaining Euler's exact identity ``sum_i RC_i == 1000`` permille.
    """
    n_periods = len(result.dates)
    d = len(result.tickers)
    dates = result.dates
    is_signed = result.allow_short or any(
        w < -1e-9 for row in result.weights_history for w in row
    )

    presets_list = list(regime_presets) if regime_presets else [
        {"id": "full", "start": None, "end": None}
    ]
    if not any(p.get("id") == "full" for p in presets_list):
        presets_list.insert(0, {"id": "full", "start": None, "end": None})

    by_regime: dict[str, dict[str, Any]] = {}
    for preset in presets_list:
        pid = str(preset.get("id", "full"))
        start_s = preset.get("start")
        end_s = preset.get("end")

        s_idx = 0
        e_idx = n_periods - 1
        if start_s is not None:
            found = next((idx for idx, dt in enumerate(dates) if dt >= start_s), -1)
            if found < 0:
                continue
            s_idx = found
        if end_s is not None:
            found_end = -1
            for idx in range(n_periods - 1, -1, -1):
                if dates[idx] <= end_s:
                    found_end = idx
                    break
            if found_end < 0:
                continue
            e_idx = found_end
        if e_idx < s_idx:
            continue

        eval_days = 0
        active_days = 0
        cash_sum = 0.0
        gross_sum = 0.0
        net_sum = 0.0
        inv_w_accum = [0.0] * d
        rc_accum = [0.0] * d
        dr_accum = 0.0

        for t in range(s_idx, e_idx + 1):
            cov = causal_covs[t]
            if cov is None:
                continue
            eval_days += 1
            w = result.weights_history[t]
            gross_w = sum(abs(x) for x in w)
            net_w = sum(w)
            gross_sum += gross_w
            net_sum += net_w
            if is_signed:
                cash_sum += max(0.0, 1.0 - gross_w)
            else:
                cash_sum += float(result.cash_weights[t])

            if gross_w <= 1e-6:
                continue

            sigma_w = [float(sum(map(operator.mul, cov[i], w))) for i in range(d)]
            port_var = float(sum(map(operator.mul, w, sigma_w)))
            if port_var <= 1e-10:
                continue

            active_days += 1
            inv_gross = 1.0 / gross_w
            inv_port_var = 1.0 / port_var
            weighted_vol = 0.0
            for i in range(d):
                wi = w[i]
                inv_w_accum[i] += wi * inv_gross
                rc_accum[i] += (wi * sigma_w[i]) * inv_port_var
                weighted_vol += abs(wi) * math.sqrt(max(1e-15, cov[i][i]))
            dr_accum += weighted_vol / math.sqrt(port_var)

        if eval_days == 0:
            continue

        if active_days > 0:
            inv_act = 1.0 / float(active_days)
            mean_w = [v * inv_act for v in inv_w_accum]
            mean_rc = [v * inv_act for v in rc_accum]
            entry: dict[str, Any] = {
                "w": (
                    [round(v * 1000.0) for v in mean_w]
                    if is_signed
                    else _quantize_signed_permille(mean_w, target_sum=1000)
                ),
                "rc": _quantize_signed_permille(mean_rc, target_sum=1000),
                "dr": round(dr_accum * inv_act, 3),
                "act": round((float(active_days) / float(eval_days)) * 100.0, 1),
                "cash": round((cash_sum / float(eval_days)) * 100.0, 1),
            }
            if is_signed:
                entry["signed"] = True
                entry["gross"] = round((gross_sum / float(eval_days)) * 100.0, 1)
                entry["net"] = round((net_sum / float(eval_days)) * 100.0, 1)
            by_regime[pid] = entry
        else:
            empty_entry: dict[str, Any] = {
                "w": [0] * d,
                "rc": [0] * d,
                "dr": 1.0,
                "act": 0.0,
                "cash": 100.0,
            }
            if is_signed:
                empty_entry["signed"] = True
                empty_entry["gross"] = 0.0
                empty_entry["net"] = 0.0
            by_regime[pid] = empty_entry

    return by_regime


_COST_AWARE_STRATEGIES: frozenset[str] = frozenset(
    {
        "risk_managed_eg",
        "risk_managed_ftrl_entropic",
        "turnover_reg_ftrl_opg",
        "composite_lb_ftrl",
        "dynamic_lb_ftrl",
        "adahedge_meta",
        "fixed_share_adahedge",
        "contextual_meta",
    }
)


def _reprice_backtest_result(result: BacktestResult, cost_bps: float) -> BacktestResult:
    """Recompute exact net returns & costs for a cost-agnostic strategy at ``cost_bps``.

    Because a cost-agnostic strategy's weights, gross returns (including any short borrow
    carry), and drifted one-way turnovers are strictly invariant to linear trading
    ``cost_bps``, re-evaluating proportional transaction costs is bit-for-bit equivalent
    to re-running ``run_portfolio_backtest`` while cutting multi-bps export runtime by >3x.
    """
    if not result.is_linear_cost:
        raise ValueError(
            "Cannot reprice a BacktestResult generated under a nonlinear CostModel; "
            "re-run run_portfolio_backtest instead."
        )

    cost_rate = cost_bps / 10_000.0
    min_net_ret = -1.0 + 1e-6
    tx_costs: list[float] = []
    net_rets: list[float] = []
    cum_net: list[float] = []
    net_wealth = 1.0

    for gross_r, turn in zip(result.gross_returns, result.turnovers, strict=True):
        tx = turn * cost_rate
        raw_net_r = (1.0 + gross_r) * (1.0 - tx) - 1.0
        net_r = raw_net_r if raw_net_r >= min_net_ret else min_net_ret
        net_wealth = max(1e-12, net_wealth * (1.0 + net_r))
        tx_costs.append(tx)
        net_rets.append(net_r)
        cum_net.append(net_wealth - 1.0)

    return BacktestResult(
        strategy_name=result.strategy_name,
        dates=result.dates,
        tickers=result.tickers,
        weights_history=result.weights_history,
        cash_weights=result.cash_weights,
        gross_returns=result.gross_returns,
        net_returns=tuple(net_rets),
        turnovers=result.turnovers,
        transaction_costs=tuple(tx_costs),
        cumulative_gross_returns=result.cumulative_gross_returns,
        cumulative_net_returns=tuple(cum_net),
        chosen_assets=result.chosen_assets,
        risk_free_returns=result.risk_free_returns,
        is_linear_cost=True,
        execution_lag=result.execution_lag,
        borrow_costs=result.borrow_costs,
        allow_short=result.allow_short,
    )


_WF_METRICS: tuple[SelectionMetric, ...] = ("sharpe", "calmar", "return")
_WF_WINDOWS: tuple[WindowMode, ...] = ("expanding", "rolling")


def build_compact_walk_forward_ledgers(
    dataset: AlignedStockDataset,
    results_by_name: Mapping[str, BacktestResult],
    strategy_ids: Sequence[str],
    *,
    dataset_name: str,
    equal_weight_result: BacktestResult,
    cost_bps: float,
) -> dict[str, Any] | None:
    """Build compact exact-splice Walk-Forward CV fold ledgers for a web bps snapshot.

    Runs single-pass embargoed walk-forward CV across ``(sharpe, calmar, return) x
    (expanding, rolling)`` with ``top_m=1`` using precomputed ``BacktestResult`` objects
    (zero extra strategy simulations). Each fold stores the exact day-0
    ``boundary_cost_factor = (1 + r_stitched[t0]) / (1 + r_winner[t0])`` so splicing the
    winner's trace reproduces Python's exact stitched OOS wealth curve to ``< 1e-12``.
    """
    min_train, test_days, embargo_days = resolve_default_walk_forward_schedule(dataset.n_periods)
    if dataset.n_periods < min_train + embargo_days + 2 * test_days:
        return None

    non_ew_map = {
        sid: res for sid, res in results_by_name.items() if sid != "equal_weight"
    }
    if len(non_ew_map) < 2:
        return None

    id_to_idx = {sid: idx for idx, sid in enumerate(strategy_ids)}
    oos_start = min_train + embargo_days
    ew_denom = 1.0 + equal_weight_result.net_returns[oos_start]
    ew_raw_factor = (
        (1.0 + equal_weight_result.gross_returns[oos_start]) / ew_denom
        if ew_denom > 1e-12
        else 1.0
    )
    ew_day0_factor: int | float = (
        1 if abs(ew_raw_factor - 1.0) <= 1e-13 else round(ew_raw_factor, 13)
    )

    runs: dict[str, Any] = {}
    for metric in _WF_METRICS:
        for window_mode in _WF_WINDOWS:
            wf = run_embargoed_walk_forward(
                dataset,
                non_ew_map,
                dataset_name=dataset_name,
                equal_weight_result=equal_weight_result,
                min_train_days=min_train,
                test_days=test_days,
                embargo_days=embargo_days,
                selection_metric=metric,
                window_mode=window_mode,
                top_m=1,
                cost_bps=cost_bps,
            )
            stitched_net = wf.stitched_result.net_returns
            compact_folds: list[list[Any]] = []
            for fold in wf.folds:
                winner_id = fold.selected_strategies[0]
                winner_idx = id_to_idx[winner_id]
                rel_t0 = fold.test_start - oos_start
                w_denom = 1.0 + non_ew_map[winner_id].net_returns[fold.test_start]
                raw_bcf = (
                    (1.0 + stitched_net[rel_t0]) / w_denom if w_denom > 1e-12 else 1.0
                )
                bcf: int | float = 1 if abs(raw_bcf - 1.0) <= 1e-13 else round(raw_bcf, 13)
                compact_folds.append(
                    [
                        winner_idx,
                        fold.test_start,
                        fold.test_end,
                        round(fold.is_score, 4),
                        round(fold.oos_return, 6),
                        bcf,
                        round(fold.boundary_switch_cost * 10_000.0, 2),
                    ]
                )

            oos_m = wf.oos_metrics
            ew_m = wf.ew_oos_metrics
            runs[f"{metric}_{window_mode}"] = {
                "folds": compact_folds,
                "summary": {
                    "oos_ret": round(oos_m.cumulative_return, 6),
                    "oos_cagr": round(oos_m.cagr, 6),
                    "oos_sharpe": round(oos_m.sharpe_ratio, 4),
                    "oos_max_dd": round(oos_m.max_drawdown, 6),
                    "ew_ret": round(ew_m.cumulative_return, 6),
                    "ew_cagr": round(ew_m.cagr, 6),
                    "ew_sharpe": round(ew_m.sharpe_ratio, 4),
                    "ew_max_dd": round(ew_m.max_drawdown, 6),
                    "oos_e_value": _round_opt(oos_m.e_value_vs_ew, 4),
                    "mean_is_sharpe": round(wf.mean_is_sharpe, 4),
                    "is_oos_ratio": _round_opt(wf.sharpe_degradation_ratio, 4),
                    "n_switches": wf.n_switches,
                    "switch_cost_bps": round(wf.total_switch_cost_bps, 2),
                    "switch_drag": round(wf.switching_cost_drag, 6),
                },
            }

    return {
        "min_train_days": min_train,
        "test_days": test_days,
        "embargo_days": embargo_days,
        "oos_start": oos_start,
        "ew_day0_factor": ew_day0_factor,
        "runs": runs,
    }


def splice_walk_forward_wealth(
    folds: Sequence[Sequence[Any]],
    oos_start: int,
    cum_traces_by_id: Mapping[str, Sequence[float]],
    strategy_ids: Sequence[str],
) -> list[float]:
    """Reconstruct exact stitched OOS cumulative returns from compact walk-forward folds.

    Applies each fold's exact day-0 ``boundary_cost_factor`` across
    ``[test_start, test_end)``, matching ``run_embargoed_walk_forward`` algebraically to
    ``< 1e-12`` when given full-precision cumulative return traces.
    """
    if not folds:
        return []
    n_oos = int(folds[-1][2]) - oos_start
    oos_cum: list[float] = [0.0] * n_oos
    prev_fold_wealth = 1.0

    for fold in folds:
        winner_idx = int(fold[0])
        test_start = int(fold[1])
        test_end = int(fold[2])
        bcf = float(fold[5])
        winner_id = strategy_ids[winner_idx]
        w_cum = cum_traces_by_id[winner_id]
        base_wealth = (1.0 + float(w_cum[test_start - 1])) if test_start > 0 else 1.0
        scale = prev_fold_wealth * bcf / max(1e-12, base_wealth)

        last_w = prev_fold_wealth
        for t in range(test_start, test_end):
            w_t = max(1e-12, scale * (1.0 + float(w_cum[t])))
            oos_cum[t - oos_start] = w_t - 1.0
            last_w = w_t
        prev_fold_wealth = last_w

    return oos_cum


def export_web_data_bundle(
    output_dir: Path | str = DEFAULT_WEB_DATA_DIR,
    *,
    dataset_names: Sequence[str] | None = None,
    bps_presets: Sequence[float] = DEFAULT_BPS_PRESETS,
    mc_trials: int = 500,
    seed: int = 42,
    weight_sample_step: int | None = None,
    data_dir: Path | str | None = None,
    modern_etfs_csv: Path | str | None = None,
) -> dict[str, Path]:
    """Run honest backend sweeps and write chunked ``schema_version: 4`` JSON artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_order = (
        list(dataset_names)
        if dataset_names is not None
        else available_datasets(modern_etfs_csv=modern_etfs_csv)
    )
    clean_bps = tuple(sorted({float(b) for b in bps_presets}))
    if not clean_bps:
        raise ValueError("bps_presets must contain at least one cost value.")
    default_bps = 10.0 if 10.0 in clean_bps else clean_bps[0]
    default_bps_key = f"{default_bps:g}"

    manifest_datasets: dict[str, Any] = {}
    written_paths: dict[str, Path] = {}

    for ds_key in ds_order:
        dataset = load_named_dataset(
            ds_key,
            data_dir=data_dir,
            modern_etfs_csv=modern_etfs_csv,
        )
        ds_meta = DATASET_METADATA.get(
            ds_key,
            {
                "short_label": ds_key.capitalize(),
                "title": ds_key.capitalize(),
                "subtitle": "",
                "regime_presets": [{"id": "full", "label": "Full", "start": None, "end": None}],
            },
        )
        effective_weight_step = (
            int(weight_sample_step)
            if weight_sample_step is not None
            else (15 if dataset.n_periods >= 4000 else (10 if dataset.n_periods >= 2500 else 5))
        )

        # Single-pass multi-bps Monte Carlo baseline draws (exact parity with per-bps calls).
        mc_by_bps = simulate_random_choice_baseline_multi_bps(
            dataset.return_matrix,
            n_trials=mc_trials,
            bps_presets=clean_bps,
            seed=seed,
        )

        # Run cost-agnostic strategies and epsilon sweep once per dataset, then reprice exactly.
        base_strategies = build_default_strategies(seed=seed, cost_bps=0.0, suite="all")
        agnostic_base_results: dict[str, BacktestResult] = {}
        for key, strat in base_strategies:
            if strat.name not in _COST_AWARE_STRATEGIES:
                agnostic_base_results[key] = run_portfolio_backtest(strat, dataset, cost_bps=0.0)

        base_eps_results: list[tuple[float, BacktestResult]] = [
            (
                eps,
                run_portfolio_backtest(
                    EpsilonGreedyPortfolio(
                        epsilon=eps,
                        seed=seed + offset,
                        initial_exploration=True,
                        name=f"epsilon_greedy_{eps:g}",
                    ),
                    dataset,
                    cost_bps=0.0,
                ),
            )
            for offset, eps in enumerate(EPSILON_SWEEP_VALUES)
        ]

        weights_strategies: dict[str, Any] = {}
        weight_dates: list[str] = []
        bps_files: dict[str, str] = {}
        causal_covs = precompute_causal_ewma_covariances(dataset)
        factor_set = build_dataset_factors(dataset, dataset_name=ds_key)

        for bps in clean_bps:
            bps_key = f"{bps:g}"
            mc_returns = mc_by_bps[bps]
            sorted_mc = sorted(mc_returns)
            mid = len(sorted_mc) // 2
            mc_median = (
                sorted_mc[mid]
                if len(sorted_mc) % 2 == 1
                else 0.5 * (sorted_mc[mid - 1] + sorted_mc[mid])
            )
            mc_mean = sum(mc_returns) / float(len(mc_returns))

            strategies = build_default_strategies(seed=seed, cost_bps=bps, suite="all")
            results_by_key: dict[str, BacktestResult] = {}
            for key, strat in strategies:
                if key in agnostic_base_results:
                    results_by_key[key] = _reprice_backtest_result(agnostic_base_results[key], bps)
                else:
                    results_by_key[key] = run_portfolio_backtest(strat, dataset, cost_bps=bps)

            ew_res = results_by_key["equal_weight"]
            ordered_results: list[BacktestResult] = []
            metrics_list: list[PortfolioMetrics] = []
            for key, _ in strategies:
                res = results_by_key[key]
                ordered_results.append(res)
                metrics_list.append(
                    compute_portfolio_metrics(
                        res,
                        dataset=dataset,
                        equal_weight_result=ew_res,
                        mc_random_cum_returns=mc_returns,
                    )
                )
            metrics_list = apply_multiple_testing_adjustments(
                ordered_results,
                metrics_list,
                benchmark_name="equal_weight",
            )

            # Encode cumulative net returns as log-wealth integer delta-bps first differences
            # for uniform 0.5-bps relative precision across 20-year horizons at <=600 KiB/chunk.
            traces_log_bps_delta: dict[str, list[int]] = {}
            strat_summaries: list[dict[str, Any]] = []
            results_by_name: dict[str, BacktestResult] = {}
            for res, metrics in zip(ordered_results, metrics_list, strict=True):
                s_name = metrics.strategy_name
                if s_name not in STRATEGY_METADATA:
                    continue
                results_by_name[s_name] = res
                traces_log_bps_delta[s_name] = encode_log_bps_delta(
                    res.cumulative_net_returns,
                    scale=10_000.0,
                )
                strat_summaries.append(_serialize_strategy_metrics(metrics))

                if bps_key == default_bps_key:
                    w_dates, w_payload = _quantize_weekly_weights(
                        res,
                        sample_step=effective_weight_step,
                        top_k=6,
                    )
                    w_payload["risk_budget"] = compute_euler_risk_budget(
                        res,
                        causal_covs,
                        ds_meta["regime_presets"],
                    )
                    if not weight_dates:
                        weight_dates = w_dates
                    weights_strategies[s_name] = w_payload

            wf_ledgers = build_compact_walk_forward_ledgers(
                dataset,
                results_by_name,
                [s["id"] for s in strat_summaries],
                dataset_name=ds_key,
                equal_weight_result=ew_res,
                cost_bps=bps,
            )

            eps_sweep = [
                {
                    "epsilon": eps,
                    "final_return": round(
                        _reprice_backtest_result(base_res, bps).cumulative_net_returns[-1], 6
                    ),
                }
                for eps, base_res in base_eps_results
            ]

            n_eff = metrics_list[0].effective_trials if metrics_list else None
            bps_filename = f"ds_{ds_key}_bps{bps_key}.json"
            bps_files[bps_key] = bps_filename
            bps_payload: dict[str, Any] = {
                "schema_version": BUNDLE_SCHEMA_VERSION,
                "id": ds_key,
                "cost_bps": bps,
                "trace_scale": 10000,
                "trace_encoding": "log_bps_delta",
                "mc_median_return": round(mc_median, 6),
                "mc_mean_return": round(mc_mean, 6),
                "effective_trials": _round_opt(n_eff, 3),
                "strategies": strat_summaries,
                "traces_log_bps_delta": traces_log_bps_delta,
                "epsilon_sweep": eps_sweep,
            }
            if wf_ledgers is not None:
                bps_payload["walk_forward"] = wf_ledgers
            written_paths[bps_filename] = _atomic_write_json(out_dir / bps_filename, bps_payload)

        meta_filename = f"ds_{ds_key}_meta.json"
        weights_filename = f"weights_{ds_key}.json"
        factors_filename = f"factors_{ds_key}.json"

        meta_payload: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "id": ds_key,
            "short_label": ds_meta["short_label"],
            "title": ds_meta["title"],
            "subtitle": ds_meta["subtitle"],
            "tickers": list(dataset.tickers),
            "start_date": dataset.start_date,
            "end_date": dataset.end_date,
            "n_periods": dataset.n_periods,
            "has_risk_free": dataset.risk_free_returns is not None,
            "mc_trials": mc_trials,
            "bps_presets": [f"{b:g}" for b in clean_bps],
            "default_bps": default_bps_key,
            "trace_scale": 10000,
            "trace_encoding": "log_bps_delta",
            "regime_presets": ds_meta["regime_presets"],
            "dates": list(dataset.dates),
        }
        if dataset.risk_free_returns is not None:
            meta_payload["rf_ann_bps_delta"] = encode_rf_ann_bps_delta(dataset.risk_free_returns)

        weights_payload: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "id": ds_key,
            "cost_bps": default_bps,
            "sample_step": effective_weight_step,
            "unit": "permille",
            "series_encoding": "delta_permille",
            "tickers": list(dataset.tickers),
            "dates": weight_dates,
            "strategies": weights_strategies,
        }

        factors_payload: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "id": ds_key,
            "model_type": factor_set.model_type,
            "n_periods": factor_set.n_periods,
            "scale": 10000,
            "factors": [
                {
                    "id": fname,
                    "label": flabel,
                    "excess_bps": encode_factor_bps(fseries, scale=10_000.0),
                }
                for fname, flabel, fseries in zip(
                    factor_set.factor_names,
                    factor_set.factor_labels,
                    factor_set.factor_excess_returns,
                    strict=True,
                )
            ],
        }

        written_paths[meta_filename] = _atomic_write_json(out_dir / meta_filename, meta_payload)
        written_paths[weights_filename] = _atomic_write_json(
            out_dir / weights_filename,
            weights_payload,
        )
        written_paths[factors_filename] = _atomic_write_json(
            out_dir / factors_filename,
            factors_payload,
        )

        manifest_datasets[ds_key] = {
            "id": ds_key,
            "short_label": ds_meta["short_label"],
            "title": ds_meta["title"],
            "subtitle": ds_meta["subtitle"],
            "tickers": list(dataset.tickers),
            "start_date": dataset.start_date,
            "end_date": dataset.end_date,
            "n_periods": dataset.n_periods,
            "has_risk_free": dataset.risk_free_returns is not None,
            "meta_file": meta_filename,
            "bps_files": bps_files,
            "weights_file": weights_filename,
            "factors_file": factors_filename,
            "regime_presets": ds_meta["regime_presets"],
        }

    strategy_catalog = [
        {
            "id": sid,
            "label": meta["label"],
            "short_label": meta["short_label"],
            "family": meta["family"],
            "featured": meta["featured"],
            "dashed": meta["dashed"],
        }
        for sid, meta in STRATEGY_METADATA.items()
    ]

    default_ds = (
        "modern_regimes"
        if "modern_regimes" in ds_order
        else ("big" if "big" in ds_order else ds_order[0])
    )
    manifest_payload: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "repo_url": "https://github.com/jsontm/ml_portfolio_risk_manager",
        "default_dataset": default_ds,
        "default_bps": default_bps_key,
        "bps_presets": [f"{b:g}" for b in clean_bps],
        "mc_trials": mc_trials,
        "seed": seed,
        "dataset_order": ds_order,
        "datasets": manifest_datasets,
        "strategies": strategy_catalog,
        "presets": WEB_PRESETS,
    }
    written_paths["manifest.json"] = _atomic_write_json(
        out_dir / "manifest.json",
        manifest_payload,
    )
    return written_paths


def _read_strategy_trace(
    input_dir: Path,
    dataset_name: str,
    strategy_name: str,
    decimals: int = 5,
) -> tuple[list[str], list[float]]:
    if strategy_name == "epsilon_greedy_0.1":
        sweep = _read_epsilon_sweep(input_dir, dataset_name, decimals=decimals)
        entry = sweep["0.1"]
        return entry["dates"], entry["cumulative_net_returns"]

    meta = STRATEGY_METADATA[strategy_name]
    csv_path = input_dir / str(meta["csv_template"]).format(ds=dataset_name)
    dates: list[str] = []
    cum_net: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            dates.append(row["date"])
            cum_net.append(round(float(row["cumulative_net_return"]), decimals))
    return dates, cum_net


def _read_epsilon_sweep(
    input_dir: Path,
    dataset_name: str,
    decimals: int = 5,
) -> dict[str, dict[str, Any]]:
    csv_path = input_dir / f"epsilon_greedy_{dataset_name}_stocks.csv"
    grouped_dates: dict[str, list[str]] = {}
    grouped_cum: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = f"{float(row['epsilon']):g}"
            grouped_dates.setdefault(key, []).append(row["date"])
            grouped_cum.setdefault(key, []).append(
                round(float(row["cumulative_net_return"]), decimals)
            )

    result: dict[str, dict[str, Any]] = {}
    for key in sorted(grouped_dates.keys(), key=float):
        series = grouped_cum[key]
        result[key] = {
            "epsilon": float(key),
            "dates": grouped_dates[key],
            "cumulative_net_returns": series,
            "final_return": series[-1] if series else 0.0,
        }
    return result


def build_web_explorer_payload(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    decimals: int = 5,
) -> dict[str, Any]:
    """Assemble the legacy single-file ``schema_version: 1`` JSON payload from CSVs."""
    src_dir = Path(input_dir)
    summary_path = src_dir / "summary_report.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Summary report not found at {summary_path}. "
            "Run `python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500` first."
        )

    with summary_path.open("r", encoding="utf-8") as handle:
        summary: dict[str, Any] = json.load(handle)

    datasets_out: dict[str, Any] = {}
    for ds_key, ds_raw in summary["datasets"].items():
        ds_meta = DATASET_METADATA.get(
            ds_key,
            {"short_label": ds_key.capitalize(), "title": ds_key.capitalize(), "subtitle": ""},
        )
        dates: list[str] = []
        traces: dict[str, list[float]] = {}
        strategies_summary: list[dict[str, Any]] = []

        for strat in ds_raw["strategies"]:
            s_name = str(strat["strategy_name"])
            if s_name not in STRATEGY_METADATA:
                continue
            s_dates, s_cum = _read_strategy_trace(src_dir, ds_key, s_name, decimals=decimals)
            if not dates:
                dates = s_dates
            traces[s_name] = s_cum
            strategies_summary.append(
                {
                    "id": s_name,
                    "label": STRATEGY_METADATA[s_name]["label"],
                    "short_label": STRATEGY_METADATA[s_name]["short_label"],
                    "family": STRATEGY_METADATA[s_name]["family"],
                    "featured": STRATEGY_METADATA[s_name]["featured"],
                    "dashed": STRATEGY_METADATA[s_name]["dashed"],
                    "cumulative_return": round(float(strat["cumulative_return"]), 6),
                    "cumulative_gross_return": round(float(strat["cumulative_gross_return"]), 6),
                    "cagr": round(float(strat["cagr"]), 6),
                    "annualized_volatility": round(float(strat["annualized_volatility"]), 6),
                    "sharpe_ratio": round(float(strat["sharpe_ratio"]), 4),
                    "sortino_ratio": round(float(strat["sortino_ratio"]), 4),
                    "max_drawdown": round(float(strat["max_drawdown"]), 6),
                    "calmar_ratio": round(float(strat["calmar_ratio"]), 4),
                    "var_95": round(float(strat["var_95"]), 6),
                    "cvar_95": round(float(strat["cvar_95"]), 6),
                    "mean_daily_turnover": round(float(strat["mean_daily_turnover"]), 6),
                    "total_cost_drag": round(float(strat["total_cost_drag"]), 6),
                    "regret_vs_best_stock": _round_opt(strat.get("regret_vs_best_stock"), 6),
                    "paired_p_value_vs_ew": _round_opt(strat.get("paired_p_value_vs_ew"), 4),
                    "newey_west_p_value_vs_ew": _round_opt(
                        strat.get("newey_west_p_value_vs_ew"), 4
                    ),
                    "bh_q_value_vs_ew": _round_opt(strat.get("bh_q_value_vs_ew"), 4),
                    "deflated_sharpe_ratio": _round_opt(strat.get("deflated_sharpe_ratio"), 4),
                    "mc_random_p_value": _round_opt(strat.get("mc_random_p_value"), 4),
                }
            )

        sweep_raw = _read_epsilon_sweep(src_dir, ds_key, decimals=decimals)
        epsilon_sweep = [
            {
                "epsilon": entry["epsilon"],
                "final_return": round(float(entry["final_return"]), 6),
            }
            for entry in sweep_raw.values()
        ]

        datasets_out[ds_key] = {
            "id": ds_key,
            "short_label": ds_meta["short_label"],
            "title": ds_meta["title"],
            "subtitle": ds_meta["subtitle"],
            "tickers": list(ds_raw["tickers"]),
            "start_date": ds_raw["start_date"],
            "end_date": ds_raw["end_date"],
            "n_periods": int(ds_raw["n_periods"]),
            "cost_bps": float(ds_raw["cost_bps"]),
            "mc_trials": int(ds_raw["mc_trials"]),
            "mc_median_return": round(float(ds_raw["mc_median_return"]), 6),
            "mc_mean_return": round(float(ds_raw["mc_mean_return"]), 6),
            "dates": dates,
            "traces": traces,
            "strategies": strategies_summary,
            "epsilon_sweep": epsilon_sweep,
        }

    return {
        "schema_version": 1,
        "repo_url": "https://github.com/jsontm/ml_portfolio_risk_manager",
        "cost_bps": float(summary["cost_bps"]),
        "mc_trials": int(summary["mc_trials"]),
        "seed": int(summary["seed"]),
        "dataset_order": list(datasets_out.keys()),
        "datasets": datasets_out,
    }


def export_web_data(
    input_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_path: Path | str = DEFAULT_WEB_DATA_PATH,
    *,
    decimals: int = 5,
) -> Path:
    """Build and atomically write the legacy single-file JSON payload."""
    payload = build_web_explorer_payload(input_dir=input_dir, decimals=decimals)
    return _atomic_write_json(Path(output_path), payload)


def _parse_bps_presets(raw: str) -> tuple[float, ...]:
    vals = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not vals or any(v < 0.0 for v in vals):
        raise ValueError(f"Invalid --cost-sweep values: {raw!r}.")
    return tuple(vals)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export-web-data",
        description="Export chunked v4 JSON bundles (or legacy single-file JSON) for web/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_WEB_DATA_DIR,
        help=(
            f"Destination directory for schema_version {BUNDLE_SCHEMA_VERSION} chunks "
            f"(default: {DEFAULT_WEB_DATA_DIR})."
        ),
    )
    parser.add_argument(
        "--cost-sweep",
        type=str,
        default="0,10,25,50",
        help="Comma-separated cost bps presets for chunked v4 export (default: 0,10,25,50).",
    )
    parser.add_argument(
        "--mc-trials",
        type=int,
        default=500,
        help="Monte Carlo random-choice trials per cost preset (default: 500).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset keys to export (default: all available).",
    )
    parser.add_argument(
        "--modern-etfs-csv",
        type=Path,
        default=None,
        help="Optional path to modern cross-asset ETF CSV.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory containing backtest CSVs and summary_report.json "
            "(for --output legacy mode)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional legacy single-file output path (schema_version 1).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.output is not None:
        written = export_web_data(input_dir=args.input_dir, output_path=args.output)
        print(f"Exported legacy single-file web dataset: {written}")
        return 0

    bps_presets = _parse_bps_presets(args.cost_sweep)
    ds_filter = (
        [item.strip() for item in args.datasets.split(",") if item.strip()]
        if args.datasets
        else None
    )
    written_map = export_web_data_bundle(
        output_dir=args.output_dir,
        dataset_names=ds_filter,
        bps_presets=bps_presets,
        mc_trials=args.mc_trials,
        seed=args.seed,
        modern_etfs_csv=args.modern_etfs_csv,
    )
    sizes = verify_bundle_budgets(written_map)
    print(
        f"Exported chunked v{BUNDLE_SCHEMA_VERSION} web explorer bundle "
        f"({len(written_map)} files) -> {args.output_dir}"
    )
    for fname, size_bytes in sorted(sizes.items()):
        print(f"  {fname:<34} {size_bytes / 1024.0:6.1f} KiB ({size_bytes:,d} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
