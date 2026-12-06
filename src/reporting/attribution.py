"""Pure-stdlib Multi-Factor Return Attribution (OLS + Symmetrized Newey-West HAC).

Decomposes portfolio excess returns into risk-adjusted alpha and factor betas via
strict excess-return ordinary least squares with exact symmetrized Bartlett
Newey-West (1987/1994) heteroskedasticity- and autocorrelation-consistent (HAC)
standard errors:

    r_{p,t} - r_{f,t} = alpha + sum_{k=1}^M beta_k * f_{k,t} + u_t

Design invariants:
  * **Zero Cash Collinearity:** Cash / T-bill returns are strictly subtracted from
    strategy and single-asset factor returns (never included as an OLS regressor).
  * **Exact Symmetrized Bartlett HAC:** Computes
    ``S_NW = Gamma_0 + sum_{k=1}^L (1 - k/(L+1)) * (Gamma_k + Gamma_k^T)`` with
    finite-sample DOF scaling ``n / (n - p)``, so ``nw_lag=0`` reduces identically
    to White HC1 heteroskedasticity-consistent covariance.
  * **Zero Lookahead:** Macro ETF factors use contemporaneous excess returns of
    ``SPY, TLT, GLD, DBC``; equity-universe style factors (``Market``, ``Trend``,
    ``Low-Vol``) form dollar-neutral weights strictly from returns in ``[0, t)``.
  * **Zero External Dependencies:** Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from src.data.json_functions import AlignedStockDataset
from src.reporting.metrics import BacktestResult, student_t_two_sided_p_value

FactorModelType = Literal["macro_etf", "equity_style"]

_MACRO_ETF_FACTORS: tuple[tuple[str, str], ...] = (
    ("SPY", "Equity (SPY)"),
    ("TLT", "Duration (TLT)"),
    ("GLD", "Gold (GLD)"),
    ("DBC", "Commodities (DBC)"),
)


@dataclass(frozen=True)
class FactorExposure:
    """Estimated loading and arithmetic return contribution for one factor."""

    name: str
    label: str
    beta: float
    se_hac: float
    t_stat: float | None
    p_value: float
    factor_annualized_mean: float
    annualized_return_contrib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "beta": round(self.beta, 6),
            "se_hac": round(self.se_hac, 6),
            "t_stat": round(self.t_stat, 4) if self.t_stat is not None else None,
            "p_value": round(self.p_value, 4),
            "factor_annualized_mean": round(self.factor_annualized_mean, 6),
            "annualized_return_contrib": round(self.annualized_return_contrib, 6),
        }


@dataclass(frozen=True)
class FactorAttributionResult:
    """Multi-factor OLS + Newey-West HAC attribution report for one strategy."""

    strategy_name: str
    factor_names: tuple[str, ...]
    n_obs: int
    nw_lag: int
    daily_alpha: float
    annualized_alpha: float
    annualized_alpha_se_hac: float
    alpha_t_stat: float | None
    alpha_p_value: float
    r_squared: float
    adj_r_squared: float
    idiosyncratic_vol: float
    information_ratio: float | None
    annualized_excess_return: float
    exposures: tuple[FactorExposure, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "factor_names": list(self.factor_names),
            "n_obs": self.n_obs,
            "nw_lag": self.nw_lag,
            "daily_alpha": round(self.daily_alpha, 8),
            "annualized_alpha": round(self.annualized_alpha, 6),
            "annualized_alpha_se_hac": round(self.annualized_alpha_se_hac, 6),
            "alpha_t_stat": (
                round(self.alpha_t_stat, 4) if self.alpha_t_stat is not None else None
            ),
            "alpha_p_value": round(self.alpha_p_value, 4),
            "r_squared": round(self.r_squared, 6),
            "adj_r_squared": round(self.adj_r_squared, 6),
            "idiosyncratic_vol": round(self.idiosyncratic_vol, 6),
            "information_ratio": (
                round(self.information_ratio, 4)
                if self.information_ratio is not None
                else None
            ),
            "annualized_excess_return": round(self.annualized_excess_return, 6),
            "exposures": [exp.to_dict() for exp in self.exposures],
        }


@dataclass(frozen=True)
class DatasetFactorSet:
    """Calendar-aligned strictly causal daily excess factor series for a dataset."""

    dataset_name: str
    model_type: FactorModelType
    factor_names: tuple[str, ...]
    factor_labels: tuple[str, ...]
    factor_excess_returns: tuple[tuple[float, ...], ...]
    dates: tuple[str, ...]

    @property
    def n_factors(self) -> int:
        return len(self.factor_names)

    @property
    def n_periods(self) -> int:
        return len(self.dates)


def default_newey_west_lag(n_obs: int, n_params: int = 1) -> int:
    """Automatic Bartlett bandwidth ``floor(4 * (n / 100)^(2/9))`` clamped safely."""
    max_allowed = max(0, n_obs - max(2, n_params + 1))
    if n_obs <= 2 or max_allowed == 0:
        return 0
    raw = math.floor(4.0 * math.pow(float(n_obs) / 100.0, 2.0 / 9.0))
    return min(max_allowed, max(1, raw))


def _invert_symmetric_matrix(
    mat: Sequence[Sequence[float]],
    *,
    pivot_tol: float = 1e-10,
) -> list[list[float]]:
    """Invert a symmetric positive-definite matrix using equilibrated Gauss-Jordan.

    Normalizes rows/columns by ``sqrt(A_ii)`` prior to partial-pivoted Gauss-Jordan so
    mixed-scale normal equations (intercept ``O(n)`` alongside daily returns ``O(1e-4 n)``)
    achieve near-machine precision and a scale-invariant collinearity guard.
    """
    p = len(mat)
    if p == 0:
        return []

    diag_scale: list[float] = []
    for i in range(p):
        d_val = float(mat[i][i])
        if not math.isfinite(d_val) or d_val <= 1e-15:
            raise ValueError(
                "Factor design matrix is degenerate (zero-variance or non-finite column)."
            )
        diag_scale.append(math.sqrt(d_val))

    aug: list[list[float]] = []
    for i in range(p):
        si = diag_scale[i]
        row = [float(mat[i][j]) / (si * diag_scale[j]) for j in range(p)]
        row.extend(1.0 if i == j else 0.0 for j in range(p))
        aug.append(row)

    for col in range(p):
        pivot_row = max(range(col, p), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if not math.isfinite(pivot_val) or abs(pivot_val) < pivot_tol:
            raise ValueError(
                "Factor design matrix is singular or nearly collinear "
                f"(scaled pivot {abs(pivot_val):.3e} < {pivot_tol:.1e})."
            )
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        inv_pivot = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, 2 * p):
            row_c[j] *= inv_pivot

        for r in range(p):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, 2 * p):
                row_r[j] -= factor * row_c[j]

    inv_mat: list[list[float]] = [[0.0] * p for _ in range(p)]
    for i in range(p):
        si = diag_scale[i]
        for j in range(p):
            inv_mat[i][j] = aug[i][p + j] / (si * diag_scale[j])

    # Enforce exact symmetry to remove O(1e-16) numerical drift.
    for i in range(p):
        for j in range(i + 1, p):
            avg = 0.5 * (inv_mat[i][j] + inv_mat[j][i])
            inv_mat[i][j] = avg
            inv_mat[j][i] = avg
    return inv_mat


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    n_rows = len(a)
    n_inner = len(b)
    n_cols = len(b[0]) if n_inner > 0 else 0
    out: list[list[float]] = [[0.0] * n_cols for _ in range(n_rows)]
    for i in range(n_rows):
        row_a = a[i]
        row_o = out[i]
        for k in range(n_inner):
            aik = row_a[k]
            row_b = b[k]
            for j in range(n_cols):
                row_o[j] += aik * row_b[j]
    return out


def _safe_t_and_p(coef: float, se: float, dof: int) -> tuple[float | None, float]:
    """Return ``(t_stat, two_sided_p_value)`` guarding exact noiseless fits."""
    if se <= 1e-12:
        if abs(coef) <= 1e-12:
            return (0.0, 1.0)
        return (None, 0.0)
    t_stat = coef / se
    p_val = student_t_two_sided_p_value(t_stat, float(dof))
    return (t_stat, p_val)


def fit_factor_attribution(
    strategy_returns: Sequence[float],
    factor_excess_returns: Sequence[Sequence[float]],
    *,
    factor_names: Sequence[str],
    factor_labels: Sequence[str] | None = None,
    risk_free_returns: Sequence[float] | None = None,
    strategy_name: str = "",
    nw_lag: int | None = None,
    trading_days: int = 252,
) -> FactorAttributionResult:
    """Fit excess-return multi-factor OLS with exact symmetrized Newey-West HAC SEs.

    Parameters
    ----------
    strategy_returns:
        Daily strategy net returns ``r_{p,t}`` of length ``n``.
    factor_excess_returns:
        Sequence of ``M`` factor excess return series, each of length ``n``.
    factor_names:
        Short identifiers for each factor (length ``M``).
    factor_labels:
        Optional display labels for each factor (defaults to ``factor_names``).
    risk_free_returns:
        Optional daily risk-free series ``r_{f,t}`` subtracted from ``strategy_returns``.
        Never added as a regressor.
    nw_lag:
        Optional Bartlett HAC lag truncation ``L >= 0`` (``0`` = exact White HC1).
        Defaults to ``floor(4 * (n / 100)^(2/9))``.
    """
    n = len(strategy_returns)
    n_factors = len(factor_excess_returns)
    if n_factors == 0:
        raise ValueError("At least one factor series is required for attribution.")
    if len(factor_names) != n_factors:
        raise ValueError(
            f"factor_names length ({len(factor_names)}) != n_factors ({n_factors})."
        )
    labels = tuple(factor_labels) if factor_labels is not None else tuple(factor_names)
    if len(labels) != n_factors:
        raise ValueError(
            f"factor_labels length ({len(labels)}) != n_factors ({n_factors})."
        )
    if risk_free_returns is not None and len(risk_free_returns) != n:
        raise ValueError(
            f"risk_free_returns length ({len(risk_free_returns)}) != strategy_returns ({n})."
        )
    for idx, col in enumerate(factor_excess_returns):
        if len(col) != n:
            raise ValueError(
                f"Factor {factor_names[idx]!r} length ({len(col)}) != strategy_returns ({n})."
            )

    p = n_factors + 1
    dof = n - p
    if dof < 2:
        raise ValueError(
            f"Insufficient observations ({n}) for {n_factors}-factor OLS "
            f"(requires at least {p + 2} observations)."
        )
    if nw_lag is not None and nw_lag < 0:
        raise ValueError(f"nw_lag must be >= 0 when specified, got {nw_lag!r}.")
    if trading_days <= 0:
        raise ValueError(f"trading_days must be > 0, got {trading_days!r}.")

    lag = default_newey_west_lag(n, p) if nw_lag is None else min(n - 2, nw_lag)

    y: list[float] = [
        float(strategy_returns[t])
        - (float(risk_free_returns[t]) if risk_free_returns is not None else 0.0)
        for t in range(n)
    ]

    # Validate non-degenerate factor columns before forming normal equations.
    factor_means: list[float] = []
    for k in range(n_factors):
        col = factor_excess_returns[k]
        mean_k = sum(float(v) for v in col) / float(n)
        var_k = sum((float(v) - mean_k) ** 2 for v in col) / float(n - 1)
        if not math.isfinite(var_k) or var_k <= 1e-24:
            raise ValueError(
                f"Factor {factor_names[k]!r} has near-zero variance over the sample window."
            )
        factor_means.append(mean_k)

    # Assemble X^T X and X^T y where row x_t = [1.0, f_{1,t}, ..., f_{M,t}].
    xtx: list[list[float]] = [[0.0] * p for _ in range(p)]
    xty: list[float] = [0.0] * p
    x_rows: list[list[float]] = []

    for t in range(n):
        row = [1.0] + [float(factor_excess_returns[k][t]) for k in range(n_factors)]
        x_rows.append(row)
        yt = y[t]
        for i in range(p):
            ri = row[i]
            xty[i] += ri * yt
            xtx_i = xtx[i]
            for j in range(i, p):
                xtx_i[j] += ri * row[j]

    for i in range(p):
        for j in range(i + 1, p):
            xtx[j][i] = xtx[i][j]

    xtx_inv = _invert_symmetric_matrix(xtx)
    theta: list[float] = [
        sum(xtx_inv[i][j] * xty[j] for j in range(p)) for i in range(p)
    ]

    # Residuals u_t and score vectors g_t = x_t * u_t.
    mean_y = sum(y) / float(n)
    tss = 0.0
    rss = 0.0
    scores: list[list[float]] = []
    for t in range(n):
        row = x_rows[t]
        pred = sum(row[j] * theta[j] for j in range(p))
        u_t = y[t] - pred
        dy = y[t] - mean_y
        tss += dy * dy
        rss += u_t * u_t
        scores.append([row[j] * u_t for j in range(p)])

    # Exact symmetrized Bartlett Newey-West meat:
    #   S_NW = Gamma_0 + sum_{k=1}^L (1 - k/(L+1)) * (Gamma_k + Gamma_k^T)
    meat: list[list[float]] = [[0.0] * p for _ in range(p)]
    for t in range(n):
        gt = scores[t]
        for i in range(p):
            gti = gt[i]
            m_i = meat[i]
            for j in range(i, p):
                m_i[j] += gti * gt[j]
    for i in range(p):
        for j in range(i + 1, p):
            meat[j][i] = meat[i][j]

    for k in range(1, lag + 1):
        weight = 1.0 - float(k) / float(lag + 1)
        for t in range(k, n):
            gt = scores[t]
            gl = scores[t - k]
            for i in range(p):
                gti = gt[i]
                gli = gl[i]
                m_i = meat[i]
                for j in range(i, p):
                    m_i[j] += weight * (gti * gl[j] + gli * gt[j])
        for i in range(p):
            for j in range(i + 1, p):
                meat[j][i] = meat[i][j]

    # Finite-sample HC1-consistent DOF scaling: (n / (n - p)) * (X'X)^-1 S_NW (X'X)^-1.
    dof_scale = float(n) / float(dof)
    cov_raw = _mat_mul(_mat_mul(xtx_inv, meat), xtx_inv)
    ses: list[float] = [
        math.sqrt(max(0.0, dof_scale * cov_raw[j][j])) for j in range(p)
    ]

    td = float(trading_days)
    daily_alpha = theta[0]
    ann_alpha = daily_alpha * td
    ann_alpha_se = ses[0] * td
    alpha_t, alpha_p = _safe_t_and_p(daily_alpha, ses[0], dof)

    if tss <= 1e-24:
        r_squared = 0.0
        adj_r_squared = 0.0
    else:
        r_squared = min(1.0, max(0.0, 1.0 - rss / tss))
        adj_r_squared = 1.0 - (1.0 - r_squared) * (float(n - 1) / float(dof))

    resid_var = max(0.0, rss / float(dof))
    idio_vol = math.sqrt(resid_var) * math.sqrt(td)
    if idio_vol <= 1e-12:
        info_ratio: float | None = 0.0 if abs(ann_alpha) <= 1e-12 else None
    else:
        info_ratio = ann_alpha / idio_vol

    exposures: list[FactorExposure] = []
    for k in range(n_factors):
        beta_k = theta[k + 1]
        se_k = ses[k + 1]
        t_k, p_k = _safe_t_and_p(beta_k, se_k, dof)
        f_mean_ann = factor_means[k] * td
        contrib_ann = beta_k * f_mean_ann
        exposures.append(
            FactorExposure(
                name=str(factor_names[k]),
                label=str(labels[k]),
                beta=beta_k,
                se_hac=se_k,
                t_stat=t_k,
                p_value=p_k,
                factor_annualized_mean=f_mean_ann,
                annualized_return_contrib=contrib_ann,
            )
        )

    return FactorAttributionResult(
        strategy_name=strategy_name,
        factor_names=tuple(str(nm) for nm in factor_names),
        n_obs=n,
        nw_lag=lag,
        daily_alpha=daily_alpha,
        annualized_alpha=ann_alpha,
        annualized_alpha_se_hac=ann_alpha_se,
        alpha_t_stat=alpha_t,
        alpha_p_value=alpha_p,
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        idiosyncratic_vol=idio_vol,
        information_ratio=info_ratio,
        annualized_excess_return=mean_y * td,
        exposures=tuple(exposures),
    )


def build_dataset_factors(
    dataset: AlignedStockDataset,
    *,
    dataset_name: str = "dataset",
    lookback_days: int = 63,
    min_obs: int = 21,
) -> DatasetFactorSet:
    """Build strictly causal dataset-aware daily excess factor return series.

    * **Cross-Asset Macro ETFs** (when ``{"SPY", "TLT", "GLD", "DBC"} <= tickers``):
      returns 4 excess factor series ``Equity (SPY)``, ``Duration (TLT)``,
      ``Gold (GLD)``, and ``Commodities (DBC)``.
    * **Equity Universes** (all other universes): returns 3 strictly causal tradable
      factors — ``Market (EW)`` excess return plus zero-cost dollar-neutral
      ``Trend (63d Top-Bot)`` and ``Low-Vol (63d Low-High)`` tercile spreads whose
      weights on day ``t`` depend strictly on returns in ``[0, t)``.
    """
    n_periods = dataset.n_periods
    n_assets = dataset.n_assets
    rf = dataset.risk_free_returns
    ticker_lookup = {tk.upper(): idx for idx, tk in enumerate(dataset.tickers)}

    macro_keys = {sym for sym, _ in _MACRO_ETF_FACTORS}
    if macro_keys.issubset(ticker_lookup.keys()):
        names: list[str] = []
        labels: list[str] = []
        series_list: list[tuple[float, ...]] = []
        for sym, lbl in _MACRO_ETF_FACTORS:
            col_idx = ticker_lookup[sym]
            ex = tuple(
                float(dataset.return_matrix[t][col_idx])
                - (float(rf[t]) if rf is not None else 0.0)
                for t in range(n_periods)
            )
            names.append(sym)
            labels.append(lbl)
            series_list.append(ex)
        return DatasetFactorSet(
            dataset_name=dataset_name,
            model_type="macro_etf",
            factor_names=tuple(names),
            factor_labels=tuple(labels),
            factor_excess_returns=tuple(series_list),
            dates=dataset.dates,
        )

    # Equity universe: strictly causal Market (EW), Trend (63d Top-Bot), Low-Vol (63d Low-High).
    inv_d = 1.0 / float(n_assets)
    mkt_series: list[float] = [
        (sum(float(v) for v in dataset.return_matrix[t]) * inv_d)
        - (float(rf[t]) if rf is not None else 0.0)
        for t in range(n_periods)
    ]

    if n_assets < 2:
        return DatasetFactorSet(
            dataset_name=dataset_name,
            model_type="equity_style",
            factor_names=("MKT",),
            factor_labels=("Market (EW)",),
            factor_excess_returns=(tuple(mkt_series),),
            dates=dataset.dates,
        )

    k_leg = max(1, n_assets // 3)
    inv_k = 1.0 / float(k_leg)
    eff_min_obs = max(2, min(min_obs, max(2, n_periods // 5)))

    # Prefix sums of log(1 + r), r, and r^2 for O(1) strictly causal [max(0, t-L), t) lookbacks.
    prefix_log: list[list[float]] = [[0.0] * (n_periods + 1) for _ in range(n_assets)]
    prefix_r: list[list[float]] = [[0.0] * (n_periods + 1) for _ in range(n_assets)]
    prefix_r2: list[list[float]] = [[0.0] * (n_periods + 1) for _ in range(n_assets)]

    for t in range(n_periods):
        row = dataset.return_matrix[t]
        for i in range(n_assets):
            ri = float(row[i])
            prefix_log[i][t + 1] = prefix_log[i][t] + math.log(max(1e-12, 1.0 + ri))
            prefix_r[i][t + 1] = prefix_r[i][t] + ri
            prefix_r2[i][t + 1] = prefix_r2[i][t] + ri * ri

    trend_series: list[float] = [0.0] * n_periods
    lowvol_series: list[float] = [0.0] * n_periods

    for t in range(eff_min_obs, n_periods):
        win_start = max(0, t - lookback_days)
        win_len = float(t - win_start)
        row = dataset.return_matrix[t]

        # Rank strictly on [win_start, t) — zero lookahead into day t.
        mom_scores: list[tuple[float, int]] = []
        vol_scores: list[tuple[float, int]] = []
        for i in range(n_assets):
            cum_log = prefix_log[i][t] - prefix_log[i][win_start]
            mom_scores.append((cum_log, i))

            s1 = prefix_r[i][t] - prefix_r[i][win_start]
            s2 = prefix_r2[i][t] - prefix_r2[i][win_start]
            mean_i = s1 / win_len
            var_i = max(0.0, (s2 - win_len * mean_i * mean_i) / max(1.0, win_len - 1.0))
            vol_scores.append((var_i, i))

        # Deterministic ascending order with asset index tie-break.
        mom_scores.sort(key=lambda item: (item[0], item[1]))
        vol_scores.sort(key=lambda item: (item[0], item[1]))

        # Trend: dollar-neutral long top-k winners minus short bottom-k losers.
        long_mom = sum(float(row[idx]) for _, idx in mom_scores[-k_leg:]) * inv_k
        short_mom = sum(float(row[idx]) for _, idx in mom_scores[:k_leg]) * inv_k
        trend_series[t] = long_mom - short_mom

        # Low-Vol: dollar-neutral long bottom-k low-vol minus short top-k high-vol.
        long_lv = sum(float(row[idx]) for _, idx in vol_scores[:k_leg]) * inv_k
        short_lv = sum(float(row[idx]) for _, idx in vol_scores[-k_leg:]) * inv_k
        lowvol_series[t] = long_lv - short_lv

    return DatasetFactorSet(
        dataset_name=dataset_name,
        model_type="equity_style",
        factor_names=("MKT", "TREND", "LOWVOL"),
        factor_labels=("Market (EW)", "Trend (63d Top-Bot)", "Low-Vol (63d Low-High)"),
        factor_excess_returns=(
            tuple(mkt_series),
            tuple(trend_series),
            tuple(lowvol_series),
        ),
        dates=dataset.dates,
    )


def compute_suite_attribution(
    dataset: AlignedStockDataset,
    results: Sequence[BacktestResult],
    *,
    dataset_name: str = "dataset",
    nw_lag: int | None = None,
    trading_days: int = 252,
) -> tuple[DatasetFactorSet, list[FactorAttributionResult]]:
    """Compute multi-factor HAC attribution for every strategy in ``results``."""
    factor_set = build_dataset_factors(dataset, dataset_name=dataset_name)
    attributions = [
        fit_factor_attribution(
            res.net_returns,
            factor_set.factor_excess_returns,
            factor_names=factor_set.factor_names,
            factor_labels=factor_set.factor_labels,
            risk_free_returns=dataset.risk_free_returns,
            strategy_name=res.strategy_name,
            nw_lag=nw_lag,
            trading_days=trading_days,
        )
        for res in results
    ]
    return factor_set, attributions


def build_attribution_report_dict(
    factor_set: DatasetFactorSet,
    attributions: Sequence[FactorAttributionResult],
) -> dict[str, Any]:
    """Serialize a dataset's multi-factor attribution report to JSON-ready dict."""
    return {
        "dataset": factor_set.dataset_name,
        "model_type": factor_set.model_type,
        "factor_names": list(factor_set.factor_names),
        "factor_labels": list(factor_set.factor_labels),
        "n_periods": factor_set.n_periods,
        "nw_lag": attributions[0].nw_lag if attributions else 0,
        "note": (
            "Excess-return OLS with symmetrized Bartlett Newey-West HAC standard errors; "
            "annualized alpha + sum(beta_k * mean(f_k) * 252) equals arithmetic annualized "
            "excess return identically."
        ),
        "strategies": [attr.to_dict() for attr in attributions],
    }


def format_attribution_report(report: Mapping[str, Any]) -> str:
    """Format a compact terminal table for a multi-factor HAC attribution report."""
    ds_name = str(report.get("dataset", "?"))
    if report.get("skipped_reason"):
        return (
            f"--- Multi-Factor HAC Attribution ({ds_name}): "
            f"skipped ({report['skipped_reason']}) ---"
        )

    factor_names: list[str] = [str(f) for f in (report.get("factor_names") or [])]
    model_type = str(report.get("model_type", "unknown"))
    nw_lag = int(report.get("nw_lag", 0))
    n_periods = int(report.get("n_periods", 0))

    beta_headers = " ".join(f"{'b_' + nm:>7}" for nm in factor_names)
    lines: list[str] = [
        (
            f"--- Multi-Factor HAC Attribution ({ds_name} | model={model_type} | "
            f"factors={','.join(factor_names)} | n={n_periods}d | NW lag={nw_lag}) ---"
        ),
        (
            f"  {'Strategy':<28} {'Alpha/y':>8} {'t(HAC)':>7} {'p(HAC)':>7} "
            f"{'R2':>6} {'IR':>6} {beta_headers}"
        ),
        "  " + "-" * (69 + 8 * len(factor_names)),
    ]

    for row in report.get("strategies") or []:
        alpha_pct = float(row["annualized_alpha"]) * 100.0
        t_val = row.get("alpha_t_stat")
        t_str = f"{float(t_val):+7.2f}" if isinstance(t_val, (int, float)) else "  exact"
        p_val = float(row["alpha_p_value"])
        r2_val = float(row["r_squared"])
        ir_val = row.get("information_ratio")
        ir_str = f"{float(ir_val):+6.2f}" if isinstance(ir_val, (int, float)) else "   n/a"
        betas_str = " ".join(
            f"{float(exp['beta']):+7.2f}" for exp in (row.get("exposures") or [])
        )
        lines.append(
            f"  {row['strategy_name']!s:<28} {alpha_pct:+7.2f}% {t_str} "
            f"{p_val:7.3f} {r2_val:6.3f} {ir_str} {betas_str}"
        )
    return "\n".join(lines)
