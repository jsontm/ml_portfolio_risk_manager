"""Deterministic multi-regime synthetic stress benchmark generator for offline CI & testing.

Produces a 4-regime aligned multi-asset panel (calm bull -> correlation-1 volatility shock ->
high-rate choppy bear -> V-shaped recovery with dispersion) including realistic time-varying
risk-free daily yields. Uses Python stdlib only.
"""

from __future__ import annotations

import datetime as dt
import math
import random

from src.data.json_functions import AlignedStockDataset


def _business_dates(start: dt.date, count: int) -> tuple[str, ...]:
    dates: list[str] = []
    curr = start
    while len(dates) < count:
        if curr.weekday() < 5:
            dates.append(curr.isoformat())
        curr += dt.timedelta(days=1)
    return tuple(dates)


def generate_regime_stress_dataset(
    *,
    seed: int = 42,
    n_assets: int = 8,
    trading_days: int = 252,
) -> AlignedStockDataset:
    """Generate a deterministic 4-regime 660-day multi-asset stress benchmark.

    Assets ``0 .. n_assets - 2`` represent risky equities/sectors with heterogeneous drift
    and factor loadings; the final asset (``DEF_BOND``) acts as a lower-volatility defensive
    hedge during crashes and rate transitions.

    Regimes (660 trading days total):
      1. Days 1-200: Calm Bull (positive drift, low correlation, 1.0% annualized RF).
      2. Days 201-260: Crash / Vol Shock (3.5x vol spike, high correlation, 0.1% RF).
      3. Days 261-460: High-Rate Choppy Bear (flat/negative drift, elevated vol, 5.0% RF).
      4. Days 461-660: V-Shaped Recovery & Dispersion (strong rebound, 4.0% RF).
    """
    if n_assets < 2:
        raise ValueError(f"n_assets must be >= 2, got {n_assets!r}.")
    if trading_days < 1:
        raise ValueError(f"trading_days must be >= 1, got {trading_days!r}.")

    rng = random.Random(seed)
    tickers = tuple(
        [f"EQ_{idx + 1}" for idx in range(n_assets - 1)] + ["DEF_BOND"]
    )

    # (length, eq_mu_ann, eq_vol_ann, corr_loading, bond_mu_ann, bond_vol_ann, rf_ann)
    regimes: tuple[tuple[int, float, float, float, float, float, float], ...] = (
        (200, 0.16, 0.14, 0.45, 0.03, 0.06, 0.010),
        (60, -0.75, 0.48, 0.85, 0.12, 0.10, 0.001),
        (200, -0.10, 0.25, 0.65, -0.04, 0.11, 0.050),
        (200, 0.28, 0.18, 0.50, 0.04, 0.07, 0.040),
    )
    total_periods = sum(reg[0] for reg in regimes)
    price_dates = _business_dates(dt.date(2020, 1, 2), total_periods + 1)
    return_dates = price_dates[1:]

    # Cross-sectional alpha tilt across equity assets so dispersion exists across regimes.
    n_eq = n_assets - 1
    alpha_tilts = [
        -0.06 + (0.12 * float(i) / float(max(1, n_eq - 1))) for i in range(n_eq)
    ]

    prices_by_asset: list[list[float]] = [[100.0] for _ in range(n_assets)]
    returns_by_asset: list[list[float]] = [[] for _ in range(n_assets)]
    rf_daily_list: list[float] = []
    inv_td = 1.0 / float(trading_days)
    sqrt_inv_td = math.sqrt(inv_td)

    for length, eq_mu, eq_vol, corr, bond_mu, bond_vol, rf_ann in regimes:
        rf_day = (1.0 + rf_ann) ** inv_td - 1.0
        idio_weight = math.sqrt(max(0.0, 1.0 - corr * corr))

        for _ in range(length):
            mkt_shock = rng.gauss(0.0, 1.0)
            rf_daily_list.append(rf_day)

            for idx in range(n_eq):
                mu_day = (eq_mu + alpha_tilts[idx]) * inv_td
                sigma_day = eq_vol * sqrt_inv_td
                z = corr * mkt_shock + idio_weight * rng.gauss(0.0, 1.0)
                ret = max(-0.35, min(0.35, mu_day + sigma_day * z))
                returns_by_asset[idx].append(ret)
                prices_by_asset[idx].append(prices_by_asset[idx][-1] * (1.0 + ret))

            # Defensive bond / hedge asset negatively coupled during shock, mild otherwise.
            bond_z = -0.35 * mkt_shock + math.sqrt(1.0 - 0.35 * 0.35) * rng.gauss(0.0, 1.0)
            bond_ret = max(
                -0.15,
                min(0.15, bond_mu * inv_td + bond_vol * sqrt_inv_td * bond_z),
            )
            returns_by_asset[-1].append(bond_ret)
            prices_by_asset[-1].append(prices_by_asset[-1][-1] * (1.0 + bond_ret))

    aligned_prices = {
        ticker: tuple(prices_by_asset[idx]) for idx, ticker in enumerate(tickers)
    }
    aligned_returns = {
        ticker: tuple(returns_by_asset[idx]) for idx, ticker in enumerate(tickers)
    }
    return_matrix = tuple(
        tuple(returns_by_asset[idx][t] for idx in range(n_assets))
        for t in range(total_periods)
    )

    return AlignedStockDataset(
        tickers=tickers,
        price_dates=price_dates,
        dates=return_dates,
        prices=aligned_prices,
        returns=aligned_returns,
        return_matrix=return_matrix,
        anomalies=(),
        uses_adjusted_close={ticker: True for ticker in tickers},
        risk_free_returns=tuple(rf_daily_list),
    )
