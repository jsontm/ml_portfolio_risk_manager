# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting, transaction-cost accounting, institutional overlays, and multiple-testing-adjusted statistical inference.

**[Launch Interactive Backtest Explorer →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (20 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights, and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: Conformal Tail-Risk (DtACI) vs. Vol+DD Overlay
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 20 Strategies)
![Risk-Return Frontier Across All 20 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 15-Stock Multi-Regime Universe (`big`, 2015-07-14 → 2019-04-18, 949d, $N_{\text{eff}}=1.40$, MC Median `-40.77%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Log-Barrier FTRL (2023)** | Modern OPS | **+96.08%** | +19.58% | 21.71% | **0.93** | **0.96** | 30.76% | 0.51% | 0.198 | 0.318 | 0.018 |
| **ACI Conformal EG (DtACI)** | Conformal Risk | +56.33% | +12.60% | **13.80%** | **0.93** | **0.96** | **15.48%** | 1.97% | 0.643 | 0.718 | 0.028 |
| **AdaHedge Meta-Allocator** | Meta-Allocator | +83.31% | +17.46% | 21.58% | 0.85 | 0.94 | 30.73% | 0.85% | 0.358 | 0.453 | 0.020 |
| Simplex FTRL (Euclidean) | Simplex OCO | +71.19% | +15.34% | 19.46% | 0.83 | 0.94 | 22.70% | 0.31% | 0.160 | 0.318 | 0.022 |
| Exponentiated Gradient | Simplex OCO | +71.08% | +15.33% | 19.59% | 0.83 | 0.94 | 23.34% | 0.25% | 0.201 | 0.318 | 0.022 |
| Soft-Bayes (ALT 2017) | Modern OPS | +65.75% | +14.36% | 19.57% | 0.78 | 0.92 | 23.79% | 0.46% | 0.265 | 0.360 | 0.024 |
| **Equal-Weight (1/N)** | Baseline | +61.87% | +13.64% | 19.74% | 0.75 | 0.93 | 24.61% | 0.55% | — | — | 0.026 |
| **Turnover-Reg FTRL (L1-KL)** | Friction-Aware | +55.97% | +12.53% | 19.74% | 0.70 | 0.90 | 24.40% | **2.65%** | 0.169 | 0.318 | 0.028 |
| FTRL-Proximal (OPG) | FTRL Predictor | +50.21% | +11.41% | 19.76% | 0.65 | 0.88 | 24.44% | 5.03% | 0.021 | 0.098 | 0.034 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +13.87% | +3.51% | 11.97% | 0.35 | 0.71 | 15.65% | 1.41% | 0.039 | 0.148 | 0.086 |
| Damped ONS (Sherman-Morrison) | Modern OPS | +16.40% | +4.11% | 22.89% | 0.29 | 0.68 | 33.08% | 5.55% | 0.109 | 0.296 | 0.080 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -3.11% | -0.84% | 27.08% | 0.11 | 0.54 | 42.17% | 22.13% | 0.222 | 0.324 | 0.150 |
| Tsallis-INF Bandit (2021) | Bandit | -74.52% | -30.45% | 34.18% | -0.89 | 0.03 | 77.50% | 93.15% | 0.002 | 0.034 | 0.944 |

**Cross-Regime Takeaways:**
- **Bull Tech (`increasing`, 5 stocks, 999d, $N_{\text{eff}}=1.22$):** `aci_risk_eg` achieves the highest Sharpe (`1.30`, MaxDD `13.94%`, Vol `14.15%`) followed closely by fixed `risk_managed_eg` (`1.28`, Vol `15.03%` right on its 15% vol target, MaxDD `14.56%`) vs. `equal_weight` (`1.22`, MaxDD `23.39%`); `damped_ons` (`+167.49%`) and `log_barrier_ftrl` (`+165.34%`) lead regularized OPS growth.
- **Mixed / Bear Dispersion (`mixed`, 5 stocks, 949d, $N_{\text{eff}}=1.53$):** Fixed `risk_managed_eg` cuts MaxDD from `44.05%` to `18.11%` and outperforms Equal-Weight by `+11.77pp` (`-12.96%` vs. `-24.73%`), while `log_barrier_ftrl` (`-14.97%`) and `damped_ons` (`-17.09%`) lead un-overlayed OPS strategies.
- **Friction & Multiple-Testing Realism:** L1-KL turnover regularization (`turnover_reg_ftrl_opg`) cuts `ftrl_opg` daily turnover nearly in half (`2.65%/d` vs. `5.03%/d`) for `+5.76pp` higher net return on `big`, whereas single-arm daily switching bandits (`tsallis_inf_bandit`, `93.15%/d` turnover) demonstrate why switching-cost penalties are essential in daily equities. Honest HAC + FDR testing (`qBH`) also makes transparent that outperformance over Equal-Weight on a single 4-year equity sample does not clear a strict 5% FDR threshold.

## Implemented Algorithms

### Modern Online Portfolio Selection & Bandits (`src/model/modern_ops.py`)
- **`LogBarrierFTRLPortfolio`:** Optimistic Log-Barrier FTRL with exact analytical-bracket Newton simplex projection and data-dependent local-norm gradual-variation step sizes (Tsai, Lin & Li, NeurIPS 2023, Alg. 2).
- **`SoftBayesPortfolio`:** Linear-time $O(d)$ Soft-Bayes universal portfolio algorithm with multiplicative mixing (Orseau, Lattimore & Legg, ALT 2017).
- **`DampedOnlineNewtonPortfolio`:** Curvature-adaptive Online Newton Step (Hazan, Agarwal & Kale, 2007; damped curvature per Mhammedi & Rakhlin, COLT 2022) using $O(d^2)$ Sherman-Morrison inverse updates, exact closed-form interior Mahalanobis hyperplane projection, and tangent-space FISTA fallback.
- **`TsallisINFPortfolio`:** Best-of-both-worlds 1/2-Tsallis-INF multi-armed bandit with bounded clipped log-return losses, reduced-variance importance-weighted shifting (Zimmert & Seldin, JMLR 2021 §4), isolated RNG, and optional `min_hold_days` switching-cost ablation.
- **`AdaHedgeMetaPortfolio`:** Scale-free meta-allocator combining heterogeneous child `PortfolioStrategy` experts via AdaHedge's automatic mixability-gap learning rate $\eta_t = \ln(K) / \delta_{t-1}$ (de Rooij et al., JMLR 2014) with cost-aware net log-return expert scoring.

### Composable Risk & Friction Overlays (`src/model/overlays.py` & `src/model/portfolio_oco.py`)
- **`TurnoverRegularizedPortfolio`:** Exact 1D-bisection L1-L2 (`l1_l2`) and L1-KL (`l1_kl`) proximal no-trade-zone overlay around drifted portfolio weights.
- **`AdaptiveConformalRiskPortfolio`:** Volatility-normalized Dynamically-Tuned Adaptive Conformal Inference (DtACI, Gibbs & Candès, JMLR 2024) mixing multiple step-size experts via fixed-share exponential weights on pinball loss, calibrated on RiskMetrics EWMA-vol-normalized unscaled basket losses with strict finite-sample coverage safeguards ($W \ge \lceil 1/\alpha \rceil$).
- **`RiskManagedPortfolio`:** Single-asset concentration cap (`max_weight`), unscaled-basket realized volatility targeting into cash (`target_annual_vol`), and net-cost-synchronized drawdown circuit breaker with hysteresis recovery (`max_drawdown`, `recovery_drawdown`, `drawdown_scale`).

### Classical Online Learners, Simplex OCO & Bandits
- **Online Linear Learners (`src/model/follow_the_regularized_leader.py`):** Zero-initialized multi-feature `FollowTheRegularizedLeader` supporting `logistic`, `squared`, and `huber` losses across `FTRL_PROXIMAL` (McMahan et al., 2013), origin-centered `RDA` (Duchi et al., 2011), `XIAO_RDA` (Xiao, 2010), and `FOBOS`/`OPGD` (Duchi & Singer, 2009).
- **Simplex OCO (`src/model/portfolio_oco.py`):** Exact Euclidean & capped simplex projections (Duchi et al., 2008), `EqualWeightPortfolio`, true unregularized `FollowTheLeaderPortfolio` (`best_asset` & Cover 1984 `simplex` BCRP), `SimplexFTRLPortfolio` (`entropic` & `euclidean`), `ExponentiatedGradientPortfolio` (Helmbold et al., 1998), and strictly causal `OnlineFeatureExtractor` + `FTRLPredictorPortfolio`.
- **Epsilon-Greedy Bandit (`src/model/epsilon_greedy.py`):** Sutton & Barto Ch. 2.2 & 2.5 with isolated per-instance RNG, uniform tie-breaking, decay, and constant `step_size`.

## Data, Synthetic Stress Testing & Modern ETF Loader

- **Bundled Historical Caches (`src/data/JSON/`):** 16 equities intersected to exact trading calendars via `AlignedStockDataset.from_tickers(...)`, preferring `"5. adjusted close"` and flagging single-day anomalies exceeding 40%.
- **Multi-Column Adjusted CSV Loader (`AlignedStockDataset.from_adjusted_csv`):** Load modern adjusted-close panels with optional time-varying risk-free rate series (`daily_return`, `annual_pct`, or `price` conventions).
- **Offline Regime-Stress Generator (`src/data/synthetic.py`):** Deterministic 4-regime 660-day multi-asset synthetic stress benchmark (calm bull, vol shock, correlated bear + rising rates, rotating recovery) with time-varying risk-free rates for offline CI testing.
- **Optional Live Modern ETF Universe (`scripts/fetch_modern_etfs.py` & `modern_regimes`):** Zero-dependency CLI pulling 2019–present split-/dividend-adjusted ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) from Yahoo Finance's public `v8/finance/chart` JSON API (default, with optional `--source stooq`) + FRED 3-month Treasury (`DTB3`) yields into `src/data/CSV/modern_regimes_etfs.csv`. Whenever that CSV is present, `src.cli --dataset all`, `src.reporting.export_web_data`, and `src.reporting.plot_benchmarks` automatically include the 4th `modern_regimes` universe with time-varying FRED risk-free yields (`RF_PCT_ANN`) and `2020 COVID` / `2022 Rate Shock` / `2023-26 Cycle` zoom presets. GitHub Pages builds ([`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)) automatically fetch fresh data on every deploy and monthly (falling back gracefully if upstream is unavailable), and [`.github/workflows/refresh-modern-etfs.yml`](.github/workflows/refresh-modern-etfs.yml) supports manual snapshot PRs.
- **Alpha Vantage API Key:** Export `ALPHAVANTAGE_API_KEY` (recommended) or copy `src/config/API_KEY.json.example` to `src/config/API_KEY.json` (git-ignored).

## CLI Usage, Web Explorer & Regenerating Charts

Run all calendar-aligned benchmark datasets across all 20 strategies (`--suite all` default, or `--suite legacy` for the original 13):

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Run an honest multi-bps transaction-cost sweep without writing files:

```bash
python3 -m src.cli --dataset big --cost-sweep 0,10,25,50 --mc-trials 500 --no-write
```

Regenerate the static Matplotlib PNG charts in `docs/images/` (requires optional `matplotlib` via `pip install '.[viz]'`, supports `--datasets` filtering and automatic collision-avoiding labels):

```bash
python3 -m src.reporting.plot_benchmarks --input-dir src/data/output --output-dir docs/images
```

Regenerate the chunked `schema_version: 2` JSON bundle powering the interactive web explorer (`web/data/manifest.json`, lazy-loaded `ds_<id>.json` across `0/10/25/50` bps, and on-demand weekly `weights_<id>.json`, zero external dependencies):

```bash
python3 -m src.reporting.export_web_data
```

Preview the interactive web explorer locally with `python3 -m http.server -d web 8080`. It supports 6 views (`Return`, `Drawdown`, `63d Sharpe`, `Allocation`, `Risk-Return`, `Metrics`), honest `0/10/25/50 bps` switching, regime zoom presets, and `?embed=1&theme=dark|light` iframe embedding (`postMessage` auto-resize & live theme sync).

## Evaluation Metrics & Multiple-Testing Inference (`src/reporting/metrics.py`)

- Net & gross cumulative returns, CAGR, annualized volatility, excess-return Sharpe & Sortino (supporting scalar or daily time-varying risk-free rates), Max Drawdown, Calmar, historical 95% VaR & CVaR
- Drifted one-way daily & annualized turnover, transaction-cost drag, and regret vs. best single stock
- **Newey-West HAC** Bartlett-kernel paired $t$-test vs. Equal-Weight (`newey_west_paired_t_test`) alongside classic Student-$t$
- **Probabilistic Sharpe Ratio (PSR)** and correlation-adjusted **Deflated Sharpe Ratio (DSR)** using effective independent trials $N_{\text{eff}} = K^2 / \sum_{i,j} \rho_{ij}^2$ (Bailey & López de Prado, 2014; Lo, 2002 AR(1) correction)
- **Benjamini-Hochberg (BH)** and **Benjamini-Yekutieli (BY)** FDR $q$-values across candidate strategies (excluding Equal-Weight) and empirical Monte Carlo random-choice $p$-values

## Development & Verification

```bash
ruff check src tst scripts
mypy src tst scripts
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500 --no-write
```

## License

See [LICENSE](LICENSE).