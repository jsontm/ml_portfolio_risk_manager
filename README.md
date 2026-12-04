# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting, transaction-cost accounting, institutional overlays, and multiple-testing-adjusted statistical inference.

**[Launch Interactive Backtest Explorer →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (25 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights, and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: Conformal Tail-Risk (DtACI VaR/CVaR) vs. Vol+DD Overlay
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 25 Strategies)
![Risk-Return Frontier Across All 25 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 15-Stock Multi-Regime Universe (`big`, 2015-07-14 → 2019-04-18, 949d, $N_{\text{eff}}=1.31$, MC Median `-40.77%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Composite Cost LB-FTRL** | Friction-Aware | **+101.70%** | **+20.48%** | 21.66% | **0.97** | **0.97** | 30.05% | **0.09%** | 0.137 | 0.355 | 0.018 |
| Log-Barrier FTRL (2023) | Modern OPS | +96.08% | +19.58% | 21.71% | 0.93 | 0.97 | 30.76% | 0.51% | 0.198 | 0.355 | 0.018 |
| **ACI Conformal VaR EG (DtACI)** | Conformal Risk | +56.33% | +12.60% | 13.80% | 0.93 | 0.96 | **15.48%** | 1.97% | 0.643 | 0.735 | 0.028 |
| **Volumetric-Barrier FTRL (2025)** | Modern OPS | +79.21% | +16.76% | 19.91% | 0.88 | 0.96 | 24.77% | 0.22% | 0.222 | 0.355 | 0.020 |
| **Damped ONS (Dim-Scaled)** | Modern OPS | +77.99% | +16.54% | 19.63% | 0.88 | 0.96 | 22.61% | 0.20% | 0.205 | 0.355 | 0.020 |
| **ACI Conformal CVaR EG (Smooth)** | Conformal Risk | +49.21% | +11.21% | **13.48%** | 0.86 | 0.95 | 16.07% | 1.68% | 0.432 | 0.576 | 0.036 |
| AdaHedge Meta-Allocator | Meta-Allocator | +83.31% | +17.46% | 21.58% | 0.85 | 0.95 | 30.73% | 0.85% | 0.358 | 0.505 | 0.020 |
| **Fixed-Share AdaHedge (Def)** | Meta-Allocator | +66.49% | +14.50% | 17.71% | 0.85 | 0.95 | 22.55% | 1.23% | 0.885 | 0.885 | 0.024 |
| Log-Barrier ONS (LB-ONS) | Modern OPS | +70.95% | +15.30% | 19.55% | 0.83 | 0.95 | 23.35% | 0.28% | 0.192 | 0.355 | 0.022 |
| Exponentiated Gradient | Simplex OCO | +71.08% | +15.33% | 19.59% | 0.83 | 0.95 | 23.34% | 0.25% | 0.201 | 0.355 | 0.022 |
| Soft-Bayes (ALT 2017) | Modern OPS | +65.75% | +14.36% | 19.57% | 0.78 | 0.94 | 23.79% | 0.46% | 0.265 | 0.398 | 0.024 |
| **Equal-Weight (1/N)** | Baseline | +61.87% | +13.64% | 19.74% | 0.75 | 0.93 | 24.61% | 0.55% | — | — | 0.026 |
| **Turnover-Reg FTRL (L1-KL)** | Friction-Aware | +55.97% | +12.53% | 19.74% | 0.70 | 0.91 | 24.40% | 2.65% | 0.169 | 0.355 | 0.028 |
| **Tsallis-INF (Max-Coupled)** | Bandit | +88.92% | +18.40% | 33.11% | 0.67 | 0.89 | 36.69% | 4.43% | 0.589 | 0.735 | 0.018 |
| FTRL-Proximal (OPG) | FTRL Predictor | +50.21% | +11.41% | 19.76% | 0.65 | 0.90 | 24.44% | 5.03% | 0.021 | 0.165 | 0.034 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +13.87% | +3.51% | 11.97% | 0.35 | 0.74 | 15.65% | 1.41% | 0.039 | 0.234 | 0.086 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -3.11% | -0.84% | 27.08% | 0.11 | 0.58 | 42.17% | 22.13% | 0.222 | 0.355 | 0.150 |

**Cross-Regime Takeaways:**
- **Bull Tech (`increasing`, 5 stocks, 999d, $N_{\text{eff}}=1.19$):** `aci_risk_eg` achieves the highest Sharpe (`1.30`, MaxDD `13.94%`, Vol `14.15%`), while `aci_cvar_eg` cuts MaxDD further to `13.83%` at lower turnover (`2.09%/d` vs. `2.46%/d`); `composite_lb_ftrl` leads regularized OPS growth at **`+183.81%`** (Sharpe `1.23`, turnover `0.06%/d`) ahead of `log_barrier_ftrl` (`+165.34%`, `0.22%/d`) and `vb_ftrl` (`+157.68%`, `0.14%/d`).
- **Mixed / Bear Dispersion (`mixed`, 5 stocks, 949d, $N_{\text{eff}}=1.43$):** `risk_managed_eg` cuts MaxDD from `44.05%` to `18.11%` (`-12.96%` vs. Equal-Weight `-24.73%`), while `composite_lb_ftrl` (`-10.82%`, `0.17%/d` turn), `vb_ftrl` (`-11.87%`, `0.28%/d`), and dimension-scaled `damped_ons` (`-13.12%`, `0.33%/d`) lead un-overlayed OPS strategies.
- **v3 Algorithmic Gains & Multiple-Testing Realism:**
  - Exact **Maximal Coupling** on `tsallis_inf_bandit` collapses daily turnover **21×** (`93.15%/d → 4.43%/d` on `big`) while preserving exact marginals, flipping `big` net return from `-74.52%` to **`+88.92%`**.
  - **Dimension-scaled damping + Cholesky refresh** boosts `damped_ons` on `big` from `+16.40%` (SR `0.29`, `5.55%/d` turn) to **`+77.99%`** (SR `0.88`, `0.20%/d` turn, MaxDD `22.61%`), and **Composite Cost LB-FTRL** cuts turnover **5.7×** vs. `log_barrier_ftrl` (`0.09%/d` vs. `0.51%/d`) to achieve the #1 Sharpe (`0.97`, `+101.70%`).
  - **Fixed-Share AdaHedge** (`fixed_share_adahedge`) adds a defensive conformal expert with `share_alpha=0.015`, cutting `big` MaxDD from `30.73%` to **`22.55%`** at identical `0.85` Sharpe.
  - Honest HAC + FDR testing (`qBH`) continues to show that single-window equity outperformance over Equal-Weight does not clear a strict 5% FDR threshold.

## Implemented Algorithms

### Modern Online Portfolio Selection & Bandits (`src/model/modern_ops.py`)
- **`LogBarrierFTRLPortfolio`:** Optimistic Log-Barrier FTRL with exact analytical-bracket Newton simplex projection and data-dependent local-norm gradual-variation step sizes (Tsai, Lin & Li, NeurIPS 2023, Alg. 2).
- **`CompositeCostLBFTRLPortfolio`:** Exact composite transaction-cost-aware Optimistic Log-Barrier FTRL jointly solving $\arg\min_{w \in \Delta_d} \langle L_t, w \rangle - \sum_i c_i \log w_i + \lambda_{\text{tc}}\|w - w_t^{\text{drift}}\|_1$ in a single $O(d \log(1/\varepsilon))$ safeguarded 1D Newton solve with an $O(d)$ zero-trade fast path.
- **`VolumetricBarrierFTRLPortfolio`:** Volumetric-Barrier FTRL (VB-FTRL; Jézéquel, Ostrovskii & Gaillard, COLT 2022 / *Math. of Operations Research*, 2025) minimizing the second-order exp-concave log-wealth surrogate regularized by the Vaidya volumetric barrier $\frac{1}{2}\log\det(\mu\operatorname{diag}(w^{-2}) + \beta G_t)$ with exact leverage-score gradient, globally SPD analytical Hessian, dimension-invariant barrier scaling, and warm-started simplex Newton in $O(d^3)$ per step independent of $T$.
- **`SoftBayesPortfolio`:** Linear-time $O(d)$ Soft-Bayes universal portfolio algorithm with multiplicative mixing (Orseau, Lattimore & Legg, ALT 2017).
- **`DampedOnlineNewtonPortfolio`:** Curvature-adaptive Online Newton Step (Hazan, Agarwal & Kale, 2007; Mhammedi & Rakhlin, 2022) with dimension-scaled damping ($\lambda_{\text{eff}} = \lambda d$), $O(d^2)$ Sherman-Morrison inverse updates, periodic exact Cholesky inverse refreshes every 250 steps, and exact closed-form interior hyperplane projection with tangent-space FISTA fallback.
- **`LogBarrierONSPortfolio`:** Log-Barrier-Augmented Online Newton Step (LB-ONS) combining empirical gradient curvature $G_t$ with self-concordant log-barrier curvature $\lambda_{\text{LB}}\operatorname{diag}(w_i^{-2})$ via single-factorization Cholesky tangent Newton steps and interiority-preserving line search.
- **`TsallisINFPortfolio`:** Best-of-both-worlds 1/2-Tsallis-INF multi-armed bandit with bounded clipped log-return losses, reduced-variance importance-weighted shifting (Zimmert & Seldin, JMLR 2021 §4), exact **Maximal Coupling** (`coupling="maximal"`, minimizing daily switching probability to the exact Total Variation distance $\frac{1}{2}\|p_t - p_{t-1}\|_1$ while preserving exact marginals), isolated RNG, and optional `min_hold_days`.
- **`AdaHedgeMetaPortfolio`:** Scale-free meta-allocator combining heterogeneous child `PortfolioStrategy` experts via AdaHedge's mixability-gap learning rate $\eta_t = \ln(K) / \Delta_{t-1}$ (de Rooij et al., JMLR 2014) with cost-aware net log-return scoring and optional **Fixed-Share** dynamic-regret mixing (`share_alpha > 0`; Herbster & Warmuth, 1998) for fast regime-switch recovery.

### Composable Risk & Friction Overlays (`src/model/overlays.py` & `src/model/portfolio_oco.py`)
- **`TurnoverRegularizedPortfolio`:** Exact $O(d \log d)$ piecewise-linear breakpoint L1-L2 (`l1_l2`) and safeguarded Newton-bisection L1-KL (`l1_kl`) proximal no-trade-zone projections around drifted portfolio weights, with $O(d)$ zero-trade fast paths.
- **`AdaptiveConformalRiskPortfolio`:** Volatility-normalized Dynamically-Tuned Adaptive Conformal Inference (DtACI, Gibbs & Candès, JMLR 2024) calibrated on EWMA-vol-normalized unscaled basket losses with strict finite-sample coverage safeguards ($W \ge \lceil 1/\alpha \rceil$), supporting both Conformal VaR (`risk_measure="var"`) and coherent Conformal Expected Shortfall (`risk_measure="cvar"`) plus optional asymmetric re-entry smoothing (`reentry_smoothing`) for immediate crash deleveraging and smooth recovery.
- **`RiskManagedPortfolio`:** Single-asset concentration cap (`max_weight`), unscaled-basket realized volatility targeting into cash (`target_annual_vol`), and net-cost-synchronized drawdown circuit breaker with hysteresis recovery (`max_drawdown`, `recovery_drawdown`, `drawdown_scale`).

### Classical Online Learners, Simplex OCO & Bandits
- **Online Linear Learners (`src/model/follow_the_regularized_leader.py`):** Zero-initialized multi-feature `FollowTheRegularizedLeader` supporting `logistic`, `squared`, and `huber` losses across `FTRL_PROXIMAL` (McMahan et al., 2013), origin-centered `RDA` (Duchi et al., 2011), `XIAO_RDA` (Xiao, 2010), and `FOBOS`/`OPGD` (Duchi & Singer, 2009).
- **Simplex OCO (`src/model/portfolio_oco.py`):** Exact Euclidean & capped simplex projections (Duchi et al., 2008), `EqualWeightPortfolio`, true unregularized `FollowTheLeaderPortfolio` (`best_asset` & Cover 1984 `simplex` BCRP), `SimplexFTRLPortfolio` (`entropic` & `euclidean`), `ExponentiatedGradientPortfolio` (Helmbold et al., 1998), and strictly causal `OnlineFeatureExtractor` (7 core features + optional `include_cross_sectional=True` adding `rel_mean_long` and `inv_vol_rank`) + `FTRLPredictorPortfolio`.
- **Epsilon-Greedy Bandit (`src/model/epsilon_greedy.py`):** Sutton & Barto Ch. 2.2 & 2.5 with isolated per-instance RNG, uniform tie-breaking, decay, and constant `step_size`.

## Data, Synthetic Stress Testing & Modern ETF Loader

- **Bundled Historical Caches (`src/data/JSON/`):** 16 equities intersected to exact trading calendars via `AlignedStockDataset.from_tickers(...)`, preferring `"5. adjusted close"` and flagging single-day anomalies exceeding 40%.
- **Multi-Column Adjusted CSV Loader (`AlignedStockDataset.from_adjusted_csv`):** Load modern adjusted-close panels with optional time-varying risk-free rate series (`daily_return`, `annual_pct`, or `price` conventions).
- **Offline Regime-Stress Generator (`src/data/synthetic.py`):** Deterministic 4-regime 660-day multi-asset synthetic stress benchmark (calm bull, vol shock, correlated bear + rising rates, rotating recovery) with time-varying risk-free rates for offline CI testing.
- **Optional Live Modern ETF Universe (`scripts/fetch_modern_etfs.py` & `modern_regimes`):** Zero-dependency CLI pulling 2019–present split-/dividend-adjusted ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) from Yahoo Finance's public `v8/finance/chart` JSON API (default, with optional `--source stooq`) plus 3-month Treasury yields (`--rf-source auto|fred|yahoo`, probing FRED `DTB3` first and automatically falling back to Yahoo Finance `^IRX` 13-week T-bill yields if FRED times out) into `src/data/CSV/modern_regimes_etfs.csv`. Whenever that CSV is present, `src.cli --dataset all`, `src.reporting.export_web_data`, and `src.reporting.plot_benchmarks` automatically include the 4th `modern_regimes` universe with time-varying risk-free yields (`RF_PCT_ANN`) and `2020 COVID` / `2022 Rate Shock` / `2023-26 Cycle` zoom presets. GitHub Pages builds ([`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)) automatically fetch fresh data on every deploy and monthly (falling back gracefully if upstream is unavailable), and [`.github/workflows/refresh-modern-etfs.yml`](.github/workflows/refresh-modern-etfs.yml) supports manual snapshot PRs.
- **Alpha Vantage API Key:** Export `ALPHAVANTAGE_API_KEY` (recommended) or copy `src/config/API_KEY.json.example` to `src/config/API_KEY.json` (git-ignored).

## CLI Usage, Web Explorer & Regenerating Charts

Run all calendar-aligned benchmark datasets across all 25 strategies (`--suite all` default, or `--suite legacy` for the original 13):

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