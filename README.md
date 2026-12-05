# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), hierarchical risk-parity, multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting, institutional microstructure & capacity modeling, anytime-valid sequential inference (`Numeraire E-Processes` & `e-BH`), CSCV backtest-overfitting diagnostics (`PBO` & guarded `MinBTL`), and an interactive zero-build **Quant Lab** web explorer.

**[Launch Interactive Backtest Explorer & Quant Lab →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (28 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns, and time-varying risk-free cash yields are propagated causally into overlays/meta-allocators only after day-$t$ weight selection), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights, and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), anytime-valid **Numeraire Betting E-Processes** (`E-Val`) with arbitrary-dependence **Wang & Ramdas `e-BH`** (`q(eBH)`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), exact **Combinatorially Symmetric Cross-Validation (`CSCV PBO`)** & guarded **Minimum Backtest Length (`MinBTL`)**, and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: Conformal Tail-Risk (DtACI VaR/CVaR), Hierarchical Risk Parity & Vol+DD Overlay
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 28 Strategies)
![Risk-Return Frontier Across All 28 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 15-Stock Multi-Regime Universe (`big`, 2015-07-14 → 2019-04-18, 949d, $N_{\text{eff}}=1.28$, MC Median `-40.77%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | E-Val | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Composite Cost LB-FTRL** | Friction-Aware | **+101.70%** | **+20.48%** | 21.66% | **0.97** | **0.97** | 30.05% | **0.09%** | 0.137 | 0.400 | **1.25×** | 0.018 |
| Log-Barrier FTRL (2023) | Modern OPS | +96.08% | +19.58% | 21.71% | 0.93 | 0.97 | 30.76% | 0.51% | 0.198 | 0.400 | 1.21× | 0.018 |
| **ACI Conformal VaR EG (DtACI)** | Conformal Risk | +56.33% | +12.60% | 13.80% | 0.93 | 0.97 | **15.48%** | 1.97% | 0.643 | 0.755 | 0.97× | 0.028 |
| **Volumetric-Barrier FTRL (2025)** | Modern OPS | +79.21% | +16.76% | 19.91% | 0.88 | 0.96 | 24.77% | 0.22% | 0.222 | 0.400 | 1.11× | 0.020 |
| **Damped ONS (Dim-Scaled)** | Modern OPS | +77.99% | +16.54% | 19.63% | 0.88 | 0.96 | 22.61% | 0.20% | 0.205 | 0.400 | 1.10× | 0.020 |
| **ACI Conformal CVaR EG (Smooth)** | Conformal Risk | +49.21% | +11.21% | **13.48%** | 0.86 | 0.95 | 16.07% | 1.68% | 0.432 | 0.614 | 0.92× | 0.036 |
| **Multi-Scale Dynamic LB-FTRL** | Modern OPS | +79.86% | +16.87% | 20.94% | 0.85 | 0.95 | 28.35% | 0.24% | 0.338 | 0.537 | 1.11× | 0.020 |
| AdaHedge Meta-Allocator | Meta-Allocator | +83.31% | +17.46% | 21.58% | 0.85 | 0.96 | 30.73% | 0.85% | 0.358 | 0.537 | 1.13× | 0.020 |
| **Fixed-Share AdaHedge (Def)** | Meta-Allocator | +66.49% | +14.50% | 17.71% | 0.85 | 0.96 | 22.55% | 1.23% | 0.885 | 0.920 | 1.03× | 0.024 |
| **Online Schur Allocation (Ward)** | Risk Parity | +69.58% | +15.06% | 18.84% | **0.84** | 0.95 | **21.87%** | 0.42% | 0.533 | 0.720 | 1.05× | 0.022 |
| Log-Barrier ONS (LB-ONS) | Modern OPS | +70.95% | +15.30% | 19.55% | 0.83 | 0.95 | 23.35% | 0.28% | 0.192 | 0.400 | 1.06× | 0.022 |
| Exponentiated Gradient | Simplex OCO | +71.08% | +15.33% | 19.59% | 0.83 | 0.95 | 23.34% | 0.25% | 0.201 | 0.400 | 1.06× | 0.022 |
| **Online Risk Parity (Spinu ERC)** | Risk Parity | +63.00% | +13.85% | 18.91% | 0.78 | 0.94 | 23.43% | 0.32% | 0.987 | 0.987 | 1.01× | 0.026 |
| Soft-Bayes (ALT 2017) | Modern OPS | +65.75% | +14.36% | 19.57% | 0.78 | 0.94 | 23.79% | 0.46% | 0.265 | 0.447 | 1.02× | 0.024 |
| **Equal-Weight (1/N)** | Baseline | +61.87% | +13.64% | 19.74% | 0.75 | 0.93 | 24.61% | 0.55% | — | — | 1.00× | 0.026 |
| **Turnover-Reg FTRL (L1-KL)** | Friction-Aware | +55.97% | +12.53% | 19.74% | 0.70 | 0.91 | 24.40% | 2.65% | 0.169 | 0.400 | 0.96× | 0.028 |
| **Tsallis-INF (Max-Coupled)** | Bandit | +88.92% | +18.40% | 33.11% | 0.67 | 0.89 | 36.69% | 4.43% | 0.589 | 0.755 | 1.17× | 0.018 |
| FTRL-Proximal (OPG) | FTRL Predictor | +50.21% | +11.41% | 19.76% | 0.65 | 0.90 | 24.44% | 5.03% | 0.021 | 0.185 | 0.93× | 0.034 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +13.87% | +3.51% | 11.97% | 0.35 | 0.75 | 15.65% | 1.41% | 0.039 | 0.263 | 0.70× | 0.086 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -3.11% | -0.84% | 27.08% | 0.11 | 0.59 | 42.17% | 22.13% | 0.222 | 0.400 | 0.60× | 0.150 |

**Cross-Regime Takeaways (v5 Highlights):**
- **Hierarchical Correlation-Space Schur (`online_schur`):** On `big`, `online_schur` delivers **`+69.58%`** net return, Sharpe **`0.84`**, and the **lowest full-simplex MaxDD (`21.87%`)**—beating both `online_erc` (`+63.00%`, SR `0.78`, MaxDD `23.43%`) and `equal_weight` (`+61.87%`, SR `0.75`, MaxDD `24.61%`). Across `modern_regimes` (9 ETFs, 2019–present, 3M T-Bill RF), `online_schur` achieves **`+79.14%`** (SR `0.53`, Vol `9.77%`, MaxDD `20.04%`, `DR = 1.95×`, `0.22%/d` turnover), outperforming `online_erc` (`+72.13%`, SR `0.52`, MaxDD `20.33%`) while avoiding covariance-space $1/\sigma^2$ bond over-concentration. On `mixed`, `online_schur` (`-22.74%`, MaxDD `38.63%`) also beats both `online_erc` (`-24.46%`) and `equal_weight` (`-24.73%`).
- **Bull Tech (`increasing`, 5 stocks, 999d, $N_{\text{eff}}=1.17$):** `aci_risk_eg` leads Sharpe (`1.30`, MaxDD `13.94%`, Vol `14.15%`), `online_erc` (`+157.15%`, SR `1.27`, MaxDD `23.19%`) and `online_schur` (`+151.72%`, SR `1.24`, MaxDD `24.01%`) both outperform Equal-Weight (`+146.61%`, SR `1.22`), and `composite_lb_ftrl` leads regularized OPS growth at **`+183.81%`** (SR `1.23`, turnover `0.06%/d`).
- **Mixed / Bear Dispersion (`mixed`, 5 stocks, 949d, $N_{\text{eff}}=1.39$):** `dynamic_lb_ftrl` leads all regularized OPS models at **`-4.73%`** (positive Sharpe **`+0.08`**, `E-Val = 1.27×`, beating undiscounted `composite_lb_ftrl` `-10.82%` by `+6.09pp` and Equal-Weight `-24.73%` by `+20.00pp`), while `risk_managed_eg` caps MaxDD at `18.11%` (vs. Equal-Weight `44.05%`).
- **Modern Cross-Asset ETFs (`modern_regimes`, 9 ETFs, 2019–present, 3M T-Bill RF):** Causal risk-free yield propagation elevates `risk_managed_ftrl_entropic` (`+103.60%`, **#1 Sharpe `0.71`**, Vol `9.52%`, MaxDD `16.27%`) and `risk_managed_eg` (`+106.07%`, SR `0.70`, MaxDD `16.01%`); signed causal Euler Risk Budgets expose `equal_weight`'s dramatic hedge flip—`TLT` carries **`-2.3%`** and `IEF` **`-1.1%`** hedging risk contribution in `2020 COVID` (`DR = 1.68×`) before flipping to **`+3.4%` / `+2.0%`** positive risk contribution in `2022 Rate Shock`, while `online_erc` holds balanced `11.1%` Euler risk parity across all 9 ETFs (`DR = 2.05×`).
- **Overfitting & Capacity Realism (`CSCV PBO`, `MinBTL`, `E-Val`, Capacity Curves):** Exact $S=10$ CSCV (`252` splits) reports `PBO = 54.8%` (`r_s = +0.38`, `MinBTL(K) = 4.2y` vs. `3.8y` observed) on `big` at `10 bps`—dropping to `48.2%` (`r_s = +0.53`) at `50 bps` as friction-aware `composite_lb_ftrl` dominates—and `PBO = 87.9%` (`r_s = +0.01`, `MinBTL(K) = 8.0y` vs. `7.9y`) on `modern_regimes` where regime shifts shuffle winners. Under nonlinear square-root market impact sweeps (`0.1%` → `10% AUM/ADV`), low-turnover `composite_lb_ftrl` holds `0.95` SR (`0.33%` max participation) and `online_schur` holds `0.78` SR (`0.99%` max participation) while high-turnover `ftrl_opg` collapses to `-0.34` SR. Neither `qBH` nor arbitrary-dependence anytime-valid `q(eBH)` (`1.000`) falsely flags single-window alpha over Equal-Weight as significant (Ville's $\alpha=0.05$ requires $E_t \ge 20\times$).

## Implemented Algorithms

### Hierarchical Risk Geometry & Risk Parity (`src/model/hierarchical.py`, `src/model/risk_parity.py`)
- **`OnlineSchurPortfolio` (`online_schur`):** Strictly causal Correlation-Space Ward Hierarchical Schur-Complement Allocation (`gamma=0.5`, `space="corr"`, monthly `rebalance_every=21` on 63d-EWMA shrunk correlation) implementing pure-stdlib Lance–Williams Ward seriation (`ward_seriation_order`), bottom-up Schur-complement recursive bisection (`solve_schur_allocation`, $S_A = A - \gamma B D^{-1} B^\top$ with positive-diagonal conditioning guards), and $1/\sigma_i$ leaf rescaling that algebraically recovers exact ERC on diagonal covariances of any dimension while preventing cross-asset $1/\sigma^2$ bond collapse. Also exports `OnlineHRPPortfolio` (`gamma=0.0`) and `OnlineMDPPortfolio` (Choueifaty & Coignard 2008 Most Diversified Portfolio via exact simplex FISTA `solve_mdp`) as opt-in library/ablation classes.
- **`OnlineERCPortfolio` (`online_erc`) & `InverseVolatilityPortfolio` (`inv_vol`):** Exact Equal Risk Contribution (Spinu, 2013) solving $\min_{x>0}\frac{1}{2}x^\top \tilde{\Sigma}_a x - \frac{1}{d}\sum_i \log x_i$ via Cholesky-factored Armijo positive-orthant damped Newton (`solve_spinu_erc`, $<10^{-9}$ KKT accuracy) driven by strictly causal quarterly (63d half-life) annualized EWMA covariance with 25% Ledoit-Wolf diagonal shrinkage and bi-weekly rebalancing (`rebalance_every=10`).

### Modern Online Portfolio Selection & Bandits (`src/model/modern_ops.py`)
- **`MultiScaleDiscountedLBFTRLPortfolio` (`dynamic_lb_ftrl`):** Multi-horizon ensemble of horizon-normalized discounted `CompositeCostLBFTRLPortfolio` experts spanning calendar regime half-lives `(63d, 189d, 504d, ∞)` with linear effective-horizon L1 scaling ($\lambda_{\text{eff}} = \lambda_{\text{base}}\min(1, N_t^{(\gamma)}/N_{\text{ref}})$) aggregated via exact 1-exp-concave Fixed-Share Bayesian Wealth Aggregation (`aggregation="bayes"` default, optional `adahedge` with `delta_decay`).
- **`LogBarrierFTRLPortfolio`:** Optimistic Log-Barrier FTRL with exact analytical-bracket Newton simplex projection and data-dependent local-norm gradual-variation step sizes (Tsai, Lin & Li, NeurIPS 2023, Alg. 2).
- **`CompositeCostLBFTRLPortfolio`:** Exact composite transaction-cost-aware Optimistic Log-Barrier FTRL jointly solving $\arg\min_{w \in \Delta_d} \langle L_t, w \rangle - \sum_i c_i \log w_i + \lambda_{\text{tc}}\|w - w_t^{\text{drift}}\|_1$ in a single $O(d \log(1/\varepsilon))$ safeguarded 1D Newton solve with an $O(d)$ zero-trade fast path and optional exponential gradient discounting (`discount_gamma`).
- **`VolumetricBarrierFTRLPortfolio`:** Volumetric-Barrier FTRL (VB-FTRL; Jézéquel, Ostrovskii & Gaillard, COLT 2022 / *Math. of Operations Research*, 2025) minimizing the second-order exp-concave log-wealth surrogate regularized by the Vaidya volumetric barrier $\frac{1}{2}\log\det(\mu\operatorname{diag}(w^{-2}) + \beta G_t)$ with exact leverage-score gradient, globally SPD analytical Hessian, dimension-invariant barrier scaling, and warm-started simplex Newton in $O(d^3)$ per step independent of $T$.
- **`SoftBayesPortfolio`:** Linear-time $O(d)$ Soft-Bayes universal portfolio algorithm with multiplicative mixing (Orseau, Lattimore & Legg, ALT 2017).
- **`DampedOnlineNewtonPortfolio`:** Curvature-adaptive Online Newton Step (Hazan, Agarwal & Kale, 2007; Mhammedi & Rakhlin, 2022) with dimension-scaled damping ($\lambda_{\text{eff}} = \lambda d$), $O(d^2)$ Sherman-Morrison inverse updates, periodic exact Cholesky inverse refreshes every 250 steps, and exact closed-form interior hyperplane projection with tangent-space FISTA fallback.
- **`LogBarrierONSPortfolio`:** Log-Barrier-Augmented Online Newton Step (LB-ONS) combining empirical gradient curvature $G_t$ with self-concordant log-barrier curvature $\lambda_{\text{LB}}\operatorname{diag}(w_i^{-2})$ via single-factorization Cholesky tangent Newton steps and interiority-preserving line search.
- **`TsallisINFPortfolio`:** Best-of-both-worlds 1/2-Tsallis-INF multi-armed bandit with bounded clipped log-return losses, reduced-variance importance-weighted shifting (Zimmert & Seldin, JMLR 2021 §4), exact **Maximal Coupling** (`coupling="maximal"`), isolated RNG, and optional `min_hold_days`.
- **`AdaHedgeMetaPortfolio`:** Scale-free meta-allocator combining heterogeneous child `PortfolioStrategy` experts via AdaHedge's mixability-gap learning rate $\eta_t = \ln(K) / \Delta_{t-1}$ (de Rooij et al., JMLR 2014) with cost-aware net log-return scoring, causal risk-free cash yield propagation, optional `delta_decay`, and **Fixed-Share** dynamic-regret mixing (`share_alpha > 0`; Herbster & Warmuth, 1998).

### Composable Risk & Friction Overlays (`src/model/overlays.py` & `src/model/portfolio_oco.py`)
- **`TurnoverRegularizedPortfolio`:** Exact $O(d \log d)$ piecewise-linear breakpoint L1-L2 (`l1_l2`) and safeguarded Newton-bisection L1-KL (`l1_kl`) proximal no-trade-zone projections around drifted portfolio weights, with $O(d)$ zero-trade fast paths.
- **`AdaptiveConformalRiskPortfolio`:** Volatility-normalized Dynamically-Tuned Adaptive Conformal Inference (DtACI, Gibbs & Candès, JMLR 2024) calibrated on EWMA-vol-normalized unscaled basket losses with strict finite-sample coverage safeguards ($W \ge \lceil 1/\alpha \rceil$), supporting both Conformal VaR (`risk_measure="var"`) and coherent Conformal Expected Shortfall (`risk_measure="cvar"`), asymmetric re-entry smoothing (`reentry_smoothing`), and causal risk-free cash yield synchronization.
- **`RiskManagedPortfolio`:** Single-asset concentration cap (`max_weight`), unscaled-basket realized volatility targeting into cash (`target_annual_vol`), and net-cost + risk-free-yield synchronized drawdown circuit breaker with hysteresis recovery (`max_drawdown`, `recovery_drawdown`, `drawdown_scale`).

### Classical Online Learners, Simplex OCO & Bandits
- **Online Linear Learners (`src/model/follow_the_regularized_leader.py`):** Zero-initialized multi-feature `FollowTheRegularizedLeader` supporting `logistic`, `squared`, and `huber` losses across `FTRL_PROXIMAL` (McMahan et al., 2013), origin-centered `RDA` (Duchi et al., 2011), `XIAO_RDA` (Xiao, 2010), and `FOBOS`/`OPGD` (Duchi & Singer, 2009).
- **Simplex OCO (`src/model/portfolio_oco.py`):** Exact Euclidean & capped simplex projections (Duchi et al., 2008), `EqualWeightPortfolio`, true unregularized `FollowTheLeaderPortfolio` (`best_asset` & Cover 1984 `simplex` BCRP), `SimplexFTRLPortfolio` (`entropic` & `euclidean`), `ExponentiatedGradientPortfolio` (Helmbold et al., 1998), and strictly causal `OnlineFeatureExtractor` (7 core features + optional `include_cross_sectional=True` adding `rel_mean_long` and `inv_vol_rank`) + `FTRLPredictorPortfolio`.
- **Epsilon-Greedy Bandit (`src/model/epsilon_greedy.py`):** Sutton & Barto Ch. 2.2 & 2.5 with isolated per-instance RNG, uniform tie-breaking, decay, and constant `step_size`.

## Data, Synthetic Stress Testing & Institutional Microstructure

- **Bundled Historical Caches (`src/data/JSON/`):** 16 equities intersected to exact trading calendars via `AlignedStockDataset.from_tickers(...)`, preferring `"5. adjusted close"` and flagging single-day anomalies exceeding 40%.
- **Multi-Column Adjusted CSV Loader (`AlignedStockDataset.from_adjusted_csv`):** Load modern adjusted-close panels with optional time-varying risk-free rate series (`daily_return`, `annual_pct`, or `price` conventions) plus opt-in `AlignedStockDataset.with_cash_asset(ticker="TBILL_3M")` ablation helper.
- **Causal Risk-Free Yield Propagation & Microstructure Friction (`src/reporting/metrics.py`):**
  - `run_portfolio_backtest` causally forwards realized `rf_t` via `set_cash_daily_return(rf_t)` strictly *after* `select_weights()` and *before* `strategy.update(row)` so cash-holding overlays and meta-allocators stay aligned with actual T-bill returns without lookahead.
  - `CostModel(linear_bps, half_spread_vol_mult, impact_vol_mult, aum_to_adv, adv_ratios_by_ticker, vol_span)` models linear commission + volatility-scaled half-spread + square-root market impact $\sigma_{t,i}\sqrt{\rho_i}|\Delta w_{t,i}|^{3/2}$ using strictly causal pre-trade EWMA volatility, alongside configurable `execution_lag >= 0` with deterministic Day-0 prior hold.
- **Offline Regime-Stress Generator (`src/data/synthetic.py`):** Deterministic 4-regime 660-day multi-asset synthetic stress benchmark (calm bull, vol shock, correlated bear + rising rates, rotating recovery) with time-varying risk-free rates for offline CI testing.
- **Optional Live ETF Universes (`scripts/fetch_modern_etfs.py`):** Zero-dependency CLI pulling 2019–present split-/dividend-adjusted ETFs from Yahoo Finance's public `v8/finance/chart` JSON API (default, with optional `--source stooq`) plus 3-month Treasury yields (`--rf-source auto|fred|yahoo`, probing FRED `DTB3` then falling back to Yahoo `^IRX`):
  - `--universe core_9` (default): 9 cross-asset ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) → `src/data/CSV/modern_regimes_etfs.csv` (automatically picked up by `src.cli --dataset all`, `export_web_data`, `plot_benchmarks`, and GitHub Pages builds in [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)).
  - `--universe sector_11` (11 SPDR S&P sectors) and `--universe global_macro_15` (15 global equity/duration/credit/commodity/FX ETFs) write to non-colliding `src/data/CSV/research_<universe>_etfs.csv` paths and warn automatically if any bottleneck ticker clips `common_dates[0]` by more than 14 days past `--start-date`.
- **Alpha Vantage API Key:** Export `ALPHAVANTAGE_API_KEY` (recommended) or copy `src/config/API_KEY.json.example` to `src/config/API_KEY.json` (git-ignored).

## CLI Usage, Overfitting/Capacity Audits, Web Explorer & Charts

Run all calendar-aligned benchmark datasets across all 28 strategies (`--suite all` default, or `--suite legacy` for the original 13):

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Run an honest multi-bps transaction-cost sweep, **CSCV PBO & guarded MinBTL overfitting audit** (`--pbo-report`), and **nonlinear AUM/ADV microstructure capacity curve** (`--capacity-report`) without writing files:

```bash
python3 -m src.cli --dataset big --cost-bps 10 --pbo-report --capacity-report --no-write
python3 -m src.cli --dataset big --cost-sweep 0,10,25,50 --mc-trials 500 --no-write
```

Run an institutional microstructure & execution-lag ablation (volatility-scaled half-spread, square-root impact at 2% AUM/ADV participation, 1-day execution lag, and optional tradable `TBILL_3M` cash asset on `modern_regimes`):

```bash
python3 -m src.cli --dataset big --cost-bps 5 --spread-vol-mult 0.25 --impact-vol-mult 0.5 --aum-to-adv 0.02 --execution-lag 1 --mc-trials 200 --no-write
```

Fetch optional research ETF universes (`core_9`, `sector_11`, `global_macro_15`):

```bash
python3 scripts/fetch_modern_etfs.py --universe core_9
python3 scripts/fetch_modern_etfs.py --universe sector_11 --start-date 2019-01-01
```

Regenerate the static Matplotlib PNG charts in `docs/images/` (requires optional `matplotlib` via `pip install '.[viz]'`, supports `--datasets` filtering and automatic collision-avoiding labels):

```bash
python3 -m src.reporting.plot_benchmarks --input-dir src/data/output --output-dir docs/images
```

Regenerate the lossless delta-compressed `schema_version: 3` JSON bundle powering the interactive web explorer (`web/data/manifest.json`, integer delta-bps `ds_<id>.json` with `rf_ann_bps_delta` browser excess-Sharpe parity, and on-demand `weights_<id>.json` with per-regime signed causal Euler risk budgets, zero external dependencies, verified against strict CI byte budgets):

```bash
python3 -m src.reporting.export_web_data
```

Preview the zero-build ES-module interactive web explorer (`web/app.js` + `web/js/{math,charts,quant_lab}.js`) locally with `python3 -m http.server -d web 8080`. It supports **7 views**, **sanitized shareable URL deep-links** (with an iframe-safe **`Share`** button that strips `embed=1`), and **`?embed=1&theme=dark|light`** responsive hosting:
1. **`Return`** — toggles between **`Cumulative Wealth`** and log-scale **`Alpha E-Process (W / W_EW)`** with Ville $\alpha=0.05$ ($E=20\times$) and $\alpha=0.01$ ($E=100\times$) thresholds
2. **`Drawdown`** — underwater drawdown curves with Conformal Risk shading & `-15%` DD brake
3. **`63d Sharpe`** — rolling 63-day annualized excess-return Sharpe ratios (using causal `rf_ann_bps_delta` when available)
4. **`Allocation`** — toggles between weekly stacked **`Weights Timeline`** (Top-6 + Other + Cash) and signed causal 63d-EWMA **`Risk Budget (Euler)`** comparing Capital Weight % vs. signed Euler Risk Contribution % across regimes (preserving negative hedging contributions such as `TLT` in `2020 COVID`, with Diversification Ratio & 100%-cash zero-variance guard)
5. **`Risk-Return`** — interactive volatility vs. CAGR bubble frontier with DSR & `E-Val / q(eBH)` tooltips
6. **`Metrics`** — sortable 14-column table including `E-Val` with `q(eBH)` badges/tooltips (scrollable sticky-header capped in `?embed=1` mode)
7. **`Quant Lab`** — three live client-side research workbenches:
   - **`Blend`** — interactive 2–4 strategy composer with auto-normalized sliders and Daily Rebal vs. Buy & Hold synthesis
   - **`Stress Fan`** — Stationary Block-Bootstrap Stress Fan (Politis & Romano 1994, 200 paired geometric-block paths with `P(Beat EW)` and `P(MaxDD > 20%)` readouts)
   - **`Corr & PBO`** — live **Ward-Clustered Strategy Correlation Matrix** (`Preset` in-cell numbers & `All 28` crosshair overview) paired with exact **$S=10$ (`252` splits) CSCV PBO Logit Histogram** (`All Non-Bench`, `Active Preset`, or `Fully-Invested OPS` scope, guarded `MinBTL`, `≥200d` window guard, and stateful online-learner caveat)

## Evaluation Metrics, Overfitting Audits & Anytime-Valid Inference (`src/reporting/`)

- **Performance & Friction (`metrics.py`):** Net & gross cumulative returns, CAGR, annualized volatility, excess-return Sharpe & Sortino (scalar or daily time-varying RF), Max Drawdown, Calmar, historical 95% VaR & CVaR, drifted one-way turnover, transaction-cost drag, and regret vs. best single asset
- **Backtest Overfitting (`overfitting.py`):** Exact $O(S)$ mean-shifted sufficient-statistic **CSCV PBO** (Bailey, Borwein, López de Prado & Zhu, 2017) with tie-averaged IS winners, symmetric $(K+1)$ mid-rank logits, zero-centered histogram bins, `min_obs >= 200` guard, and guarded **Minimum Backtest Length (`MinBTL`)** with Bailey non-normal + Lo AR(1) variance inflation
- **Microstructure Capacity (`capacity.py`):** Nonlinear `CostModel` sweep across AUM/ADV participation grids and execution lags (`0d`/`1d`) with `> 10%` single-day participation warnings and breakeven AUM/ADV thresholds
- **Anytime-Valid Numeraire E-Processes & `e-BH` (`evalues.py`):** Exact nonnegative test supermartingale on relative excess returns $Y_s = (1+r_s^{\text{strat}})/(1+r_s^{\text{EW}}) - 1 > -1$ under $H_0^{\text{num}}$, Wang & Ramdas arbitrary-dependence `e-BH` FDR $q$-values, plus secondary 5-day block conditional-symmetry diagnostic
- **Classical Multiple Testing (`metrics.py`):** Newey-West HAC Bartlett-kernel paired $t$-test vs. Equal-Weight, BH / BY FDR $q$-values, correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}} = K^2 / \sum_{i,j} \rho_{ij}^2$), and empirical Monte Carlo random-choice $p$-values

## Development & Verification

```bash
ruff check src tst scripts
mypy src tst scripts
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500 --no-write
```

## License

See [LICENSE](LICENSE).