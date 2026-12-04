# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), risk-parity, multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting, institutional microstructure modeling, anytime-valid sequential inference (`Numeraire E-Processes` & `e-BH`), and an interactive zero-build **Quant Lab** web explorer.

**[Launch Interactive Backtest Explorer & Quant Lab →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (27 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns, and time-varying risk-free cash yields are propagated causally into overlays/meta-allocators only after day-$t$ weight selection), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights, and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), anytime-valid **Numeraire Betting E-Processes** (`E-Val`) with arbitrary-dependence **Wang & Ramdas `e-BH`** (`q(eBH)`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: Conformal Tail-Risk (DtACI VaR/CVaR), Risk Parity & Vol+DD Overlay
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 27 Strategies)
![Risk-Return Frontier Across All 27 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 15-Stock Multi-Regime Universe (`big`, 2015-07-14 → 2019-04-18, 949d, $N_{\text{eff}}=1.29$, MC Median `-40.77%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | E-Val | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Composite Cost LB-FTRL** | Friction-Aware | **+101.70%** | **+20.48%** | 21.66% | **0.97** | **0.97** | 30.05% | **0.09%** | 0.137 | 0.385 | **1.25×** | 0.018 |
| Log-Barrier FTRL (2023) | Modern OPS | +96.08% | +19.58% | 21.71% | 0.93 | 0.97 | 30.76% | 0.51% | 0.198 | 0.385 | 1.21× | 0.018 |
| **ACI Conformal VaR EG (DtACI)** | Conformal Risk | +56.33% | +12.60% | 13.80% | 0.93 | 0.97 | **15.48%** | 1.97% | 0.643 | 0.760 | 0.97× | 0.028 |
| **Volumetric-Barrier FTRL (2025)** | Modern OPS | +79.21% | +16.76% | 19.91% | 0.88 | 0.96 | 24.77% | 0.22% | 0.222 | 0.385 | 1.11× | 0.020 |
| **Damped ONS (Dim-Scaled)** | Modern OPS | +77.99% | +16.54% | 19.63% | 0.88 | 0.96 | 22.61% | 0.20% | 0.205 | 0.385 | 1.10× | 0.020 |
| **ACI Conformal CVaR EG (Smooth)** | Conformal Risk | +49.21% | +11.21% | **13.48%** | 0.86 | 0.95 | 16.07% | 1.68% | 0.432 | 0.591 | 0.92× | 0.036 |
| **Multi-Scale Dynamic LB-FTRL** | Modern OPS | +79.86% | +16.87% | 20.94% | 0.85 | 0.95 | 28.35% | 0.24% | 0.338 | 0.517 | 1.11× | 0.020 |
| AdaHedge Meta-Allocator | Meta-Allocator | +83.31% | +17.46% | 21.58% | 0.85 | 0.96 | 30.73% | 0.85% | 0.358 | 0.517 | 1.13× | 0.020 |
| **Fixed-Share AdaHedge (Def)** | Meta-Allocator | +66.49% | +14.50% | 17.71% | 0.85 | 0.95 | 22.55% | 1.23% | 0.885 | 0.921 | 1.03× | 0.024 |
| Log-Barrier ONS (LB-ONS) | Modern OPS | +70.95% | +15.30% | 19.55% | 0.83 | 0.95 | 23.35% | 0.28% | 0.192 | 0.385 | 1.06× | 0.022 |
| Exponentiated Gradient | Simplex OCO | +71.08% | +15.33% | 19.59% | 0.83 | 0.95 | 23.34% | 0.25% | 0.201 | 0.385 | 1.06× | 0.022 |
| **Online Risk Parity (Spinu ERC)** | Risk Parity | +63.00% | +13.85% | 18.91% | 0.78 | 0.94 | 23.43% | 0.32% | 0.987 | 0.987 | 1.01× | 0.026 |
| Soft-Bayes (ALT 2017) | Modern OPS | +65.75% | +14.36% | 19.57% | 0.78 | 0.94 | 23.79% | 0.46% | 0.265 | 0.431 | 1.02× | 0.024 |
| **Equal-Weight (1/N)** | Baseline | +61.87% | +13.64% | 19.74% | 0.75 | 0.93 | 24.61% | 0.55% | — | — | 1.00× | 0.026 |
| **Turnover-Reg FTRL (L1-KL)** | Friction-Aware | +55.97% | +12.53% | 19.74% | 0.70 | 0.91 | 24.40% | 2.65% | 0.169 | 0.385 | 0.96× | 0.028 |
| **Tsallis-INF (Max-Coupled)** | Bandit | +88.92% | +18.40% | 33.11% | 0.67 | 0.89 | 36.69% | 4.43% | 0.589 | 0.760 | 1.17× | 0.018 |
| FTRL-Proximal (OPG) | FTRL Predictor | +50.21% | +11.41% | 19.76% | 0.65 | 0.90 | 24.44% | 5.03% | 0.021 | 0.179 | 0.93× | 0.034 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +13.87% | +3.51% | 11.97% | 0.35 | 0.75 | 15.65% | 1.41% | 0.039 | 0.253 | 0.70× | 0.086 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -3.11% | -0.84% | 27.08% | 0.11 | 0.59 | 42.17% | 22.13% | 0.222 | 0.385 | 0.60× | 0.150 |

**Cross-Regime Takeaways (v4 Highlights):**
- **Bull Tech (`increasing`, 5 stocks, 999d, $N_{\text{eff}}=1.18$):** `aci_risk_eg` leads Sharpe (`1.30`, MaxDD `13.94%`, Vol `14.15%`), `online_erc` outperforms Equal-Weight across every dimension (`+157.15%`, Sharpe **`1.27`** vs. `1.22`, Vol `20.40%`, MaxDD `23.19%`, turnover `0.22%/d`), and `composite_lb_ftrl` leads regularized OPS growth at **`+183.81%`** (Sharpe `1.23`, turnover `0.06%/d`).
- **Mixed / Bear Dispersion (`mixed`, 5 stocks, 949d, $N_{\text{eff}}=1.41$):** `dynamic_lb_ftrl` (Multi-Scale Horizon-Normalized Discounted LB-FTRL) leads all regularized OPS models at **`-4.73%`** (positive Sharpe **`+0.08`**, `E-Val = 1.27×`, beating undiscounted `composite_lb_ftrl` `-10.82%` by `+6.09pp` and Equal-Weight `-24.73%` by `+20.00pp`), while `risk_managed_eg` caps MaxDD at `18.11%` (vs. Equal-Weight `44.05%`).
- **Modern Cross-Asset ETFs (`modern_regimes`, 9 ETFs, 2019–present, time-varying 3M T-Bill RF):** Causal risk-free yield propagation into overlays elevates `risk_managed_ftrl_entropic` (`+103.60%`, **#1 Sharpe `0.71`**, Vol `9.52%`, MaxDD `16.27%`) and `risk_managed_eg` (`+106.07%`, Sharpe `0.70`, MaxDD `16.01%`) to the top of the Sharpe table; `online_erc` achieves the lowest full-simplex volatility (`8.81%`, MaxDD `20.33%`, turnover `0.17%/d`); and `dynamic_lb_ftrl` improves Sharpe (`0.55` vs. `0.52`), cuts Vol (`13.47%` vs. `15.81%`), and reduces MaxDD (`25.38%` vs. `27.72%`) over undiscounted `composite_lb_ftrl` at `0.11%/d` turnover.
- **Anytime-Valid Statistical Realism (`E-Val` & `q(eBH)`):** Across all four universes, neither `qBH` nor arbitrary-dependence anytime-valid `q(eBH)` (`1.000`) falsely flags single-window outperformance over Equal-Weight as significant (Ville's $\alpha=0.05$ bar requires $E_t \ge 20\times$), reinforcing honest out-of-sample evaluation.

## Implemented Algorithms

### Modern Online Portfolio Selection, Risk Parity & Bandits (`src/model/modern_ops.py`, `src/model/risk_parity.py`)
- **`MultiScaleDiscountedLBFTRLPortfolio` (`dynamic_lb_ftrl`):** Multi-horizon ensemble of horizon-normalized discounted `CompositeCostLBFTRLPortfolio` experts spanning calendar regime half-lives `(63d, 189d, 504d, ∞)` with linear effective-horizon L1 scaling ($\lambda_{\text{eff}} = \lambda_{\text{base}}\min(1, N_t^{(\gamma)}/N_{\text{ref}})$ so fast experts stay active outside the no-trade band) aggregated via exact 1-exp-concave Fixed-Share Bayesian Wealth Aggregation (`aggregation="bayes"` default, optional `adahedge` with `delta_decay`).
- **`OnlineERCPortfolio` (`online_erc`) & `InverseVolatilityPortfolio` (`inv_vol`):** Exact Equal Risk Contribution (Spinu, 2013) solving the strictly convex self-concordant program $\min_{x>0}\frac{1}{2}x^\top \tilde{\Sigma}_a x - \frac{1}{d}\sum_i \log x_i$ via Cholesky-factored Armijo positive-orthant damped Newton (`solve_spinu_erc`, $<10^{-9}$ KKT accuracy), driven by strictly causal quarterly (63d half-life) annualized EWMA covariance with 25% Ledoit-Wolf diagonal shrinkage and bi-weekly rebalancing (`rebalance_every=10`). `InverseVolatilityPortfolio` ships as an opt-in library/ablation class.
- **`LogBarrierFTRLPortfolio`:** Optimistic Log-Barrier FTRL with exact analytical-bracket Newton simplex projection and data-dependent local-norm gradual-variation step sizes (Tsai, Lin & Li, NeurIPS 2023, Alg. 2).
- **`CompositeCostLBFTRLPortfolio`:** Exact composite transaction-cost-aware Optimistic Log-Barrier FTRL jointly solving $\arg\min_{w \in \Delta_d} \langle L_t, w \rangle - \sum_i c_i \log w_i + \lambda_{\text{tc}}\|w - w_t^{\text{drift}}\|_1$ in a single $O(d \log(1/\varepsilon))$ safeguarded 1D Newton solve with an $O(d)$ zero-trade fast path and optional exponential gradient discounting (`discount_gamma`).
- **`VolumetricBarrierFTRLPortfolio`:** Volumetric-Barrier FTRL (VB-FTRL; Jézéquel, Ostrovskii & Gaillard, COLT 2022 / *Math. of Operations Research*, 2025) minimizing the second-order exp-concave log-wealth surrogate regularized by the Vaidya volumetric barrier $\frac{1}{2}\log\det(\mu\operatorname{diag}(w^{-2}) + \beta G_t)$ with exact leverage-score gradient, globally SPD analytical Hessian, dimension-invariant barrier scaling, and warm-started simplex Newton in $O(d^3)$ per step independent of $T$.
- **`SoftBayesPortfolio`:** Linear-time $O(d)$ Soft-Bayes universal portfolio algorithm with multiplicative mixing (Orseau, Lattimore & Legg, ALT 2017).
- **`DampedOnlineNewtonPortfolio`:** Curvature-adaptive Online Newton Step (Hazan, Agarwal & Kale, 2007; Mhammedi & Rakhlin, 2022) with dimension-scaled damping ($\lambda_{\text{eff}} = \lambda d$), $O(d^2)$ Sherman-Morrison inverse updates, periodic exact Cholesky inverse refreshes every 250 steps, and exact closed-form interior hyperplane projection with tangent-space FISTA fallback.
- **`LogBarrierONSPortfolio`:** Log-Barrier-Augmented Online Newton Step (LB-ONS) combining empirical gradient curvature $G_t$ with self-concordant log-barrier curvature $\lambda_{\text{LB}}\operatorname{diag}(w_i^{-2})$ via single-factorization Cholesky tangent Newton steps and interiority-preserving line search.
- **`TsallisINFPortfolio`:** Best-of-both-worlds 1/2-Tsallis-INF multi-armed bandit with bounded clipped log-return losses, reduced-variance importance-weighted shifting (Zimmert & Seldin, JMLR 2021 §4), exact **Maximal Coupling** (`coupling="maximal"`, minimizing daily switching probability to the exact Total Variation distance $\frac{1}{2}\|p_t - p_{t-1}\|_1$ while preserving exact marginals), isolated RNG, and optional `min_hold_days`.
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
- **Optional Live Modern ETF Universe (`scripts/fetch_modern_etfs.py` & `modern_regimes`):** Zero-dependency CLI pulling 2019–present split-/dividend-adjusted ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) from Yahoo Finance's public `v8/finance/chart` JSON API (default, with optional `--source stooq`) plus 3-month Treasury yields (`--rf-source auto|fred|yahoo`, probing FRED `DTB3` first and automatically falling back to Yahoo Finance `^IRX`) into `src/data/CSV/modern_regimes_etfs.csv`. Whenever that CSV is present, `src.cli --dataset all`, `src.reporting.export_web_data`, and `src.reporting.plot_benchmarks` automatically include the 4th `modern_regimes` universe with `2020 COVID` / `2022 Rate Shock` / `2023-26 Cycle` zoom presets. GitHub Pages builds ([`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)) refresh fresh data on every deploy and monthly.
- **Alpha Vantage API Key:** Export `ALPHAVANTAGE_API_KEY` (recommended) or copy `src/config/API_KEY.json.example` to `src/config/API_KEY.json` (git-ignored).

## CLI Usage, Institutional Ablations, Web Explorer & Charts

Run all calendar-aligned benchmark datasets across all 27 strategies (`--suite all` default, or `--suite legacy` for the original 13):

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Run an honest multi-bps transaction-cost sweep without writing files:

```bash
python3 -m src.cli --dataset big --cost-sweep 0,10,25,50 --mc-trials 500 --no-write
```

Run an institutional microstructure & execution-lag ablation (volatility-scaled half-spread, square-root impact at 2% AUM/ADV participation, 1-day execution lag, and optional tradable `TBILL_3M` cash asset on `modern_regimes`):

```bash
python3 -m src.cli --dataset big --cost-bps 5 --spread-vol-mult 0.25 --impact-vol-mult 0.5 --aum-to-adv 0.02 --execution-lag 1 --mc-trials 200 --no-write
```

Regenerate the static Matplotlib PNG charts in `docs/images/` (requires optional `matplotlib` via `pip install '.[viz]'`, supports `--datasets` filtering and automatic collision-avoiding labels):

```bash
python3 -m src.reporting.plot_benchmarks --input-dir src/data/output --output-dir docs/images
```

Regenerate the chunked `schema_version: 2` JSON bundle powering the interactive web explorer (`web/data/manifest.json`, lazy-loaded `ds_<id>.json` across `0/10/25/50` bps, and on-demand weekly `weights_<id>.json`, zero external dependencies):

```bash
python3 -m src.reporting.export_web_data
```

Preview the zero-build ES-module interactive web explorer (`web/app.js` + `web/js/{math,charts,quant_lab}.js`) locally with `python3 -m http.server -d web 8080`. It supports **7 views**:
1. **`Return`** — toggles between **`Cumulative Wealth`** and log-scale **`Alpha E-Process (W / W_EW)`** with Ville $\alpha=0.05$ ($E=20\times$) and $\alpha=0.01$ ($E=100\times$) thresholds
2. **`Drawdown`** — underwater drawdown curves with Conformal Risk shading & `-15%` DD brake
3. **`63d Sharpe`** — rolling 63-day annualized Sharpe ratios
4. **`Allocation`** — weekly stacked Top-6 + Other + Cash portfolio weights
5. **`Risk-Return`** — interactive volatility vs. CAGR bubble frontier with DSR & `E-Val / q(eBH)` tooltips
6. **`Metrics`** — sortable 14-column table including `E-Val` with `q(eBH)` badges/tooltips (scrollable sticky-header capped in `?embed=1` mode)
7. **`Quant Lab`** — interactive **Custom Blend Composer** (2–4 live auto-normalized strategy sliders, Daily Rebal vs. Buy & Hold) and **Stationary Block-Bootstrap Stress Fan** (Politis & Romano 1994, 200 paired geometric-block paths with `P(Beat EW)` and `P(MaxDD > 20%)` stress readouts)

## Evaluation Metrics & Anytime-Valid Inference (`src/reporting/metrics.py`, `src/reporting/evalues.py`)

- Net & gross cumulative returns, CAGR, annualized volatility, excess-return Sharpe & Sortino (supporting scalar or daily time-varying risk-free rates), Max Drawdown, Calmar, historical 95% VaR & CVaR
- Drifted one-way daily & annualized turnover, transaction-cost drag, and regret vs. best single stock
- **Anytime-Valid Numeraire Betting E-Processes (`numeraire_betting_e_process`):** Exact nonnegative test supermartingale on relative excess returns $Y_s = (1+r_s^{\text{strat}})/(1+r_s^{\text{EW}}) - 1 > -1$ under $H_0^{\text{num}}$ (strictly valid under negatively skewed, heavy-tailed returns without clipping or symmetry assumptions), plus secondary 5-day block conditional-symmetry diagnostic (`block_symmetric_e_process`) with block skewness reporting
- **Wang & Ramdas `e-BH` FDR (`adjust_e_values_ebh`):** Arbitrary-dependence false discovery rate $q$-values across all $m = K - 1$ non-benchmark strategies
- **Newey-West HAC** Bartlett-kernel paired $t$-test vs. Equal-Weight (`newey_west_paired_t_test`) alongside classic Student-$t$, **Benjamini-Hochberg (BH)** / **Benjamini-Yekutieli (BY)** FDR $q$-values, correlation-adjusted **Deflated Sharpe Ratio (DSR)** using effective independent trials $N_{\text{eff}} = K^2 / \sum_{i,j} \rho_{ij}^2$ (Bailey & López de Prado, 2014; Lo, 2002 AR(1) correction), and empirical Monte Carlo random-choice $p$-values

## Development & Verification

```bash
ruff check src tst scripts
mypy src tst scripts
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500 --no-write
```

## License

See [LICENSE](LICENSE).