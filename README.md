# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), multi-horizon trend & regime-switching ML, hierarchical risk-parity, multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting across a **20-year (2007–2026) cross-asset ETF benchmark**, institutional microstructure & capacity modeling, **Embargoed Walk-Forward CV**, anytime-valid sequential inference (`Numeraire E-Processes` & `e-BH`), CSCV backtest-overfitting diagnostics (`PBO` & guarded `MinBTL`), and an interactive zero-build **Quant Lab** web explorer.

**[Launch Interactive Backtest Explorer & Quant Lab →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (31 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns, and time-varying 3-month Treasury yields are aligned to prior-close `rf_raw[:-1]` and propagated causally into overlays/meta-allocators only after day-$t$ weight selection), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights, and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), anytime-valid **Numeraire Betting E-Processes** (`E-Val`) with arbitrary-dependence **Wang & Ramdas `e-BH`** (`q(eBH)`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), exact **Combinatorially Symmetric Cross-Validation (`CSCV PBO`)** & guarded **Minimum Backtest Length (`MinBTL`)**, **Selection-Cutoff Embargoed Walk-Forward CV**, and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes (2007–2026 Hero + Equity Universes)
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: TSMOM, BOCPD-Schur & Conformal Tail-Risk Controls
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 31 Strategies)
![Risk-Return Frontier Across All 31 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 20-Year Multi-Asset ETF Benchmark (`modern_regimes`, 2007-01-04 → 2026-12-04, 5,012d, 9 ETFs, 3M T-Bill RF, $N_{\text{eff}}=1.45$, MC Median `-95.88%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | E-Val | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Online Schur Allocation (Ward)** | Risk Parity | +309.71% | +7.35% | 8.67% | **0.68** | **1.00** | 19.50% | 0.21% | 0.352 | 0.755 | 0.89× | 0.002 |
| **Contextual Softmax Meta (L2-FTRL)** | Meta-Allocator | +343.95% | +7.78% | 9.52% | **0.67** | **1.00** | 19.90% | 0.66% | 0.634 | 0.827 | 0.96× | 0.002 |
| **BOCPD-Adaptive Schur (Directional)** | Trend & Regime | +260.18% | +6.65% | 7.81% | **0.67** | **1.00** | 18.95% | 0.41% | 0.189 | 0.568 | 0.78× | 0.002 |
| **Multi-Horizon TSMOM (Vol-Scaled)** | Trend & Regime | +261.27% | +6.67% | 8.28% | **0.64** | **1.00** | **15.30%** | 1.02% | 0.388 | 0.775 | 0.78× | 0.002 |
| **ACI Conformal VaR EG (DtACI)** | Conformal Risk | +340.18% | +7.74% | 10.11% | 0.64 | 1.00 | 21.17% | 1.51% | 0.636 | 0.827 | 0.95× | 0.002 |
| **ACI Conformal CVaR EG (Smooth)** | Conformal Risk | +329.80% | +7.61% | 10.09% | 0.63 | 1.00 | 20.65% | 1.11% | 0.555 | 0.827 | 0.93× | 0.002 |
| **Online Risk Parity (Spinu ERC)** | Risk Parity | +228.34% | +6.16% | **7.67%** | 0.62 | 1.00 | 20.33% | 0.16% | 0.097 | 0.568 | 0.71× | 0.002 |
| **Log-Barrier FTRL (2023)** | Modern OPS | **+574.58%** | **+10.07%** | 15.89% | 0.59 | 1.00 | 32.26% | 0.19% | 0.238 | 0.649 | **1.46×** | 0.002 |
| **Multi-Scale Dynamic LB-FTRL** | Modern OPS | +387.45% | +8.29% | 12.13% | 0.59 | 1.00 | 27.72% | 0.08% | 0.882 | 0.937 | 1.06× | 0.002 |
| **Fixed-Share AdaHedge (Def)** | Meta-Allocator | +367.00% | +8.06% | 11.75% | 0.59 | 1.00 | 28.82% | 0.62% | 0.931 | 0.937 | 1.01× | 0.002 |
| **Volumetric-Barrier FTRL (2025)** | Modern OPS | +408.74% | +8.52% | 12.94% | 0.58 | 1.00 | 32.07% | 0.12% | 0.611 | 0.827 | 1.10× | 0.002 |
| **Damped ONS (Dim-Scaled)** | Modern OPS | +384.10% | +8.25% | 12.40% | 0.58 | 1.00 | 32.99% | 0.11% | 0.775 | 0.913 | 1.05× | 0.002 |
| **Composite Cost LB-FTRL** | Friction-Aware | +524.12% | +9.64% | 15.95% | 0.56 | 0.99 | 33.34% | **0.04%** | 0.317 | 0.732 | 1.35× | 0.002 |
| Exponentiated Gradient | Simplex OCO | +372.37% | +8.12% | 12.58% | 0.56 | 0.99 | 34.62% | 0.17% | 0.821 | 0.913 | 1.02× | 0.002 |
| FTL Best Asset (Unregularized) | FTL | +781.03% | +11.56% | 21.38% | 0.55 | 0.99 | 52.63% | 1.23% | 0.168 | 0.568 | 1.91× | 0.002 |
| **Equal-Weight (1/N)** | Baseline | +361.59% | +7.99% | 12.86% | 0.54 | 1.00 | 36.61% | 0.34% | — | — | 1.00× | 0.002 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +231.67% | +6.21% | 9.17% | 0.54 | 0.99 | 17.83% | 0.44% | 0.157 | 0.568 | 0.72× | 0.002 |
| Turnover-Reg FTRL (L1-KL) | Friction-Aware | +345.25% | +7.80% | 13.06% | 0.52 | 0.99 | 40.65% | 1.03% | 0.661 | 0.827 | 0.96× | 0.002 |
| Tsallis-INF (Max-Coupled) | Bandit | +24.65% | +1.11% | 24.18% | 0.10 | 0.66 | 63.71% | 0.50% | 0.178 | 0.568 | 0.27× | 0.002 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -7.06% | -0.37% | 19.23% | 0.00 | 0.45 | 72.42% | 17.08% | 0.018 | 0.547 | 0.20× | 0.002 |

**Cross-Regime & Walk-Forward Takeaways (v6 Highlights):**
- **20-Year Crisis Resilience (`modern_regimes`, 2007–2026, GFC + COVID + 2022 Rates + AI Bull):** `tsmom_vol_scaled` cuts Equal-Weight's `36.61%` peak drawdown by more than half to **`15.30%`** (shallowest across all 31 strategies, `0.64` Sharpe, `+261.27%`), while `bocpd_schur` (`0.67` Sharpe, `18.95%` MaxDD, `7.81%` Vol), `contextual_meta` (`+343.95%`, `0.67` Sharpe, `19.90%` MaxDD), and `online_schur` (`+309.71%`, **`0.68`** Sharpe, `19.50%` MaxDD) dominate the risk-adjusted frontier. Meanwhile, `log_barrier_ftrl` (`+574.58%`, `E-Val 1.46×`) and `composite_lb_ftrl` (`+524.12%`, **`0.04%/d`** turnover) lead long-horizon compounding. With `19.89y` of daily observations, the suite clears Bailey's `MinBTL(Raw K) = 9.09y` threshold by more than `2×`, while `CSCV PBO = 76.2%` honestly reflects regime rotation across two decades (Top IS winners: `tsmom_vol_scaled 27%`, `online_schur 23%`, `ftl_best_asset 12%`).
- **Embargoed Walk-Forward OOS Validation (`--walk-forward-report`):**
  - On 20-year `modern_regimes` (`2009-02-04 → 2026-12-04`, **18 annual folds**, `4,487` OOS days, `train=504d`, `test=252d`, `embargo=21d`, `metric=sharpe`), stitched OOS selection achieves **`+260.46%`** (`+7.47%` CAGR), **`0.70` Sharpe** (`0.83×` IS→OOS retention from `0.85` mean IS Sharpe), and **`19.50%` MaxDD** (vs. Equal-Weight `22.37%` MaxDD over the post-GFC window), incurring just `3` strategy switches (`3.7 bps` total switch cost, `+0.13%` cumulative drag; fold winners: `online_schur (14)`, `bocpd_schur (2)`, `contextual_meta (2)`).
  - On 15-stock `big` (`2016-08-11 → 2019-04-18`, **6 folds**, `676` OOS days), stitched OOS selection delivers **`+74.63%`** (`+23.10%` CAGR, **`1.06` Sharpe**, `OOS E-Val = 1.16×`) vs. Equal-Weight `+50.92%` (`0.91` Sharpe), with `0` switches (`0.0 bps` drag, `composite_lb_ftrl` winning all 6 folds).
- **15-Stock Multi-Regime Equities (`big`, 2015–2019, 949d, $N_{\text{eff}}=1.27$, MC Median `-40.77%`):** `composite_lb_ftrl` leads full-sample net growth and Sharpe (**`+101.70%`**, `0.97` Sharpe, `0.09%/d` turnover, `E-Val 1.25×`), `tsmom_vol_scaled` sets the shallowest MaxDD across all 31 strategies (**`14.28%`** vs. Equal-Weight `24.61%`), and `contextual_meta` (`+61.72%`, **`0.86` Sharpe**, `21.10%` MaxDD) and `bocpd_schur` (`+61.96%`, `0.80` Sharpe, `22.00%` MaxDD) both outperform Equal-Weight (`+61.87%`, `0.75` Sharpe) on risk-adjusted return and drawdown.
- **Bull Tech (`increasing`, 5 stocks, 999d) & Mixed / Bear Dispersion (`mixed`, 5 stocks, 949d):** On `increasing`, `bocpd_schur` (`+149.89%`, **`1.30` Sharpe**, `20.04%` MaxDD) ties `aci_risk_eg` (`1.30` Sharpe) for #1 net Sharpe while beating Equal-Weight (`+146.61%`, `1.22` Sharpe), and `composite_lb_ftrl` leads compounding (`+183.81%`, `0.06%/d` turnover). On `mixed`, `dynamic_lb_ftrl` leads regularized OPS (`-4.73%`, `+0.08` Sharpe, `E-Val 1.27×`) and `tsmom_vol_scaled` slashes drawdown to **`18.20%`** (`-6.83%` vs. Equal-Weight `-24.73%` / `44.05%` MaxDD).
- **Overfitting, Multiple-Testing & Capacity Discipline:** Neither `qBH` nor arbitrary-dependence anytime-valid `q(eBH)` (`1.000`) falsely flags single-window alpha over Equal-Weight as significant (Ville's $\alpha=0.05$ requires $E_t \ge 20\times$). Under nonlinear square-root market impact sweeps (`0.1%` → `10% AUM/ADV`), low-turnover `composite_lb_ftrl`, `online_schur`, and `bocpd_schur` preserve Sharpe while high-turnover `ftrl_opg` and `epsilon_greedy` collapse.

## Implemented Algorithms (31 Default Strategies)

### Trend-Following & Regime-Switching ML (`src/model/signals.py`, `src/model/regime_ml.py`)
- **`OnlineTSMOMPortfolio` (`tsmom_vol_scaled`):** Multi-horizon long-only + cash Time-Series Momentum (Moskowitz, Ooi & Pedersen, 2012) blending causal exponential risk-adjusted return signals across `(21d, 63d, 126d, 252d)` horizons, inverse-EWMA volatility scaling (`vol_span=21`, `target_vol=0.10`), portfolio-level volatility targeting (`max_gross=1.0`, uninvested capital parked in causal T-Bill cash), and weekly `rebalance_every=5` cadence.
- **`BOCPDAdaptiveSchurPortfolio` (`bocpd_schur`):** Online Bayesian Online Changepoint Detection (Adams & MacKay, 2007) using a Student-$t$ Normal-Inverse-Gamma conjugate observation model on market volatility/drawdown stress with absorbing boundary (`R_max=250`), exact $O(K)$ active-bin hypothesis pruning (`max_active_bins=24`), and **directional upward-stress gating** (comparing posterior regime mean against a 252-day baseline so downward calming resets suppress false alarms to `0.0`). Dynamically adapts hierarchical Schur-complement EWMA covariance decay and defensive cash scaling (`max_cash_weight=0.35`) during volatility spikes while staying cost-agnostic and `< 1.0s` over `5,012 × 9`.
- **`ContextualMetaPortfolio` (`contextual_meta`):** Strictly causal contextual softmax meta-allocator mapping a 5D EWMA $z$-scored market state (`21d realized vol`, `63d cross-sectional dispersion`, `21d trend breadth`, `63d equity drawdown depth`, `63d cross-asset correlation`) to convex weights over 4 diverse experts (`online_schur`, `tsmom_vol_scaled`, `dynamic_lb_ftrl`, `aci_cvar_eg`) via scale-invariant self-normalized AdaGrad-L2 FTRL-Proximal on realized cost-adjusted log-wealth gradients.

### Hierarchical Risk Geometry & Risk Parity (`src/model/hierarchical.py`, `src/model/risk_parity.py`)
- **`OnlineSchurPortfolio` (`online_schur`):** Strictly causal Correlation-Space Ward Hierarchical Schur-Complement Allocation (`gamma=0.5`, `space="corr"`, monthly `rebalance_every=21` on 63d-EWMA shrunk correlation) implementing pure-stdlib Lance–Williams Ward seriation (`ward_seriation_order`), bottom-up Schur-complement recursive bisection (`solve_schur_allocation`, $S_A = A - \gamma B D^{-1} B^\top$ with positive-diagonal conditioning guards), and $1/\sigma_i$ leaf rescaling that algebraically recovers exact ERC on diagonal covariances while preventing cross-asset $1/\sigma^2$ bond collapse. Also exports `OnlineHRPPortfolio` (`gamma=0.0`) and `OnlineMDPPortfolio` (Most Diversified Portfolio via exact simplex FISTA `solve_mdp`) as opt-in library/ablation classes.
- **`OnlineERCPortfolio` (`online_erc`) & `InverseVolatilityPortfolio` (`inv_vol`):** Exact Equal Risk Contribution (Spinu, 2013) solving $\min_{x>0}\frac{1}{2}x^\top \tilde{\Sigma}_a x - \frac{1}{d}\sum_i \log x_i$ via Cholesky-factored Armijo positive-orthant damped Newton (`solve_spinu_erc`, $<10^{-9}$ KKT accuracy) driven by strictly causal quarterly (63d half-life) annualized EWMA covariance with 25% Ledoit-Wolf diagonal shrinkage and bi-weekly rebalancing (`rebalance_every=10`).

### Modern Online Portfolio Selection & Bandits (`src/model/modern_ops.py`)
- **`MultiScaleDiscountedLBFTRLPortfolio` (`dynamic_lb_ftrl`):** Multi-horizon ensemble of horizon-normalized discounted `CompositeCostLBFTRLPortfolio` experts spanning calendar regime half-lives `(63d, 189d, 504d, ∞)` with linear effective-horizon L1 scaling aggregated via exact 1-exp-concave Fixed-Share Bayesian Wealth Aggregation (`aggregation="bayes"` default, optional `adahedge` with `delta_decay`).
- **`LogBarrierFTRLPortfolio`:** Optimistic Log-Barrier FTRL with exact analytical-bracket Newton simplex projection and data-dependent local-norm gradual-variation step sizes (Tsai, Lin & Li, NeurIPS 2023, Alg. 2).
- **`CompositeCostLBFTRLPortfolio`:** Exact composite transaction-cost-aware Optimistic Log-Barrier FTRL jointly solving $\arg\min_{w \in \Delta_d} \langle L_t, w \rangle - \sum_i c_i \log w_i + \lambda_{\text{tc}}\|w - w_t^{\text{drift}}\|_1$ in a single $O(d \log(1/\varepsilon))$ safeguarded 1D Newton solve with an $O(d)$ zero-trade fast path and optional exponential gradient discounting (`discount_gamma`).
- **`VolumetricBarrierFTRLPortfolio`:** Volumetric-Barrier FTRL (VB-FTRL; Jézéquel, Ostrovskii & Gaillard, COLT 2022 / *Math. of Operations Research*, 2025) minimizing the second-order exp-concave log-wealth surrogate regularized by the Vaidya volumetric barrier $\frac{1}{2}\log\det(\mu\operatorname{diag}(w^{-2}) + \beta G_t)$ with warm-started simplex Newton in $O(d^3)$ per step independent of $T$.
- **`SoftBayesPortfolio`**, **`DampedOnlineNewtonPortfolio`**, **`LogBarrierONSPortfolio`**, **`TsallisINFPortfolio`** (best-of-both-worlds 1/2-Tsallis-INF with exact Maximal Coupling), and **`AdaHedgeMetaPortfolio`** (scale-free mixability-gap meta-allocator with Fixed-Share dynamic-regret mixing).

### Composable Risk Overlays, Classical Simplex OCO & Bandits (`src/model/overlays.py`, `src/model/portfolio_oco.py`, `src/model/follow_the_regularized_leader.py`, `src/model/epsilon_greedy.py`)
- **`TurnoverRegularizedPortfolio`** (exact $O(d \log d)$ L1-L2 and safeguarded Newton L1-KL proximal no-trade zones), **`AdaptiveConformalRiskPortfolio`** (volatility-normalized DtACI Conformal VaR & CVaR, Gibbs & Candès, JMLR 2024), **`RiskManagedPortfolio`** (vol targeting + net-cost/RF-synchronized drawdown circuit breaker with hysteresis), **`FollowTheRegularizedLeader`** (`FTRL_PROXIMAL`, `RDA`, `XIAO_RDA`, `FOBOS`), **`SimplexFTRLPortfolio`**, **`ExponentiatedGradientPortfolio`**, **`FollowTheLeaderPortfolio`** (`best_asset` & fast Cover 1984 `simplex` BCRP), and **`EpsilonGreedyPortfolio`**.

## Data, Methodology & Bias Disclosures

- **20-Year Cross-Asset ETF Panel (`src/data/CSV/modern_regimes_etfs.csv`):** Committed 20-year daily adjusted-close panel (`2007-01-03 → 2026-12-04`, `5,012` return observations) covering 9 liquid cross-asset ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) with daily 3-month Treasury yield (`^IRX` / FRED `DTB3`). Refreshable via `scripts/fetch_modern_etfs.py` (`--universe core_9|sector_11|global_macro_15`, default `--start-date 2007-01-01`).
- **Legacy Equity Caches (`src/data/JSON/`) & Synthetic Stress Generator (`src/data/synthetic.py`):** 16 historical equities intersected to exact trading calendars (`increasing`, `mixed`, `big`) plus a deterministic 4-regime 660-day multi-asset synthetic stress benchmark for offline CI testing.
- **Honest Methodology & Bias Disclosures:**
  1. **Retrospective ETF Survivorship & Selection Bias:** The 9 ETFs in `core_9` were selected retrospectively with knowledge that they survived and remained highly liquid through 2026 (including structural multi-decade winners such as `QQQ` and `GLD`). While all portfolio weights and risk parameters are computed strictly causally day-by-day, universe-level CAGR reflects survivorship and modern ETF composition.
  2. **`DBC` Commodity ETF Structure:** `DBC` is a K-1 partnership commodity-futures ETF whose Yahoo Finance adjusted-close series reflects cash distributions and underlying futures roll yield, not spot commodity storage costs or investor-level tax drag.
  3. **1-Day Prior-Close Risk-Free Alignment:** Daily cash yields are aligned strictly to prior-close T-bill rates (`rf_raw[:-1]`) and propagated via `set_cash_daily_return(rf_t)` strictly *after* day-$t$ weight selection so cash-holding strategies never observe same-day yield movements ahead of trade execution.
  4. **Stateful Online-Learner CSCV vs. Embargoed Walk-Forward CV:** Because online learners retain cross-block internal state across sequential updates, `CSCV PBO` evaluates temporal rank stability of realized out-of-sample returns rather than stateless re-training; `src/reporting/walk_forward.py` complements CSCV with strict **Selection-Cutoff Embargoed Walk-Forward CV** (enforcing an explicit 21-day selection embargo and exact drifted-weight linear/nonlinear turnover costs on every fold switch).

## CLI Usage, Walk-Forward CV, Web Explorer & Charts

Run all 4 calendar-aligned benchmark datasets across all 31 strategies (`--suite all` default, or `--suite legacy` for the original 13):

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Run **CSCV PBO & guarded MinBTL** (`--pbo-report`), **Embargoed Walk-Forward CV** (`--walk-forward-report`), **nonlinear AUM/ADV capacity curves** (`--capacity-report`), or multi-bps cost sweeps without writing files:

```bash
python3 -m src.cli --dataset modern_regimes --cost-bps 10 --pbo-report --walk-forward-report --capacity-report --no-write
python3 -m src.cli --dataset modern_regimes --cost-bps 10 --walk-forward-report --wf-train-days 504 --wf-test-days 252 --wf-embargo-days 21 --wf-metric sharpe --no-write
python3 -m src.cli --dataset big --cost-sweep 0,10,25,50 --mc-trials 500 --no-write
```

Run an institutional microstructure & execution-lag ablation (volatility-scaled half-spread, square-root impact at 2% AUM/ADV participation, 1-day execution lag):

```bash
python3 -m src.cli --dataset big --cost-bps 5 --spread-vol-mult 0.25 --impact-vol-mult 0.5 --aum-to-adv 0.02 --execution-lag 1 --mc-trials 200 --no-write
```

Fetch optional research ETF universes (`core_9`, `sector_11`, `global_macro_15`):

```bash
python3 scripts/fetch_modern_etfs.py --universe core_9 --start-date 2007-01-01
python3 scripts/fetch_modern_etfs.py --universe sector_11 --start-date 2019-01-01
```

Regenerate the static Matplotlib PNG charts in `docs/images/` (automatically renders the 20-year `GridSpec(2, 3)` hero layout with shaded crisis bands when all 4 datasets including `modern_regimes` are present; requires optional `matplotlib` via `pip install '.[viz]'`):

```bash
python3 -m src.reporting.plot_benchmarks --input-dir src/data/output --output-dir docs/images
```

Regenerate the lossless `schema_version: 4` per-bps lazy-streaming JSON bundle powering the interactive web explorer (`web/data/manifest.json`, split `ds_<id>_meta.json` + on-demand `ds_<id>_bps<B>.json` using integer `log_bps_delta`, adaptive bi-weekly `delta_permille` `weights_<id>.json` with per-regime signed causal Euler risk budgets, verified against fail-closed byte budgets):

```bash
python3 -m src.reporting.export_web_data
```

Preview the zero-build ES-module interactive web explorer (`web/app.js` + `web/js/{math,charts,quant_lab}.js`) locally with `python3 -m http.server -d web 8080`. It supports **7 views**, **Canvas2D min-max pixel-bucket downsampling** for 60fps 20-year scrubbing, **sanitized shareable URL deep-links** (with an iframe-safe **`Share`** button that strips `embed=1`), and **`?embed=1&theme=dark|light`** responsive hosting:
1. **`Return`** — toggles between **`Cumulative Wealth`** and log-scale **`Alpha E-Process (W / W_EW)`** with Ville $\alpha=0.05$ ($E=20\times$) and $\alpha=0.01$ ($E=100\times$) thresholds
2. **`Drawdown`** — underwater drawdown curves with `TSMOM` / Conformal Risk shading & `-15%` DD brake
3. **`63d Sharpe`** — rolling 63-day annualized excess-return Sharpe ratios (using causal `rf_ann_bps_delta` when available)
4. **`Allocation`** — toggles between **`Weights Timeline`** (Top-6 + Other + Cash) and signed causal 63d-EWMA **`Risk Budget (Euler)`** comparing Capital Weight % vs. signed Euler Risk Contribution % across regimes (preserving negative hedging contributions such as `TLT` in `2020 COVID`, with Diversification Ratio & 100%-cash zero-variance guard)
5. **`Risk-Return`** — interactive volatility vs. CAGR bubble frontier with DSR & `E-Val / q(eBH)` tooltips
6. **`Metrics`** — sortable 14-column table including `E-Val` with `q(eBH)` badges/tooltips (scrollable sticky-header capped in `?embed=1` mode)
7. **`Quant Lab`** — four live client-side research workbenches:
   - **`Blend`** — interactive 2–4 strategy composer with auto-normalized sliders and Daily Rebal vs. Buy & Hold synthesis
   - **`Stress Fan`** — Stationary Block-Bootstrap Stress Fan (Politis & Romano 1994, 200 paired geometric-block paths with `P(Beat EW)` and `P(MaxDD > 20%)` readouts)
   - **`Corr & PBO`** — live **Ward-Clustered Strategy Correlation Matrix** (`Preset` in-cell numbers & `All 31` crosshair overview) paired with exact **$S=10$ (`252` splits) CSCV PBO Logit Histogram** (`All Non-Bench`, `Active Preset`, or `Fully-Invested OPS` scope, guarded `MinBTL`, `≥200d` window guard, and stateful online-learner caveat)
   - **`Shocks`** — **Multi-Regime Crisis Scorecard** comparing Active Custom Blend, Equal-Weight, and regime-aware strategies side-by-side across every crisis window (`2008 GFC`, `2020 COVID`, `2022 Rates`, `2023–26 AI` on 20-year `modern_regimes`, or `2015–16`, `2017–18`, `Q4 2018` on legacy equities) on selectable **Net Return %**, **Max Drawdown %**, or **Excess Sharpe**, with full deep-link support (`ql=shocks&shockmetric=ret|dd|sharpe&shockscope=regime|preset`)

## Evaluation Metrics, Overfitting Audits & Walk-Forward CV (`src/reporting/`)

- **Performance & Friction (`metrics.py`):** Net & gross cumulative returns, CAGR, annualized volatility, excess-return Sharpe & Sortino (scalar or daily time-varying prior-close RF), Max Drawdown, Calmar, historical 95% VaR & CVaR, drifted one-way turnover, transaction-cost drag, and regret vs. best single asset
- **Embargoed Walk-Forward CV (`walk_forward.py`):** Single-pass $O(KT)$ Selection-Cutoff Embargo Walk-Forward CV (`expanding` or `rolling` windows, `sharpe|calmar|return` selection metric, exact drifted-weight fold-switch turnover cost repricing under linear or nonlinear `CostModel`, Top-$M$ equal-weight ensemble option, and minimum-horizon guard)
- **Backtest Overfitting (`overfitting.py`):** Exact $O(S)$ mean-shifted sufficient-statistic **CSCV PBO** (Bailey, Borwein, López de Prado & Zhu, 2017) with tie-averaged IS winners, symmetric $(K+1)$ mid-rank logits, zero-centered histogram bins, `min_obs >= 200` guard, and guarded **Minimum Backtest Length (`MinBTL`)** with Bailey non-normal + Lo AR(1) variance inflation
- **Microstructure Capacity (`capacity.py`):** Nonlinear `CostModel` sweep across AUM/ADV participation grids and execution lags (`0d`/`1d`) with `> 10%` single-day participation warnings and breakeven AUM/ADV thresholds
- **Anytime-Valid Numeraire E-Processes & `e-BH` (`evalues.py`):** Exact nonnegative test supermartingale on relative excess returns $Y_s = (1+r_s^{\text{strat}})/(1+r_s^{\text{EW}}) - 1 > -1$ under $H_0^{\text{num}}$, Wang & Ramdas arbitrary-dependence `e-BH` FDR $q$-values, plus secondary 5-day block conditional-symmetry diagnostic
- **Classical Multiple Testing (`metrics.py`):** Newey-West HAC Bartlett-kernel paired $t$-test vs. Equal-Weight, BH / BY FDR $q$-values, correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}} = K^2 / \sum_{i,j} \rho_{ij}^2$), and fast multi-bps empirical Monte Carlo random-choice $p$-values

## Development & Verification

```bash
ruff check src tst scripts
mypy src tst scripts
node --check web/app.js web/js/*.js
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500 --pbo-report --walk-forward-report --no-write
```

## License

See [LICENSE](LICENSE).