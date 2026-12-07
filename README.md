# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Portfolio Selection (OPS), **Block-RAM (NeurIPS 2025)**, **Cash-Collateralized Bounded Long-Short CTA**, multi-horizon trend & regime-switching ML, hierarchical risk-parity, multi-armed bandit, and conformal tail-risk framework with strictly causal backtesting across a **20-year (2007–2026) cross-asset ETF benchmark**, institutional microstructure & capacity modeling, **Embargoed Walk-Forward CV**, **Newey-West HAC Factor Attribution**, anytime-valid sequential inference (`Numeraire E-Processes`, `e-BH`, and log-space convex-mixture `e-CUSUM`/`e-SR` changepoint detectors), CSCV backtest-overfitting diagnostics (`PBO` & guarded `MinBTL`), and an interactive zero-build **Quant Lab v4** web explorer.

**[Launch Interactive Backtest Explorer & Quant Lab v4 →](https://jsontm.github.io/ml_portfolio_risk_manager/)**

## Performance Benchmarks (31 Strategies, 10 bps One-Way Cost, Strictly Causal)

All backtests enforce strict zero-lookahead causality (weights for day $t$ are emitted strictly prior to observing day $t$ returns, and time-varying 3-month Treasury yields are aligned to prior-close `rf_raw[:-1]` and propagated causally into overlays/meta-allocators only after day-$t$ weight selection), intersect exact trading calendars across every ticker, apply proportional one-way turnover costs against drifted weights (plus `50 bps/yr` annualized borrow fees on short notional for Long-Short strategies), and evaluate significance via Newey-West HAC paired $t$-tests vs. Equal-Weight (`pHAC`), Benjamini-Hochberg FDR (`qBH`), anytime-valid **Numeraire Betting E-Processes** (`E-Val`) with arbitrary-dependence **Wang & Ramdas `e-BH`** (`q(eBH)`), correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}}$), exact **Combinatorially Symmetric Cross-Validation (`CSCV PBO`)** & guarded **Minimum Backtest Length (`MinBTL`)**, **Selection-Cutoff Embargoed Walk-Forward CV**, **Newey-West HAC Factor Attribution**, and 500 cost-adjusted Monte Carlo random-choice trials (`p(MC)`).

### Cumulative Net Return Across Market Regimes (2007–2026 Hero + Equity Universes)
![Cumulative Net Return Comparison Across Market Regimes](docs/images/cumulative_returns_comparison.png)

### Underwater Drawdown Curves: L/S CTA, Block-RAM, BOCPD-Schur & Conformal Risk Controls
![Underwater Drawdown Curves and Risk Overlay Protection](docs/images/drawdown_and_risk_controls.png)

### Risk-Return Frontier (All 31 Strategies)
![Risk-Return Frontier Across All 31 Strategies](docs/images/risk_return_frontier.png)

### Sharpe Ratios, Transaction-Cost Drag & Exploration Sensitivity
![Sharpe Ratios, Transaction-Cost Drag, and Exploration Sensitivity](docs/images/metrics_and_turnover_breakdown.png)

### 20-Year Multi-Asset ETF Benchmark (`modern_regimes`, 2007-01-04 → 2026-12-04, 5,012d, 9 ETFs, 3M T-Bill RF, $N_{\text{eff}}=1.55$, MC Median `-95.88%`)

| Strategy | Family | Net Ret | CAGR | Vol | Sharpe | DSR | MaxDD | Turn/d | pHAC | qBH | E-Val | p(MC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Online Schur Allocation (Ward)** | Risk Parity | +309.71% | +7.35% | 8.67% | **0.68** | **1.00** | 19.50% | 0.21% | 0.352 | 0.705 | 0.89× | 0.002 |
| **Contextual Softmax Meta (L2-FTRL)** | Meta-Allocator | +343.95% | +7.78% | 9.52% | **0.67** | **1.00** | 19.90% | 0.66% | 0.634 | 0.794 | 0.96× | 0.002 |
| **BOCPD-Adaptive Schur (Directional)** | Trend & Regime | +260.18% | +6.65% | 7.81% | **0.67** | **1.00** | 18.95% | 0.41% | 0.189 | 0.568 | 0.78× | 0.002 |
| **Multi-Horizon TSMOM (Vol-Scaled)** | Trend & Regime | +261.27% | +6.67% | 8.28% | **0.64** | **1.00** | 15.30% | 1.02% | 0.388 | 0.727 | 0.78× | 0.002 |
| **ACI Conformal VaR EG (DtACI)** | Conformal Risk | +340.18% | +7.74% | 10.11% | 0.64 | 1.00 | 21.17% | 1.51% | 0.636 | 0.794 | 0.95× | 0.002 |
| **ACI Conformal CVaR EG (Smooth)** | Conformal Risk | +329.80% | +7.61% | 10.09% | 0.63 | 1.00 | 20.65% | 1.11% | 0.555 | 0.794 | 0.93× | 0.002 |
| **Online Risk Parity (Spinu ERC)** | Risk Parity | +228.34% | +6.16% | **7.67%** | 0.62 | 0.99 | 20.33% | 0.16% | 0.097 | 0.568 | 0.71× | 0.002 |
| **Multi-Scale Dynamic LB-FTRL** | Modern OPS | +387.45% | +8.29% | 12.13% | 0.59 | 0.99 | 27.72% | 0.08% | 0.882 | 0.912 | 1.06× | 0.002 |
| **Block-RAM (NeurIPS 2025)** | Modern OPS | +359.07% | +7.96% | 11.51% | 0.59 | 0.99 | 28.34% | 1.33% | 0.871 | 0.912 | 0.99× | 0.002 |
| **Fixed-Share AdaHedge (Def)** | Meta-Allocator | +367.00% | +8.06% | 11.75% | 0.59 | 0.99 | 28.82% | 0.62% | 0.931 | 0.931 | 1.01× | 0.002 |
| **Log-Barrier FTRL (2023)** | Modern OPS | **+574.58%** | **+10.07%** | 15.89% | 0.59 | 1.00 | 32.26% | 0.19% | 0.238 | 0.649 | **1.46×** | 0.002 |
| **Volumetric-Barrier FTRL (2025)** | Modern OPS | +408.74% | +8.52% | 12.94% | 0.58 | 0.99 | 32.07% | 0.12% | 0.611 | 0.794 | 1.10× | 0.002 |
| **Damped ONS (Dim-Scaled)** | Modern OPS | +384.10% | +8.25% | 12.40% | 0.58 | 0.99 | 32.99% | 0.11% | 0.775 | 0.894 | 1.05× | 0.002 |
| **Composite Cost LB-FTRL** | Friction-Aware | +524.12% | +9.64% | 15.95% | 0.56 | 0.99 | 33.34% | **0.04%** | 0.317 | 0.679 | 1.35× | 0.002 |
| Exponentiated Gradient | Simplex OCO | +372.37% | +8.12% | 12.58% | 0.56 | 0.99 | 34.62% | 0.17% | 0.821 | 0.912 | 1.02× | 0.002 |
| FTL Best Asset (Unregularized) | FTL | +781.03% | +11.56% | 21.38% | 0.55 | 0.99 | 52.63% | 1.23% | 0.168 | 0.568 | 1.91× | 0.002 |
| **Equal-Weight (1/N)** | Baseline | +361.59% | +7.99% | 12.86% | 0.54 | 1.00 | 36.61% | 0.34% | — | — | 1.00× | 0.002 |
| Risk-Managed EG (Vol+DD) | Risk-Managed | +231.67% | +6.21% | 9.17% | 0.54 | 0.99 | 17.83% | 0.44% | 0.157 | 0.568 | 0.72× | 0.002 |
| **Long-Short Multi-Horizon CTA ($\le 1\times$)** | Long-Short | +195.75% | +5.60% | 8.39% | 0.51 | 0.98 | **11.95%** | 1.28% | 0.294 | 0.679 | 0.64× | 0.002 |
| Tsallis-INF (Max-Coupled) | Bandit | +24.65% | +1.11% | 24.18% | 0.10 | 0.64 | 63.71% | 0.50% | 0.178 | 0.568 | 0.27× | 0.002 |
| Epsilon-Greedy ($\varepsilon=0.1$) | Bandit | -7.06% | -0.37% | 19.23% | 0.00 | 0.42 | 72.42% | 17.08% | 0.018 | 0.547 | 0.20× | 0.002 |

### 4-Factor Newey-West HAC Attribution (`modern_regimes`, 2007–2026, $N=5{,}012\text{d}$, NW Lag $L=9$, Excess Returns over Prior-Close 3M T-Bill)

Regressing daily strategy excess returns on tradable macro risk premia (`SPY`, `TLT`, `GLD`, `DBC` minus prior-close 3M T-Bill) exposes **beta masquerading as alpha** vs. genuine low-$R^2$ crisis convexity:

| Strategy | Ann. Alpha ($\alpha$) | $t_{\text{HAC}}$ | $p_{\text{HAC}}$ | Info. Ratio | $R^2$ | $\beta_{\text{SPY}}$ | $\beta_{\text{TLT}}$ | $\beta_{\text{GLD}}$ | $\beta_{\text{DBC}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Long-Short CTA (`ls_tsmom`)** | **+2.34%/yr** | +1.43 | 0.154 | **+0.30** | **12.5%** | +0.06 | +0.07 | +0.12 | +0.02 |
| **TSMOM Vol-Scaled (`tsmom_vol_scaled`)** | +1.61%/yr | +1.22 | 0.223 | +0.25 | 41.2% | +0.20 | +0.14 | +0.13 | +0.06 |
| **Online Schur (`online_schur`)** | +0.68%/yr | +0.93 | 0.352 | +0.20 | 85.4% | +0.33 | +0.26 | +0.11 | +0.11 |
| **BOCPD-Schur (`bocpd_schur`)** | +0.61%/yr | +0.85 | 0.395 | +0.18 | 81.0% | +0.28 | +0.24 | +0.10 | +0.10 |
| **Contextual Meta (`contextual_meta`)** | +0.57%/yr | +0.65 | 0.516 | +0.13 | 79.4% | +0.38 | +0.18 | +0.15 | +0.06 |
| **Block-RAM (`block_ram`)** | +0.07%/yr | +0.06 | 0.954 | +0.01 | 76.6% | +0.44 | +0.18 | +0.17 | +0.10 |
| **Composite LB-FTRL (`composite_lb_ftrl`)** | -0.18%/yr | -0.10 | 0.922 | -0.02 | 67.5% | +0.63 | +0.18 | +0.24 | -0.00 |
| **Equal-Weight (`equal_weight`)** | -0.92%/yr | -1.61 | 0.107 | -0.30 | 94.3% | +0.59 | +0.17 | +0.13 | +0.11 |

**Cross-Regime, Attribution & Sequential Detection Takeaways (v7 Highlights):**
- **Cash-Collateralized Long-Short Crisis Alpha (`ls_tsmom`):** Bounded to $\le 1.0\times$ gross exposure, $\le 50\%$ short gross, $\le 20\%$ per-asset short cap, and `50 bps/yr` borrow fees, `ls_tsmom` achieves the **shallowest 20-year MaxDD across all 31 strategies (`11.95%` vs. Equal-Weight `36.61%`)**, delivers **`+12.3%` during the 2008 GFC** (`-7.8%` DD vs. EW `-25.6%` / `-36.6%` DD) and **`-2.9%` in the 2022 Rates shock** (`-6.1%` DD vs. EW `-15.6%` / `-20.6%` DD), and leads the entire suite in 4-factor HAC Alpha (**`+2.34%/yr`**, **IR `+0.30`**, **`R² = 12.5%`**, near-zero equity beta `+0.06`). On bear-dispersion equities (`mixed`), `ls_tsmom` posts **`+20.72%`, `+0.78` Sharpe, `9.73%` MaxDD (`E-Val 1.60×`)** vs. Equal-Weight `-24.73%` (`-0.14` Sharpe, `44.05%` MaxDD).
- **Alpha vs. Beta Separation:** High-compounding long-only `composite_lb_ftrl` (`+524.12%`, `0.04%/d` turnover) earns `-0.18%/yr` HAC alpha ($p=0.922$) because `8.7%/yr` of its `+8.9%/yr` excess return comes from `SPY` ($\beta=+0.63$) and `GLD` ($\beta=+0.24$). Conversely, `ls_tsmom` (`+2.34%/yr`, $R^2=12.5\%$) and `tsmom_vol_scaled` (`+1.61%/yr`, $R^2=41.2\%$) generate genuinely low-beta macro trend returns, while `online_schur` (`0.68` Sharpe, `+0.68%/yr` alpha), `bocpd_schur` (`0.67` Sharpe), and `contextual_meta` (`0.67` Sharpe) dominate the risk-adjusted frontier.
- **Block-RAM (NeurIPS 2025) & Exact AM-GM Guarantee:** `block_ram` (`+359.07%`, **`0.59` Sharpe**, `28.34%` MaxDD on 20Y `modern_regimes` vs. Equal-Weight `0.54` Sharpe / `36.61%` MaxDD; `-8.31%` vs. EW `-24.73%` on `mixed`) delivers exact per-block Theorem 2.1 regret invariance via blockwise multiplicative weights without hyperparameter fragile tuning.
- **Anytime-Valid Sequential Changepoint Detection (`e-SR` / `e-CUSUM`):** Running `correlation_flip_e_detector` ($\text{ARL}_0 \ge 500$) on 20-year `SPY–TLT` returns produces **0 false alarms across 15+ years (2007–2021)**, triggers its first alarm on **`2022-10-07`** as the 2022 stock–bond positive-correlation regime breaks the traditional 60/40 hedge, and peaks at **`1.22 × 10⁸`** (`e-CUSUM` peaks at `1.53 × 10⁶`).
- **Embargoed Walk-Forward OOS Validation (`--walk-forward-report`):**
  - On 20-year `modern_regimes` (`2009-02-04 → 2026-12-04`, **18 annual folds**, `4,487` OOS days, `train=504d`, `test=252d`, `embargo=21d`, `metric=sharpe`), stitched OOS selection achieves **`+260.46%`** (`+7.47%` CAGR), **`0.70` Sharpe** (`0.83×` IS→OOS retention from `0.85` mean IS Sharpe), and **`19.50%` MaxDD** (vs. Equal-Weight `22.37%` MaxDD over the post-GFC window), incurring just `3` strategy switches (`3.7 bps` total switch cost, `+0.13%` cumulative drag; fold winners: `online_schur (14)`, `bocpd_schur (2)`, `contextual_meta (2)`).
  - On 15-stock `big` (`2016-08-11 → 2019-04-18`, **6 folds**, `676` OOS days), stitched OOS selection delivers **`+74.63%`** (`+23.10%` CAGR, **`1.06` Sharpe**, `OOS E-Val = 1.16×`) vs. Equal-Weight `+50.92%` (`0.91` Sharpe), with `0` switches (`0.0 bps` drag, `composite_lb_ftrl` winning all 6 folds).
- **Equity Universes (`big`, `increasing`, `mixed`) & Overfitting Discipline:** On `big` (15 stocks, 949d, $N_{\text{eff}}=1.30$, MC Median `-40.77%`), `composite_lb_ftrl` leads compounding & Sharpe (**`+101.70%`**, `0.97` Sharpe, `0.09%/d` turnover, `E-Val 1.25×`), `ls_tsmom` sets the shallowest MaxDD (`14.07%` vs. EW `24.61%`), and `contextual_meta` (`0.86` Sharpe) beats EW (`0.75` Sharpe). On `increasing`, `bocpd_schur` (`+149.89%`, **`1.30` Sharpe**) ties `aci_risk_eg` for #1 net Sharpe. With `19.89y` of observations on `modern_regimes`, the suite clears Bailey's `MinBTL(Raw K) = 9.09y` by $>2\times$, while `CSCV PBO = 80.2%` and `q(eBH) = 1.000` honestly guard against claiming single-window statistical significance over Equal-Weight (Ville's $\alpha=0.05$ requires $E_t \ge 20\times$).

## Implemented Algorithms (31 Default Strategies, Strict One-In / One-Out Cap)

### Long-Short Trend & Regime-Switching ML (`src/model/signals.py`, `src/model/regime_ml.py`)
- **`LongShortTSMOMPortfolio` (`ls_tsmom`):** Cash-collateralized bounded Long-Short multi-horizon CTA (`horizons=(21, 63, 126, 252)`, `max_gross=1.0`, `max_short_gross=0.50`, `max_single_short=0.20`, `target_vol=0.10`, `rebalance_every=5`) backed by the shared signed accounting kernel (`_advance_portfolio_step` with free cash collateral $c_{\text{free}} = 1 - \sum_i |w_i| \ge 0$, exact drifted-weight turnover, and `CostModel.short_borrow_bps = 50.0` daily short borrow fee).
- **`OnlineTSMOMPortfolio` (`tsmom_vol_scaled`):** Multi-horizon long-only + cash Time-Series Momentum (Moskowitz, Ooi & Pedersen, 2012) blending causal exponential risk-adjusted return signals across `(21d, 63d, 126d, 252d)` horizons, inverse-EWMA volatility scaling (`vol_span=21`, `target_vol=0.10`), portfolio-level volatility targeting (`max_gross=1.0`, uninvested capital parked in causal T-Bill cash), and weekly `rebalance_every=5` cadence.
- **`BOCPDAdaptiveSchurPortfolio` (`bocpd_schur`):** Online Bayesian Online Changepoint Detection (Adams & MacKay, 2007) using a Student-$t$ Normal-Inverse-Gamma conjugate observation model on market volatility/drawdown stress with absorbing boundary (`R_max=250`), exact $O(K)$ active-bin hypothesis pruning (`max_active_bins=24`), and **directional upward-stress gating** (suppressing calming false alarms to `0.0`). Dynamically adapts hierarchical Schur-complement EWMA covariance decay and defensive cash scaling (`max_cash_weight=0.35`).
- **`ContextualMetaPortfolio` (`contextual_meta`):** Strictly causal contextual softmax meta-allocator mapping a 5D EWMA $z$-scored market state (`21d realized vol`, `63d cross-sectional dispersion`, `21d trend breadth`, `63d equity drawdown depth`, `63d cross-asset correlation`) to convex weights over 4 diverse experts (`online_schur`, `tsmom_vol_scaled`, `dynamic_lb_ftrl`, `aci_cvar_eg`) via scale-invariant self-normalized AdaGrad-L2 FTRL-Proximal on realized cost-adjusted log-wealth gradients.

### Hierarchical Risk Geometry & Risk Parity (`src/model/hierarchical.py`, `src/model/risk_parity.py`)
- **`OnlineSchurPortfolio` (`online_schur`):** Strictly causal Correlation-Space Ward Hierarchical Schur-Complement Allocation (`gamma=0.5`, `space="corr"`, monthly `rebalance_every=21` on 63d-EWMA shrunk correlation) implementing pure-stdlib Lance–Williams Ward seriation (`ward_seriation_order`), bottom-up Schur-complement recursive bisection (`solve_schur_allocation`, $S_A = A - \gamma B D^{-1} B^\top$ with positive-diagonal conditioning guards), and $1/\sigma_i$ leaf rescaling. Also exports `OnlineHRPPortfolio` (`gamma=0.0`) and `OnlineMDPPortfolio` as opt-in library classes.
- **`OnlineERCPortfolio` (`online_erc`) & `InverseVolatilityPortfolio` (`inv_vol`):** Exact Equal Risk Contribution (Spinu, 2013) via Cholesky-factored Armijo positive-orthant damped Newton (`solve_spinu_erc`, $<10^{-9}$ KKT accuracy) driven by strictly causal quarterly (63d half-life) annualized EWMA covariance with 25% Ledoit-Wolf diagonal shrinkage and bi-weekly rebalancing.

### Modern Online Portfolio Selection & Bandits (`src/model/modern_ops.py`)
- **`BlockRAMPortfolio` (`block_ram`):** Blockwise Regret-Adaptive Multiplicative Weights (Block-RAM; NeurIPS 2025) enforcing exact per-block Theorem 2.1 AM-GM wealth floors over non-overlapping calendar windows (`block_size=21`) with scale-free log-wealth regret updates and zero step-size hand-tuning.
- **`MultiScaleDiscountedLBFTRLPortfolio` (`dynamic_lb_ftrl`):** Multi-horizon ensemble of horizon-normalized discounted `CompositeCostLBFTRLPortfolio` experts spanning calendar regime half-lives `(63d, 189d, 504d, ∞)` aggregated via exact 1-exp-concave Fixed-Share Bayesian Wealth Aggregation.
- **`LogBarrierFTRLPortfolio`** (NeurIPS 2023 Alg. 2), **`CompositeCostLBFTRLPortfolio`** (exact composite L1 turnover + log-barrier 1D Newton), **`VolumetricBarrierFTRLPortfolio`** (Vaidya barrier VB-FTRL, *Math. of Operations Research* 2025), **`SoftBayesPortfolio`**, **`DampedOnlineNewtonPortfolio`**, **`TsallisINFPortfolio`** (1/2-Tsallis-INF with Maximal Coupling), and **`AdaHedgeMetaPortfolio`** (`fixed_share_adahedge` active in default suite; unmixed `adahedge_meta` and `lb_ons` retained as library-only ablation classes to maintain the strict `K=31` suite cap).

### Composable Risk Overlays, Classical Simplex OCO & Bandits (`src/model/overlays.py`, `src/model/portfolio_oco.py`, `src/model/follow_the_regularized_leader.py`, `src/model/epsilon_greedy.py`)
- **`EDetectorRiskOverlay`** (opt-in ticker-agnostic sequential changepoint de-risking wrapper powered by `e-CUSUM`/`e-SR` correlation-flip & volatility-break e-detectors), **`TurnoverRegularizedPortfolio`** (exact L1-L2 and L1-KL no-trade zones), **`AdaptiveConformalRiskPortfolio`** (DtACI Conformal VaR & CVaR, Gibbs & Candès, JMLR 2024), **`RiskManagedPortfolio`** (vol targeting + net-cost/RF-synchronized drawdown circuit breaker), **`FollowTheRegularizedLeader`** (`FTRL_PROXIMAL`, `RDA`, `XIAO_RDA`, `FOBOS`), **`SimplexFTRLPortfolio`**, **`ExponentiatedGradientPortfolio`**, **`FollowTheLeaderPortfolio`** (`best_asset` & Cover 1984 `simplex` BCRP), and **`EpsilonGreedyPortfolio`**.

## Data, Methodology & Bias Disclosures

- **20-Year Cross-Asset ETF Panel (`src/data/CSV/modern_regimes_etfs.csv`):** Committed 20-year daily adjusted-close panel (`2007-01-03 → 2026-12-04`, `5,012` return observations) covering 9 liquid cross-asset ETFs (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, DBC, VNQ`) with daily 3-month Treasury yield (`^IRX` / FRED `DTB3`). Refreshable via `scripts/fetch_modern_etfs.py` (`--universe core_9|sector_11|global_macro_15`).
- **Legacy Equity Caches (`src/data/JSON/`) & Synthetic Stress Generator (`src/data/synthetic.py`):** 16 historical equities intersected to exact trading calendars (`increasing`, `mixed`, `big`) plus a deterministic 4-regime 660-day multi-asset synthetic stress benchmark for offline CI testing.
- **Honest Methodology & Bias Disclosures:**
  1. **Retrospective ETF Survivorship & Selection Bias:** The 9 ETFs in `core_9` were selected retrospectively with knowledge that they survived and remained highly liquid through 2026. While all portfolio weights and risk parameters are computed strictly causally day-by-day, universe-level CAGR reflects survivorship and modern ETF composition.
  2. **Long-Short Borrow, Margin & Liquidity Disclosures:** `ls_tsmom` models cash-collateralized bounded shorts ($\sum_i |w_i| \le 1.0$, $\sum_{w_i<0} |w_i| \le 0.50$, $w_i \ge -0.20$) with a constant `50 bps/yr` general-collateral ETF borrow fee (`CostModel.short_borrow_bps`) and zero cash-margin leverage; it does not simulate hard-to-borrow locate recalls, prime-brokerage short-rebate haircuts, or intraday margin calls.
  3. **`DBC` Commodity ETF Structure:** `DBC` is a K-1 partnership commodity-futures ETF whose Yahoo Finance adjusted-close series reflects cash distributions and underlying futures roll yield, not spot commodity storage costs or investor-level tax drag.
  4. **1-Day Prior-Close Risk-Free Alignment:** Daily cash yields are aligned strictly to prior-close T-bill rates (`rf_raw[:-1]`) and propagated via `set_cash_daily_return(rf_t)` strictly *after* day-$t$ weight selection so cash-holding strategies never observe same-day yield movements ahead of trade execution.
  5. **Stateful Online-Learner CSCV vs. Embargoed Walk-Forward CV:** Because online learners retain cross-block internal state across sequential updates, `CSCV PBO` evaluates temporal rank stability of realized out-of-sample returns rather than stateless re-training; `src/reporting/walk_forward.py` complements CSCV with strict **Selection-Cutoff Embargoed Walk-Forward CV** (enforcing an explicit 21-day selection embargo and exact drifted-weight linear/nonlinear turnover costs on every fold switch).

## CLI Usage, Factor Attribution, Walk-Forward CV, Web Explorer & Charts

Run all 4 calendar-aligned benchmark datasets across all 31 strategies (`--suite all` default, or `--suite legacy` for the original 13):

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Run **CSCV PBO & guarded MinBTL** (`--pbo-report`), **Embargoed Walk-Forward CV** (`--walk-forward-report`), **Newey-West HAC Factor Attribution** (`--attribution-report`), **nonlinear AUM/ADV capacity curves** (`--capacity-report`), or multi-bps cost sweeps without writing files:

```bash
python3 -m src.cli --dataset modern_regimes --cost-bps 10 --pbo-report --walk-forward-report --attribution-report --capacity-report --no-write
python3 -m src.cli --dataset modern_regimes --cost-bps 10 --walk-forward-report --wf-train-days 504 --wf-test-days 252 --wf-embargo-days 21 --wf-metric sharpe --no-write
python3 -m src.cli --dataset big --cost-sweep 0,10,25,50 --mc-trials 500 --no-write
```

Run an institutional microstructure & execution-lag ablation (volatility-scaled half-spread, square-root impact at 2% AUM/ADV participation, 1-day execution lag, custom short-borrow fee):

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

Regenerate the lossless `schema_version: 4` per-bps lazy-streaming JSON bundle powering the interactive web explorer (`web/data/manifest.json`, split `ds_<id>_meta.json` + on-demand `ds_<id>_bps<B>.json` carrying exact integer `log_bps_delta` traces & compact Walk-Forward CV fold ledgers, adaptive bi-weekly/tri-weekly `delta_permille` `weights_<id>.json` with signed L/S weights & per-regime causal Euler risk budgets, and lazy `factors_<id>.json` excess factor matrices verified against fail-closed byte budgets):

```bash
python3 -m src.reporting.export_web_data
```

Preview the zero-build ES-module interactive web explorer (`web/app.js` + `web/js/{math,charts,quant_lab}.js`) locally with `python3 -m http.server -d web 8080`. It supports **7 views**, **Canvas2D min-max pixel-bucket downsampling** for 60fps 20-year scrubbing, **sanitized shareable URL deep-links** (with an iframe-safe **`Share`** button that strips `embed=1`), and **`?embed=1&theme=dark|light`** responsive hosting:
1. **`Return`** — toggles between **`Cumulative Wealth`** and log-scale **`Alpha E-Process (W / W_EW)`** with Ville $\alpha=0.05$ ($E=20\times$) and $\alpha=0.01$ ($E=100\times$) thresholds
2. **`Drawdown`** — underwater drawdown curves with `L/S TSMOM`, `TSMOM`, & Conformal Risk shading & `-15%` DD brake
3. **`63d Sharpe`** — rolling 63-day annualized excess-return Sharpe ratios (using causal `rf_ann_bps_delta` when available)
4. **`Allocation`** — toggles between **`Weights Timeline`** (supporting diverging stacked Long `> 0%` / Short `< 0%` sleeves with dashed Net Exposure line for Long-Short strategies alongside Top-6 + Other + Cash for long-only strategies) and signed causal 63d-EWMA **`Risk Budget (Euler)`** comparing signed Capital Share % vs. signed Euler Risk Contribution % across regimes (displaying Gross / Net / Free Cash, Diversification Ratio, and preserving negative hedging contributions)
5. **`Risk-Return`** — interactive volatility vs. CAGR bubble frontier with DSR & `E-Val / q(eBH)` tooltips
6. **`Metrics`** — sortable 14-column table including `E-Val` with `q(eBH)` badges/tooltips (scrollable sticky-header capped in `?embed=1` mode)
7. **`Quant Lab v4`** — six interactive client-side research workbenches across 5 compact single-row tabs:
   - **`Blend`** — interactive 2–4 strategy composer (`v7 Triad`, `All-Weather`, `Equal 3-Way` presets) with auto-normalized sliders and Daily Rebal vs. Buy & Hold synthesis
   - **`Stress`** — Stationary Block-Bootstrap Stress Fan (Politis & Romano 1994, 200 paired geometric-block paths with `P(Beat EW)` and `P(MaxDD > 20%)` readouts)
   - **`PBO & WF`** — inline sub-toggle between:
     - **`Corr & PBO`** — live **Ward-Clustered Strategy Correlation Matrix** (`Preset` in-cell numbers & `All 31` crosshair overview) paired with exact **$S=10$ (`252` splits) CSCV PBO Logit Histogram** (excluding `"Long-Short"` from the `"Fully-Invested OPS"` filter)
     - **`Walk-Fwd`** — interactive **Embargoed Walk-Forward CV OOS Curve** spliced losslessly from compact fold ledgers with selectable metric (`Sharpe | Calmar | Return`) and window (`Expanding | Rolling`), shaded fold-winner bands, real boundary switch-cost diamonds, and IS→OOS decay readouts (`ql=walk_forward&wfmetric=...&wfwin=...`)
   - **`Shocks`** — **Multi-Regime Crisis Scorecard** comparing Active Custom Blend, Equal-Weight, and v7 crisis cohort (`L/S TSMOM`, `TSMOM`, `BOCPD-Schur`, `Contextual Meta`, `Block-RAM`) across every crisis window on **Net Return %**, **Max Drawdown %**, or **Excess Sharpe**
   - **`Factors`** — **Lazy-Loaded Live Newey-West HAC Factor Attribution** (0 B fetched on initial load; fetches `factors_<id>.json` only on demand) decomposing any of the 31 strategies **or the live `★ Active Custom Blend`** across any brushed/preset crisis window (`2008 GFC`, `2020 COVID`, `2022 Rates`, `2023–26 AI`) with selectable NW Lag (`Auto | 0 (HC1) | 5d | 10d | 21d`), arithmetic Return Waterfall (`α + Σ β_k·E[f_k] ≡ Excess/yr`), and Factor Betas `± 95%` HAC confidence whiskers (`ql=factors&fstrat=<id>|__custom_blend__&nwlag=...`)

## Evaluation Metrics, Attribution, Overfitting Audits & Walk-Forward CV (`src/reporting/`)

- **Performance & Friction (`metrics.py`):** Net & gross cumulative returns, CAGR, annualized volatility, excess-return Sharpe & Sortino (scalar or daily time-varying prior-close RF), Max Drawdown, Calmar, historical 95% VaR & CVaR, drifted one-way turnover, transaction-cost + short-borrow drag, and regret vs. best single asset
- **Factor Attribution (`attribution.py`):** Pure-stdlib excess-return OLS with diagonal-equilibrated Gauss-Jordan inversion and exact symmetrized Bartlett Newey-West HAC covariance (`auto` lag $\lfloor 4(T/100)^{2/9} \rfloor$ or explicit override), supporting 4-factor tradable macro ETFs (`SPY`, `TLT`, `GLD`, `DBC`) on `modern_regimes` and strictly causal zero-lookahead 3-factor style proxies (`MKT`, `TREND`, `LOWVOL`) on equity universes, with cross-language `< 1e-10` Python↔JS parity
- **Embargoed Walk-Forward CV (`walk_forward.py`):** Single-pass $O(KT)$ Selection-Cutoff Embargo Walk-Forward CV (`expanding` or `rolling` windows, `sharpe|calmar|return` selection metric, exact drifted-weight fold-switch turnover cost repricing under linear or nonlinear `CostModel`, Top-$M$ equal-weight ensemble option, and minimum-horizon guard)
- **Backtest Overfitting (`overfitting.py`):** Exact $O(S)$ mean-shifted sufficient-statistic **CSCV PBO** (Bailey, Borwein, López de Prado & Zhu, 2017) with tie-averaged IS winners, symmetric $(K+1)$ mid-rank logits, zero-centered histogram bins, `min_obs >= 200` guard, and guarded **Minimum Backtest Length (`MinBTL`)** with Bailey non-normal + Lo AR(1) variance inflation
- **Microstructure Capacity (`capacity.py`):** Nonlinear `CostModel` sweep across AUM/ADV participation grids and execution lags (`0d`/`1d`) with `> 10%` single-day participation warnings and breakeven AUM/ADV thresholds
- **Anytime-Valid Numeraire E-Processes, `e-BH` & Sequential E-Detectors (`evalues.py`):** Exact nonnegative test supermartingale on relative excess returns $Y_s = (1+r_s^{\text{strat}})/(1+r_s^{\text{EW}}) - 1 > -1$ under $H_0^{\text{num}}$, Wang & Ramdas arbitrary-dependence `e-BH` FDR $q$-values, secondary 5-day block conditional-symmetry diagnostic, plus log-space convex-mixture `e-CUSUM` and `e-SR` sequential changepoint detectors (`correlation_flip_e_detector`, `volatility_break_e_detector`) with guaranteed $\text{ARL}_0 \ge A$
- **Classical Multiple Testing (`metrics.py`):** Newey-West HAC Bartlett-kernel paired $t$-test vs. Equal-Weight, BH / BY FDR $q$-values, correlation-adjusted Deflated Sharpe Ratio (`DSR` with $N_{\text{eff}} = K^2 / \sum_{i,j} \rho_{ij}^2$), and fast multi-bps empirical Monte Carlo random-choice $p$-values

## Development & Verification

```bash
ruff check src tst scripts
mypy src tst scripts
node --check web/app.js web/js/*.js
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500 --pbo-report --walk-forward-report --attribution-report --no-write
```

## License

See [LICENSE](LICENSE).