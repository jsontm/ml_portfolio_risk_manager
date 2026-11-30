# Financial Portfolio Risk Manager

A zero-dependency (Python 3.10+ stdlib only) Online Convex Optimization (OCO) and multi-armed bandit portfolio allocation framework with strictly causal backtesting, transaction-cost accounting, institutional risk overlays, and statistical significance testing.

## Implemented Algorithms

### Online Linear Learners (`src/model/follow_the_regularized_leader.py`)
Zero-initialized, multi-feature online learners supporting `logistic`, `squared`, and `huber` losses with optional bias exemption:
- **FTRL-Proximal** (`"FTRL_PROXIMAL"`, alias `"OPG"`): McMahan et al. (2013), Algorithm 1.
- **AdaGrad-RDA** (`"RDA"`): Origin-centered Regularized Dual Averaging (Duchi et al. 2011; McMahan 2011 Table 1).
- **Xiao-RDA** (`"XIAO_RDA"`): Xiao (2010) Regularized Dual Averaging with $t\lambda_1$ threshold and $(\beta + \sqrt{t})/\alpha + t\lambda_2$ denominator.
- **FOBOS / OPGD** (`"FOBOS"`, alias `"OPGD"`): Duchi & Singer (2009) Forward-Backward Splitting (coinciding identically with `FTRL_PROXIMAL` when $\lambda_1 = \lambda_2 = 0$, per McMahan 2011 Theorem 4).

### Multi-Armed Bandit (`src/model/epsilon_greedy.py`)
- **Epsilon-Greedy** (Sutton & Barto Ch. 2.2 & 2.5): Isolated per-instance `random.Random(seed)`, uniform random argmax tie-breaking, strict `epsilon == 0` greedy boundary, optional initial exploration, `epsilon_decay`, and constant `step_size` updates for non-stationary return streams.

### Portfolio OCO & Risk Controls (`src/model/portfolio_oco.py`)
All strategies conform to the strictly causal `PortfolioStrategy` protocol (`select_weights()` runs before observing day $t$ returns; `update()` runs strictly afterward):
- **Exact Projections:** Euclidean simplex (`project_simplex`, Duchi et al. 2008), capped Euclidean simplex (`project_capped_simplex`), and capped entropic simplex (`project_capped_entropic_simplex`).
- **Benchmarks & OCO Strategies:**
  - `EqualWeightPortfolio` (1/N rebalanced benchmark)
  - `FollowTheLeaderPortfolio` (true unregularized `best_asset` and Cover 1984 `simplex` BCRP)
  - `SimplexFTRLPortfolio` (`entropic` and `euclidean` regularizers)
  - `ExponentiatedGradientPortfolio` (Helmbold et al. 1998)
  - `OnlineFeatureExtractor` (7 strictly causal features with online Welford z-scoring) + `FTRLPredictorPortfolio`
  - `EpsilonGreedyPortfolio`
- **Risk Overlay (`RiskManagedPortfolio`):**
  - Single-asset concentration cap (`max_weight`)
  - Realized volatility targeting into cash (`target_annual_vol`)
  - Drawdown circuit breaker with hysteresis recovery (`max_drawdown`, `drawdown_scale`)

## Data & API Configuration

Historical JSON caches for 16 tickers are bundled under `src/data/JSON/`. `AlignedStockDataset.from_tickers(...)` intersects exact trading calendars across all tickers, prefers `"5. adjusted close"` when present (falling back to `"4. close"`), and flags anomalous single-day moves exceeding 40% (e.g., unadjusted stock splits).

To download new tickers from Alpha Vantage:
1. Obtain a key from [alphavantage.co](https://www.alphavantage.co/).
2. Export it via environment variable (recommended):
   ```bash
   export ALPHAVANTAGE_API_KEY="your-real-key"
   ```
   Or copy `src/config/API_KEY.json.example` to `src/config/API_KEY.json` (git-ignored) and set `"API_KEY"`. Placeholder keys are rejected automatically.

## CLI Usage

Run all calendar-aligned benchmark datasets with 10 bps one-way transaction costs and 500 Monte Carlo random-choice trials:

```bash
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

Print machine-readable JSON output without modifying files on disk:

```bash
python3 -m src.cli --dataset increasing --cost-bps 10 --mc-trials 500 --no-write --json
```

Generated reports (headed CSV traces and `summary_report.json`) are written to `src/data/output/` (or `--output-dir`).

## Evaluation Metrics & Significance Tests (`src/reporting/metrics.py`)

- Net & gross cumulative returns, CAGR, annualized volatility, Sharpe, Sortino, Max Drawdown, Calmar, historical 95% VaR & CVaR
- Drifted one-way daily & annualized turnover and transaction-cost drag
- Regret vs. best single buy-and-hold stock
- Paired two-sided Student-$t$ test vs. Equal-Weight (exact regularized incomplete beta via Lentz continued fraction)
- Empirical one-sided p-value against a cost-adjusted Monte Carlo uniform random-choice baseline

## Development & Verification

```bash
ruff check src tst
mypy src tst
pytest -v
python3 -m src.cli --dataset all --cost-bps 10 --mc-trials 500
```

## License

See [LICENSE](LICENSE).