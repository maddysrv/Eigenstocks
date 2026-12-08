# Spectral Market Regime & Eigenportfolio Engine
Math 2BL, Foothill College. Eigendecomposition/SVD of stock-return correlation matrices:
regime indicators, Marchenko-Pastur denoising, walk-forward min-variance backtest.

## Run
    pip install -r requirements.txt
    python scripts/fetch_prices.py     # real data -> data/prices.csv (run on your own machine)
    # set data.source: csv in config.yaml
    python -m pytest -q                # verification tests
    python run.py                      # figures/ + backtest table
    python scripts/sweep.py            # parameter sweep -> figures/sweep_table.csv

Default config uses SYNTHETIC data (pipeline testing only). Never cite synthetic results as market evidence.

## Verification (tests/test_core.py)
eigh = SVD eigenvalues; matches sklearn PCA; Q orthogonal and reconstructs C; trace = N;
denoised matrix PSD with unit diagonal; pure noise stays under the MP edge; weights sum to 1 and are >= 0;
no-lookahead test (corrupting future data leaves earlier portfolio returns unchanged).

## Results (real data: 74 tickers, 2015-01 to 2026-12, source=csv)

**Spectrum.** MP edge = 1.339 (N=74, T=3000). 7 eigenvalues sit above it; the top one
explains 36.3% of variance (top-5: 0.3631, 0.0731, 0.0544, 0.0280, 0.0272), and the market-mode
eigenvector loads with the same sign on every asset.

**Regime indicator.** Rolling 60-day absorption ratio flags 5.7% of days as stress. The clearest
spike sits at Feb-Apr 2020 (COVID crash, absorption ratio > 0.8); a second, smaller spike sits
in 2022. The eigenvector-stability companion plot (`figures/regime.png`, bottom panel) shows the
top eigenvector itself is usually near-constant between consecutive windows (|cos sim| ~ 1) with
occasional sharp drops (e.g. ~0.61 near 2017) that don't always coincide with an absorption spike —
the two indicators pick up different kinds of regime change.

**Backtest** (`estimation_window=252`, `rebalance_every=21`, `cost_bps=5`):

| strategy | ann_return | ann_vol | sharpe | max_drawdown | avg_turnover |
|---|---|---|---|---|---|
| equal_weight | 0.1199 | 0.1701 | 0.7047 | -0.3777 | 0.0000 |
| sample | 0.0871 | 0.1363 | 0.6391 | -0.3398 | 0.3535 |
| ledoit_wolf | 0.0847 | 0.1366 | 0.6200 | -0.3450 | 0.3109 |
| mp_denoised | 0.0715 | 0.1420 | 0.5034 | -0.3744 | 0.3040 |

**Parameter sweep** (`figures/sweep_table.csv`, 18 configs x 4 strategies, every config logged,
`estimation_window` in {126, 252, 504}, `rebalance_every` in {21, 63}, `cost_bps` in {0, 5, 10}):
`equal_weight` has the best Sharpe in 15 of 18 configs (mean 0.6734, range 0.6532-0.7047);
`ledoit_wolf` wins in 2 and `sample` in 1. Across the sweep, mean Sharpe is 0.5125 for
`ledoit_wolf`, 0.5078 for `sample`, and 0.4261 for `mp_denoised` — none of the covariance-based
min-variance strategies beats equal weighting on a risk-adjusted basis in this sample, and all
three trade away more of their return to turnover (mean turnover 0.47-0.54 per rebalance vs. 0
for equal weight) than they gain in volatility reduction.

**Volatility calibration** (`figures/vol_calibration.png`): predicted vol from each rebalance's
covariance estimate vs. realized vol over the following holding period. Most points cluster near
the diagonal, but every estimator badly underpredicts realized vol going into the 2020 shock
(points well above the diagonal) — the 252-day estimation window simply hadn't seen that regime yet.

## Limitations
- **Survivorship bias.** `scripts/fetch_prices.py` requested 81 tickers; 7 were dropped by the
  script's own `dropna` threshold (74 survived) and `yfinance` only serves currently-listed
  names, so the backtest never includes anything that was delisted or went bankrupt over
  2015-2026 — real-world returns and drawdowns would likely be worse.
- **Data source reliability.** Prices come from `yfinance` scraping Yahoo Finance, an unofficial,
  rate-limited source with no SLA; it can silently return gaps, adjusted-price revisions, or
  fail for a subset of tickers on any given run, so `data/prices.csv` is a snapshot, not a
  guaranteed-reproducible dataset.
- **Few crises in the sample.** ~11 years of data contains essentially one major market-wide
  crisis (COVID, 2020) and smaller episodes; conclusions about tail behavior, denoising benefits,
  or regime-indicator precision rest on a handful of stress events and should not be read as
  statistically robust out-of-sample evidence.
