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
    python scripts/window_experiment.py  # common-period window comparison

Default config uses real data from `data/prices.csv`; synthetic data (`data.source: synthetic` in
config.yaml) is available for pipeline testing only — never cite synthetic results as market evidence.

## Verification (tests/test_core.py)
eigh = SVD eigenvalues; matches sklearn PCA; Q orthogonal and reconstructs C; trace = N;
denoised matrix PSD with unit diagonal; pure noise stays under the MP edge; weights sum to 1 and are >= 0;
no-lookahead test (corrupting future data leaves earlier portfolio returns unchanged).

## Results (real data: 74 tickers, 2015-01 to 2026-12, source=csv)

**Spectrum.** MP edge = 1.339 (N=74, T=3000). 7 eigenvalues sit above it; the top one
explains 36.3% of variance (top-5: 0.3631, 0.0731, 0.0544, 0.0280, 0.0272), and the market-mode
eigenvector loads with the same sign on every asset.

**Regime indicator.** Rolling 60-day absorption ratio flags 5.7% of days as stress, peaking at
0.796 on 2020-03-16 (COVID crash). Stress flags also appear in 2018, 2019, 2022, and 2025. The
first ~250 days of the series (through 2016-03-28) can't be flagged — `stress_flag`'s expanding
quantile needs `min_hist=250` observations before it activates — even though this warmup window
includes a real absorption spike around the Aug 2015 selloff (absorption rises from 0.415 on
2015-08-20 to 0.540 on 2015-08-24, peaking at 0.645 on 2015-09-15). The eigenvector-stability
companion plot (`figures/regime.png`, bottom panel) shows the top eigenvector itself is usually
near-constant between consecutive windows (|cos sim| ~ 1) with occasional sharp drops (e.g. ~0.61
near 2017) that don't always coincide with an absorption spike — the two indicators pick up
different kinds of regime change.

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
`ledoit_wolf`, 0.5078 for `sample`, and 0.4261 for `mp_denoised`. Trading costs are not the
explanation: at `estimation_window=252`, `rebalance_every=21`, raising `cost_bps` from 0 to 10
lowers Sharpe by only 0.026-0.032 across the three covariance-based strategies (`sample` 0.655 ->
0.623, `ledoit_wolf` 0.634 -> 0.606, `mp_denoised` 0.516 -> 0.490), and `equal_weight` already has
the best Sharpe (0.705) at `cost_bps=0`, before any cost is charged.

**Volatility calibration** (`figures/vol_calibration.png`): predicted vol from each rebalance's
covariance estimate vs. realized vol over the following holding period. Most points cluster near
the diagonal, but every estimator badly underpredicts realized vol going into the 2020 shock
(points well above the diagonal) — the 252-day estimation window simply hadn't seen that regime yet.

## Denoising investigation

`scripts/investigate_vol.py` investigates why `mp_denoised` has higher realized vol than `sample`
and `ledoit_wolf`. At `estimation_window=252`, `rebalance_every=21`: the standard MP edge keeps
3.977 eigenvalues on average per rebalance (range 3-6, n=130); a variant that removes the market
mode before computing the edge (`mp_denoised_mm`, edge computed on `N - lam[0]` instead of `N`)
keeps slightly more, 4.654 on average (same range 3-6). Comparing `mp_denoised`, `mp_denoised_mm`,
and keep-top-k variants for k in {1, 3, 5, 10} against `sample` and `ledoit_wolf`:

| strategy | ann_vol | sharpe | max_drawdown |
|---|---|---|---|
| sample | 0.1363 | 0.6391 | -0.3398 |
| ledoit_wolf | 0.1366 | 0.6200 | -0.3450 |
| topk_10 | 0.1395 | 0.5611 | -0.3537 |
| topk_5 | 0.1406 | 0.5224 | -0.3656 |
| mp_denoised_mm | 0.1414 | 0.5122 | -0.3741 |
| mp_denoised | 0.1420 | 0.5034 | -0.3744 |
| topk_3 | 0.1426 | 0.4765 | -0.3752 |
| topk_1 | 0.1465 | 0.6080 | -0.3331 |
| equal_weight | 0.1701 | 0.7047 | -0.3777 |

Plainly: **denoising did not reduce realized vol here.** Every denoised/top-k variant has higher
realized vol than the undenoised `sample` and `ledoit_wolf` estimators, and realized vol rises
roughly monotonically as fewer components are kept (topk_10 < topk_5 < mp_denoised_mm <
mp_denoised < topk_3), with `mp_denoised` keeping only ~4 of 74 eigenvalues on average. See
`figures/vol_calibration.png` for predicted-vs-realized vol across all variants.

Two **untested hypotheses** for why keeping fewer components raises realized vol, neither verified
beyond what's shown above: (1) discarding eigenvalues below the MP edge concentrates the min-variance
portfolio's weight onto fewer effective risk factors, reducing diversification against the noise
that was supposedly removed; (2) the MP edge is a static, in-sample threshold that doesn't adapt
within the 252-day estimation window, so weak-but-real factors near the edge get misclassified as
noise and dropped. Neither has been tested further in this codebase.

## Window experiment

`scripts/window_experiment.py` compares `sample`, `ledoit_wolf`, and `mp_denoised` at
`rebalance_every=21`, `cost_bps=5` across `estimation_window` in {126, 252, 504} (N=74 tickers
throughout). Naively run, each window's walk-forward backtest starts its first rebalance on a
different calendar date (whatever is `estimation_window` days after the data begins), which
confounds window length with which historical period gets evaluated. The table below trims the
front of the data per window (`R.iloc[504-w:]`) so every window's first rebalance lands on the
same date, **2017-01-04**:

| estimation_window | N/T | strategy | ann_vol | sharpe |
|---|---|---|---|---|
| 126 | 0.587 | equal_weight | 0.1739 | 0.6711 |
| 126 | 0.587 | sample | 0.1353 | 0.6701 |
| 126 | 0.587 | ledoit_wolf | 0.1354 | 0.6734 |
| 126 | 0.587 | mp_denoised | 0.1407 | 0.5355 |
| 252 | 0.294 | equal_weight | 0.1739 | 0.6711 |
| 252 | 0.294 | sample | 0.1397 | 0.5775 |
| 252 | 0.294 | ledoit_wolf | 0.1400 | 0.5586 |
| 252 | 0.294 | mp_denoised | 0.1455 | 0.4350 |
| 504 | 0.147 | equal_weight | 0.1739 | 0.6711 |
| 504 | 0.147 | sample | 0.1441 | 0.3651 |
| 504 | 0.147 | ledoit_wolf | 0.1439 | 0.3890 |
| 504 | 0.147 | mp_denoised | 0.1525 | 0.2874 |

Honest takeaway: on this common evaluation period, Sharpe still falls sharply as the estimation
window grows (roughly halves from window=126 to window=504 for every covariance-based strategy),
and at window=126, `sample` (0.6701) and `ledoit_wolf` (0.6734) roughly tie `equal_weight`
(0.6711) — `mp_denoised` (0.5355) does not, and remains the worst of the three at every window.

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
