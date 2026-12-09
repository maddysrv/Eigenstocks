import numpy as np, pandas as pd
from .portfolio import *
from .denoise import denoised_cov, denoised_cov_market_mode_removed, denoised_cov_topk
from .metrics import summarize

def estimators():
    return {"sample": lambda W: sample_cov(W), "ledoit_wolf": lw_cov,
            "mp_denoised": lambda W: denoised_cov(W)[0]}

def estimators_extended():
    """estimators() plus the market-mode-removed MP edge variant and keep-top-k variants,
    for investigating mp_denoised's realized-vol behavior."""
    e = dict(estimators())
    e["mp_denoised_mm"] = lambda W: denoised_cov_market_mode_removed(W)[0]
    for k in (1, 3, 5, 10):
        e[f"topk_{k}"] = (lambda W, k=k: denoised_cov_topk(W, k))
    return e

def walk_forward(R, window=252, rebalance=21, cost_bps=5.0, estimators_fn=estimators):
    """At each rebalance day t, estimate on days [t-window, t) ONLY, hold for next `rebalance` days."""
    X = R.values; T, N = X.shape
    names = ["equal_weight"] + list(estimators_fn())
    rets = {k: [] for k in names}; turn = {k: [] for k in names}
    prev = {k: np.ones(N) / N for k in names}
    dates = []
    for t in range(window, T - rebalance + 1, rebalance):
        W = X[t-window:t]; H = X[t:t+rebalance]
        w = {"equal_weight": equal_weight(N)}
        for k, f in estimators_fn().items():
            w[k] = min_var_long_only(f(W))
        for k in names:
            tn = np.abs(w[k] - prev[k]).sum()
            r = H @ w[k]
            r[0] -= tn * cost_bps / 1e4
            rets[k].extend(r); turn[k].append(tn); prev[k] = w[k]
        dates.extend(R.index[t:t+rebalance])
    df = pd.DataFrame(rets, index=dates)
    table = pd.DataFrame({k: summarize(df[k], np.mean(turn[k])) for k in names}).T
    return df, table

def vol_calibration(R, window=252, rebalance=21, ppy=252, estimators_fn=estimators):
    """At each rebalance, each covariance estimator's predicted portfolio vol
    (sqrt(w'Sw), annualized) vs the realized vol of that portfolio's returns
    over the following holding period. Uses only past data at each step."""
    X = R.values; T, N = X.shape
    rows = []
    for t in range(window, T - rebalance + 1, rebalance):
        W = X[t-window:t]; H = X[t:t+rebalance]
        for name, f in estimators_fn().items():
            S = f(W)
            w = min_var_long_only(S)
            pred = np.sqrt(w @ S @ w) * np.sqrt(ppy)
            realized = (H @ w).std(ddof=1) * np.sqrt(ppy)
            rows.append({"date": R.index[t], "estimator": name,
                         "predicted_vol": pred, "realized_vol": realized})
    return pd.DataFrame(rows)
