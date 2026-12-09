import yaml, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_returns, make_synthetic
from src.spectral import *
from src.regimes import rolling_indicators, stress_flag, eigenvector_stability
from src.denoise import mp_edge
from src.backtest import walk_forward, vol_calibration

cfg = yaml.safe_load(open("config.yaml")); np.random.seed(cfg["seed"])
R = load_returns(cfg); T, N = R.shape
tag = "SYNTHETIC DATA" if cfg["data"]["source"] == "synthetic" else "REAL DATA"
print(f"[{tag}] T={T} N={N}")

# Step: spectrum + scree vs Marchenko-Pastur
lam, Q = eig_decomp(corr_matrix(R))
print("top-5 explained variance:", np.round(explained_variance(lam)[:5], 4))
print("MP edge:", round(mp_edge(N, T), 3), "| eigenvalues above edge:", int((lam > mp_edge(N, T)).sum()))
print("market-mode loadings same sign:", bool((np.sign(Q[:, 0]) == np.sign(Q[0, 0])).all()))
fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(range(1, 16), lam[:15], color="#3b6ea5")
ax.axhline(mp_edge(N, T), color="crimson", ls="--", label="Marchenko-Pastur upper edge")
ax.set(xlabel="Eigenvalue rank", ylabel="Eigenvalue of correlation matrix", title=f"Scree plot ({tag})"); ax.legend()
fig.tight_layout(); fig.savefig("figures/scree.png", dpi=160)

# Step: rolling regime indicator + eigenvector stability
ind = rolling_indicators(R, cfg["regime"]["short_window"])
ind["stress"] = stress_flag(ind["absorption"], cfg["regime"]["stress_quantile"])
stability = eigenvector_stability(R, cfg["regime"]["short_window"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax1.plot(ind.index, ind["absorption"], color="#3b6ea5", lw=1)
ax1.fill_between(ind.index, ind["absorption"].min(), ind["absorption"].max(), where=ind["stress"], color="crimson", alpha=.15, label="stress flag")
if cfg["data"]["source"] == "synthetic":
    vm = make_synthetic(N, T, cfg["seed"])[1]
    for s in np.where(np.diff(vm) > 0)[0]: ax1.axvline(R.index[s+1], color="k", ls=":", lw=1)
    ax1.plot([], [], "k:", label="true injected stress start")
ax1.set(ylabel="Absorption ratio λ1/Σλ", title=f"Rolling 60-day regime indicator ({tag})"); ax1.legend()
ax2.plot(stability.index, stability.values, color="#3b6ea5", lw=1)
ax2.set(ylabel="|cos sim| top eigenvector", ylim=(0, 1.02), title="Eigenvector stability (consecutive windows)")
fig.tight_layout(); fig.savefig("figures/regime.png", dpi=160)
print("share of days flagged stress:", round(float(ind["stress"].mean()), 3))

# Step: walk-forward backtest
rets, table = walk_forward(R, cfg["estimation_window"], cfg["rebalance_every"], cfg["cost_bps"])
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(table); table.to_csv("figures/backtest_table.csv")
fig, ax = plt.subplots(figsize=(9, 4))
(1 + rets).cumprod().plot(ax=ax, lw=1.2); ax.set(ylabel="Growth of $1", title=f"Walk-forward backtest, net of costs ({tag})")
fig.tight_layout(); fig.savefig("figures/backtest.png", dpi=160)

# Step: realized vs predicted volatility calibration
vc = vol_calibration(R, cfg["estimation_window"], cfg["rebalance_every"])
fig, ax = plt.subplots(figsize=(6, 6))
markers = {"sample": "o", "ledoit_wolf": "^", "mp_denoised": "s"}
for name, g in vc.groupby("estimator"):
    ax.scatter(g["predicted_vol"], g["realized_vol"], s=22, alpha=.6, marker=markers.get(name, "o"), label=name)
lim = float(pd.concat([vc["predicted_vol"], vc["realized_vol"]]).max()) * 1.05
ax.plot([0, lim], [0, lim], "crimson", ls="--", lw=1, label="perfect calibration")
ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted annualized vol", ylabel="Realized annualized vol",
       title=f"Volatility calibration by estimator ({tag})")
ax.legend(); fig.tight_layout(); fig.savefig("figures/vol_calibration.png", dpi=160)
