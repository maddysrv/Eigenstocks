"""Investigate why mp_denoised has higher realized vol than sample and ledoit_wolf.
Usage: python scripts/investigate_vol.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import yaml, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_returns
from src.spectral import corr_matrix, eig_decomp
from src.denoise import eigenvalue_counts_rolling, mp_edge_market_mode_removed
from src.backtest import walk_forward, vol_calibration, estimators_extended

root = pathlib.Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(root / "config.yaml")); np.random.seed(cfg["seed"])
R = load_returns(cfg)
window, rebalance = cfg["estimation_window"], cfg["rebalance_every"]

# Step 1: eigenvalues above the MP edge at each rebalance
counts = eigenvalue_counts_rolling(R, window, rebalance)
print(f"eigenvalues above MP edge per rebalance: n={len(counts)}, "
      f"mean={counts.mean():.3f}, min={counts.min()}, max={counts.max()}")

# Step 2: eigenvalues above the market-mode-removed MP edge at each rebalance
X = R.values; T, N = X.shape
mm_counts = []
for t in range(window, T - rebalance + 1, rebalance):
    lam, _ = eig_decomp(corr_matrix(X[t-window:t]))
    edge = mp_edge_market_mode_removed(lam, window)
    mm_counts.append(1 + int((lam[1:] > edge).sum()))  # market mode always kept
mm_counts = np.array(mm_counts)
print(f"eigenvalues above market-mode-removed MP edge per rebalance: n={len(mm_counts)}, "
      f"mean={mm_counts.mean():.3f}, min={mm_counts.min()}, max={mm_counts.max()}")

# Step 3: walk-forward backtest across all variants, compare realized (annualized) vol
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
rets, table = walk_forward(R, window, rebalance, cfg["cost_bps"], estimators_fn=estimators_extended)
print("\nrealized annualized vol by variant:")
print(table["ann_vol"].sort_values())

# Step 4: predicted vs realized vol per estimator (all variants)
vc = vol_calibration(R, window, rebalance, estimators_fn=estimators_extended)
fig, ax = plt.subplots(figsize=(7, 7))
markers = ["o", "s", "^", "v", "D", "P", "*", "X"]
for i, (name, g) in enumerate(vc.groupby("estimator")):
    ax.scatter(g["predicted_vol"], g["realized_vol"], s=22, alpha=.6,
               marker=markers[i % len(markers)], label=name)
lim = float(pd.concat([vc["predicted_vol"], vc["realized_vol"]]).max()) * 1.05
ax.plot([0, lim], [0, lim], "crimson", ls="--", lw=1, label="perfect calibration")
ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted annualized vol", ylabel="Realized annualized vol",
       title="Volatility calibration by estimator")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(root / "figures" / "vol_calibration.png", dpi=160)
print("\nsaved figures/vol_calibration.png")

# Step 5: full table of realized vol, Sharpe, and max drawdown for all variants
print("\nfull variant comparison:")
print(table[["ann_vol", "sharpe", "max_drawdown"]].sort_values("ann_vol"))
