"""Investigate why mp_denoised has higher realized vol than sample and ledoit_wolf.
Usage: python scripts/investigate_vol.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import yaml, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_returns
from src.denoise import eigenvalue_counts_rolling

root = pathlib.Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(root / "config.yaml")); np.random.seed(cfg["seed"])
R = load_returns(cfg)
window, rebalance = cfg["estimation_window"], cfg["rebalance_every"]

# Step 1: eigenvalues above the MP edge at each rebalance
counts = eigenvalue_counts_rolling(R, window, rebalance)
print(f"eigenvalues above MP edge per rebalance: n={len(counts)}, "
      f"mean={counts.mean():.3f}, min={counts.min()}, max={counts.max()}")
