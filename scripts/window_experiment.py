"""Compare sample/ledoit_wolf/mp_denoised across estimation_window in {126, 252, 504} on a
common evaluation period. Each window's walk-forward backtest otherwise starts its first
rebalance at a different calendar date (window days after the data starts), which confounds
window length with which historical period gets evaluated. Trimming the front of R by
(504 - window) rows makes every window's first rebalance land on the same date.
Usage: python scripts/window_experiment.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import yaml, numpy as np, pandas as pd
from src.data import load_returns
from src.backtest import walk_forward

root = pathlib.Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(root / "config.yaml")); np.random.seed(cfg["seed"])
R = load_returns(cfg)
N = R.shape[1]
windows = [126, 252, 504]
max_w = max(windows)

pd.set_option("display.float_format", lambda x: f"{x:.4f}")
rows = []
for w in windows:
    Rw = R.iloc[max_w - w:]
    _, table = walk_forward(Rw, w, 21, 5)
    for strategy in table.index:
        rows.append({"estimation_window": w, "N/T": round(N / w, 3), "strategy": strategy,
                     "ann_vol": table.loc[strategy, "ann_vol"],
                     "sharpe": table.loc[strategy, "sharpe"]})

out = pd.DataFrame(rows)
print(f"common evaluation period: first rebalance {R.index[max_w].date()} for every window\n")
print(out.to_string(index=False))
