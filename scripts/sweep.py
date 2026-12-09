"""Parameter sweep over the walk-forward backtest. Logs every (estimation_window,
rebalance_every, cost_bps) config tried, for every estimator, with no cherry-picking.
Usage: python scripts/sweep.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import yaml, numpy as np, pandas as pd
from src.data import load_returns
from src.backtest import walk_forward

root = pathlib.Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(root / "config.yaml")); np.random.seed(cfg["seed"])
R = load_returns(cfg)

estimation_windows = [126, 252, 504]
rebalance_everys = [21, 63]
cost_bps_values = [0, 5, 10]

rows = []
for window in estimation_windows:
    for rebalance in rebalance_everys:
        for cost_bps in cost_bps_values:
            _, table = walk_forward(R, window, rebalance, cost_bps)
            for strategy, metrics in table.iterrows():
                row = {"estimation_window": window, "rebalance_every": rebalance,
                       "cost_bps": cost_bps, "strategy": strategy, **metrics.to_dict()}
                rows.append(row)
                print(row)

sweep = pd.DataFrame(rows)
sweep.to_csv(root / "figures" / "sweep_table.csv", index=False)
print(f"\n{len(sweep)} rows ({len(estimation_windows)}x{len(rebalance_everys)}x{len(cost_bps_values)} configs x "
      f"{sweep['strategy'].nunique()} strategies) saved to figures/sweep_table.csv")
