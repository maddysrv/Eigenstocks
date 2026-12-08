import numpy as np, pandas as pd

def make_synthetic(n_assets=60, n_days=2500, seed=42):
    """SYNTHETIC returns: market + sector factors + idiosyncratic noise, with two
    stress episodes where market volatility spikes (so correlation rises).
    For pipeline testing ONLY. Never report results from this as real-market evidence."""
    rng = np.random.default_rng(seed)
    n_sec = 6
    sector = rng.integers(0, n_sec, n_assets)
    beta = rng.uniform(0.6, 1.3, n_assets)
    vol_mult = np.ones(n_days)
    for s in (900, 1800):                       # stress episodes, 60 days each
        vol_mult[s:s+60] = 3.5
    m = rng.normal(0, 0.007, n_days) * vol_mult
    sf = rng.normal(0, 0.006, (n_days, n_sec))
    idio = rng.normal(0, 0.009, (n_days, n_assets))
    r = m[:, None] * beta + sf[:, sector] + idio
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(r, index=idx, columns=cols), vol_mult

def load_returns(cfg):
    d = cfg["data"]
    if d["source"] == "synthetic":
        return make_synthetic(d["n_assets"], d["n_days"], cfg["seed"])[0]
    px = pd.read_csv(d["csv_path"], index_col=0, parse_dates=True)
    return np.log(px).diff().dropna()
