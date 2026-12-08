import numpy as np, pandas as pd
from .spectral import corr_matrix, eig_decomp

def rolling_indicators(R, window=60):
    """Per day: absorption ratio (lam1/sum), participation ratio, eigenvalue ratio.
    Uses only the `window` days ending at that day (no future data)."""
    X = np.asarray(R); out = []
    for t in range(window, len(X) + 1):
        lam, _ = eig_decomp(corr_matrix(X[t-window:t]))
        lam = np.clip(lam, 0, None)
        out.append((lam[0] / lam.sum(), lam.sum()**2 / (lam**2).sum()))
    idx = R.index[window-1:] if hasattr(R, "index") else None
    return pd.DataFrame(out, index=idx, columns=["absorption", "participation"])

def stress_flag(series, q=0.90, min_hist=250):
    """Stress if today's value exceeds the q-quantile of its OWN PAST (expanding, shifted)."""
    thr = series.shift(1).expanding(min_periods=min_hist).quantile(q)
    return series > thr
