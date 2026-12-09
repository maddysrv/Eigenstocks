import numpy as np
from .spectral import corr_matrix, eig_decomp

def mp_edge(N, T):
    return (1 + np.sqrt(N / T))**2

def denoise_corr(C, T):
    """Replace eigenvalues below the Marchenko-Pastur upper edge with their mean
    (trace preserved), rebuild, and rescale to unit diagonal."""
    N = C.shape[0]
    lam, Q = eig_decomp(C)
    keep = lam > mp_edge(N, T)
    lam2 = lam.copy()
    if (~keep).any():
        lam2[~keep] = lam[~keep].mean()
    Cd = (Q * lam2) @ Q.T
    d = np.sqrt(np.diag(Cd))
    return Cd / np.outer(d, d), int(keep.sum())

def denoised_cov(R, T=None):
    R = np.asarray(R); T = T or len(R)
    sd = R.std(0, ddof=1)
    Cd, k = denoise_corr(corr_matrix(R), T)
    return Cd * np.outer(sd, sd), k

def eigenvalue_counts_rolling(R, window=252, rebalance=21):
    """At each walk-forward rebalance (same windows walk_forward uses), count how many
    eigenvalues of that window's correlation matrix exceed the Marchenko-Pastur edge."""
    X = np.asarray(R); T, N = X.shape
    counts = []
    for t in range(window, T - rebalance + 1, rebalance):
        lam, _ = eig_decomp(corr_matrix(X[t-window:t]))
        counts.append(int((lam > mp_edge(N, window)).sum()))
    return np.array(counts)
