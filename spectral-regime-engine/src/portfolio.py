import numpy as np, cvxpy as cp
from sklearn.covariance import LedoitWolf

def sample_cov(R): return np.cov(np.asarray(R), rowvar=False)
def lw_cov(R): return LedoitWolf().fit(np.asarray(R)).covariance_

def min_var_long_only(S):
    n = S.shape[0]
    S = (S + S.T) / 2 + 1e-10 * np.eye(n)
    w = cp.Variable(n)
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S))), [cp.sum(w) == 1, w >= 0]).solve()
    w = np.clip(w.value, 0, None)
    return w / w.sum()

def equal_weight(n): return np.ones(n) / n
