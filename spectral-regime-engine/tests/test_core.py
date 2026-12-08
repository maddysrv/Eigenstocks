import numpy as np, pandas as pd, pytest
from src.data import make_synthetic
from src.spectral import *
from src.denoise import denoise_corr, mp_edge
from src.portfolio import min_var_long_only, sample_cov
from src.backtest import walk_forward
from sklearn.decomposition import PCA

R, _ = make_synthetic(30, 800, seed=1)

def test_eigh_matches_svd():
    lam_e, _ = eig_decomp(corr_matrix(R))
    lam_s, *_ = svd_decomp(R)
    assert np.allclose(lam_e, lam_s, atol=1e-8)

def test_reconstruction():
    C = corr_matrix(R); lam, Q = eig_decomp(C)
    assert np.allclose((Q * lam) @ Q.T, C, atol=1e-10)
    assert np.allclose(Q.T @ Q, np.eye(30), atol=1e-10)

def test_matches_sklearn_pca():
    p = PCA().fit(standardize(R))
    lam, _ = eig_decomp(corr_matrix(R))
    assert np.allclose(p.explained_variance_, lam, atol=1e-8)

def test_trace_equals_n():
    assert np.isclose(np.trace(corr_matrix(R)), 30)

def test_denoise_preserves_unit_diag_and_psd():
    Cd, k = denoise_corr(corr_matrix(R), len(R))
    assert np.allclose(np.diag(Cd), 1) and np.linalg.eigvalsh(Cd).min() > -1e-9 and k >= 1

def test_random_data_has_no_signal_above_mp_edge():
    Z = np.random.default_rng(0).normal(size=(2000, 50))
    lam, _ = eig_decomp(corr_matrix(Z))
    assert lam[0] < mp_edge(50, 2000) * 1.15

def test_weights_valid():
    w = min_var_long_only(sample_cov(R.values[:300]))
    assert np.isclose(w.sum(), 1) and (w >= -1e-9).all()

def test_no_lookahead():
    """Changing data AFTER the last rebalance's window must not change earlier returns' weights:
    corrupt the final block and verify all earlier portfolio returns are identical."""
    a, _ = walk_forward(R, 252, 21)
    R2 = R.copy(); R2.iloc[-60:] = R2.iloc[-60:] * 5 + 0.05
    b, _ = walk_forward(R2, 252, 21)
    n = len(a) - 63
    assert np.allclose(a.iloc[:n].values, b.iloc[:n].values)
