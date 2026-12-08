import numpy as np

def standardize(R):
    R = np.asarray(R, float)
    return (R - R.mean(0)) / R.std(0, ddof=1)

def corr_matrix(R):
    Z = standardize(R)
    return Z.T @ Z / (Z.shape[0] - 1)

def eig_decomp(C):
    """Symmetric eigendecomposition, sorted descending. C = Q diag(lam) Q^T."""
    lam, Q = np.linalg.eigh(C)
    o = np.argsort(lam)[::-1]
    return lam[o], Q[:, o]

def svd_decomp(R):
    """SVD of standardized returns. Eigenvalues of C are s^2/(T-1)."""
    Z = standardize(R)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return s**2 / (Z.shape[0] - 1), Vt.T, U, s

def explained_variance(lam):
    return lam / lam.sum()
