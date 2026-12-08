# Spectral Market Regime & Eigenportfolio Engine
Math 2BL, Foothill College. Eigendecomposition/SVD of stock-return correlation matrices:
regime indicators, Marchenko-Pastur denoising, walk-forward min-variance backtest.

## Run
    pip install -r requirements.txt
    python scripts/fetch_prices.py     # real data -> data/prices.csv (run on your own machine)
    # set data.source: csv in config.yaml
    python -m pytest -q                # verification tests
    python run.py                      # figures/ + backtest table

Default config uses SYNTHETIC data (pipeline testing only). Never cite synthetic results as market evidence.

## Verification (tests/test_core.py)
eigh = SVD eigenvalues; matches sklearn PCA; Q orthogonal and reconstructs C; trace = N;
denoised matrix PSD with unit diagonal; pure noise stays under the MP edge; weights sum to 1 and are >= 0;
no-lookahead test (corrupting future data leaves earlier portfolio returns unchanged).
