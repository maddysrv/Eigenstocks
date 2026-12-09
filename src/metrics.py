import numpy as np
def summarize(r, turnover=None, ppy=252):
    r = np.asarray(r); eq = np.cumprod(1 + r)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    vol = r.std(ddof=1) * np.sqrt(ppy)
    ret = r.mean() * ppy
    return {"ann_return": ret, "ann_vol": vol, "sharpe": ret / vol if vol else np.nan,
            "max_drawdown": dd, "avg_turnover": turnover if turnover is not None else np.nan}
