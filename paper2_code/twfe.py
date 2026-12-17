"""Two-way FE OLS with explicit dummies: exact HC3 (full hat matrix incl. FE) and CR1 clustered SEs.

Paper 1's p12 used iterative demeaning + an HC3 whose leverage ignored the FE; `paper1_hc3` reproduces
that formula for the replication gate only.
"""
import numpy as np
import pandas as pd
from scipy import stats


def design(df, xcols, fe=("model_name", "benchmark"), trend=False, extra=None):
    """Return y, X (regressors first), names. FE as dummies (first level of 2nd FE dropped).
    trend=True adds benchmark-specific linear trends in t_years (one per benchmark; the common
    trend is collinear with model FE since release date is constant within model)."""
    cols = list(xcols) + (list(extra) if extra else [])
    parts = [df[cols].to_numpy(float)]
    names = cols[:]
    d1 = pd.get_dummies(df[fe[0]], dtype=float)
    parts.append(d1.to_numpy()); names += [f"fe1:{c}" for c in d1.columns]
    d2 = pd.get_dummies(df[fe[1]], dtype=float).iloc[:, 1:]
    parts.append(d2.to_numpy()); names += [f"fe2:{c}" for c in d2.columns]
    if trend:
        b = pd.get_dummies(df["benchmark"], dtype=float)
        tt = b.to_numpy() * (df["t_years"].to_numpy()[:, None] - df["t_years"].mean())
        parts.append(tt); names += [f"trend:{c}" for c in b.columns]
    X = np.hstack(parts)
    # drop exactly collinear columns (e.g. trend of a benchmark whose models all share dates)
    keep = _independent_columns(X)
    return df["log_score"].to_numpy(float), X[:, keep], [names[k] for k in keep]


def _independent_columns(X, tol=1e-9):
    q, r = np.linalg.qr(X)
    diag = np.abs(np.diag(r))
    keep = list(np.where(diag > tol * diag.max())[0])
    # QR without pivoting can mis-flag; verify rank
    if np.linalg.matrix_rank(X[:, keep]) < len(keep):
        raise RuntimeError("collinearity handling failed")
    return keep


def fit(df, xcols, trend=False, extra=None, cluster="model_name"):
    y, X, names = design(df, xcols, trend=trend, extra=extra)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    ok = h < 1 - 1e-8                      # obs with h=1 have e=0 and carry no information
    u = np.where(ok, e / np.where(ok, 1 - h, 1), 0.0)
    meat = (X * u[:, None] ** 2).T @ X
    V_hc3 = XtX_inv @ meat @ XtX_inv
    g = df[cluster].to_numpy()
    G = len(np.unique(g))
    S = pd.DataFrame(X * e[:, None]).groupby(g).sum().to_numpy()
    # small-sample factor: FE nested within clusters (model FE when clustering by model) are excluded
    # from k, as in reghdfe; counting them inflated clustered SEs by ~20-30% (critic finding 10)
    k_nested = sum(nm.startswith("fe1:") for nm in names) if cluster == "model_name" else 0
    c = G / (G - 1) * (n - 1) / (n - (k - k_nested))
    V_cl = c * XtX_inv @ (S.T @ S) @ XtX_inv
    res = {}
    dof = n - k
    for j, nm in enumerate(names[: len(xcols) + (len(extra) if extra else 0)]):
        b = beta[j]
        se_h, se_c = np.sqrt(V_hc3[j, j]), np.sqrt(V_cl[j, j])
        tc_h = stats.t.ppf(0.975, dof)
        tc_c = stats.t.ppf(0.975, G - 1)
        res[nm] = dict(b=b, se_hc3=se_h, ci_hc3=(b - tc_h * se_h, b + tc_h * se_h),
                       se_cl=se_c, ci_cl=(b - tc_c * se_c, b + tc_c * se_c),
                       p_cl=2 * stats.t.sf(abs(b / se_c), G - 1))
    ss_tot_within = None
    return dict(coef=res, n=n, k=k, G=G, dof=dof, n_models=df["model_name"].nunique(),
                n_bench=df["benchmark"].nunique(), V_cl=V_cl, V_hc3=V_hc3, names=names, beta=beta)


def wald_equal(fitres, a, b, which="cl"):
    """Test coef[a] == coef[b] using the chosen covariance."""
    V = fitres["V_cl"] if which == "cl" else fitres["V_hc3"]
    i, j = fitres["names"].index(a), fitres["names"].index(b)
    d = fitres["beta"][i] - fitres["beta"][j]
    var = V[i, i] + V[j, j] - 2 * V[i, j]
    t = d / np.sqrt(var)
    dfree = fitres["G"] - 1 if which == "cl" else fitres["dof"]
    return dict(diff=d, se=np.sqrt(var), t=t, p=2 * stats.t.sf(abs(t), dfree))


# ── Paper 1 replication helpers ──────────────────────────────────────────────

def demean2(y, x, g1, g2, iters=500, tol=1e-12):
    y, x = y.copy(), x.copy()
    for _ in range(iters):
        y0, x0 = y.copy(), x.copy()
        for g in (g1, g2):
            for v in (y, x):
                m = pd.Series(v).groupby(g).transform("mean").to_numpy()
                v -= m
        if max(np.abs(y - y0).max(), np.abs(x - x0).max()) < tol:
            break
    return y, x


def paper1_hc3(df):
    """Exactly p12's estimator: scalar OLS on demeaned data, HC3 with leverage from demeaned x."""
    y, x = demean2(df["log_score"].to_numpy(float), df["log_frontier"].to_numpy(float),
                   df["model_name"].to_numpy(), df["benchmark"].to_numpy())
    b = (x @ y) / (x @ x)
    e = y - b * x
    h = x ** 2 / (x @ x)
    V = np.sum((e / (1 - h)) ** 2 * x ** 2) / (x @ x) ** 2
    return b, np.sqrt(V)
