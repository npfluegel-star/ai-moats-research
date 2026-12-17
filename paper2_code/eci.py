"""Ground paper 1's capability units in Epoch's Capabilities Index (ECI).

Paper 1's law dK/dt = gamma (alpha C)^beta K^lambda (1-K/Kmax) - delta_K K has one free scale: rescaling K by s
is equivalent to rescaling gamma by s^(1-lambda). That scale is what made the lead half-life (Prompt 4) and theta
(Prompt 5) unidentified. We pin it by requiring the model's ln K path to reproduce the SHAPE of the observed ECI
frontier: ECI_frontier(t) = a + b * ln K(t; K_start), choosing K_start (the scale) to minimise squared error and
b, a by OLS. The fitted b converts ln K into ECI points, so capability growth, theta and runway are all
expressed against a measured index.
"""
import numpy as np
import pandas as pd

import config as CFG
import sys
sys.path.insert(0, str(CFG.ROOT))
from model.core import dK_dt, compute

P1 = dict(gamma=1.0, beta=0.45, delta=0.1, C0=1.0, mu=0.45, alpha=0.5)
START = pd.Timestamp("2023-01-01")


def frontier():
    d = pd.read_csv(CFG.BENCH_DIR / "epoch_capabilities_index" / "eci_scores.csv")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date", "eci"]).sort_values("date")
    d = d[d.date >= START - pd.DateOffset(years=1)]
    d["front"] = d.eci.cummax()
    f = d[d.date >= START].groupby("date").front.max().reset_index()
    f["t"] = (f.date - START).dt.days / 365.25
    return f


def lnK_path(t_eval, K_start, lam, T=None, dt=0.002, t0=0.0, Kmax=1e30):
    """ln(K/K_start) on t_eval; compute budget C(t0 + t) (t0 = years since paper-1's C0 epoch)."""
    T = T or float(np.max(t_eval)) + dt
    n = int(T / dt) + 1
    t = np.linspace(0, T, n)
    K = K_start
    out = np.empty(n); out[0] = 0.0
    for i in range(1, n):
        C = compute(t0 + t[i - 1], P1["C0"], P1["mu"])
        K = max(K + dt * dK_dt(K, P1["alpha"], C, P1["gamma"], P1["beta"], lam, P1["delta"], Kmax), 1e-12)
        out[i] = np.log(K / K_start)
    return np.interp(t_eval, t, out)


def calibrate(lam, grid=np.logspace(-2, 5, 71)):
    f = frontier()
    rows = []
    for Ks in grid:
        x = lnK_path(f.t.to_numpy(), Ks, lam)
        X = np.column_stack([np.ones_like(x), x])
        coef, res, *_ = np.linalg.lstsq(X, f.front.to_numpy(), rcond=None)
        e = f.front.to_numpy() - X @ coef
        rows.append(dict(K_start=Ks, a=coef[0], b=coef[1], sse=float(e @ e)))
    prof = pd.DataFrame(rows)
    best = prof.loc[prof.sse.idxmin()]
    # linear-trend benchmark (the shape the data actually has)
    A = np.column_stack([np.ones(len(f)), f.t])
    lin = np.linalg.lstsq(A, f.front.to_numpy(), rcond=None)
    e_lin = f.front.to_numpy() - A @ lin[0]
    return dict(best=best.to_dict(), profile=prof, frontier=f, eci_per_year_linear=float(lin[0][1]),
                sse_linear=float(e_lin @ e_lin))


NOW = pd.Timestamp("2026-12-10")


def state(lam):
    """Calibrated scale for lambda: start level at 2023-01-01, ECI points per unit ln K (b), and the model state
    today (K_now, t_now) from which runway is measured."""
    c = calibrate(lam)
    Ks, b = c["best"]["K_start"], c["best"]["b"]
    t_now = (NOW - START).days / 365.25
    lnk_now = float(lnK_path(np.array([t_now]), Ks, lam)[0])
    return dict(K_start=Ks, b=b, a=c["best"]["a"], t_now=t_now, K_now=Ks * np.exp(lnk_now),
                sse=c["best"]["sse"], sse_linear=c["sse_linear"], eci_per_year=c["eci_per_year_linear"],
                profile=c["profile"], frontier=c["frontier"])


def eci_frontier_at(date):
    f = frontier()
    return float(np.interp((pd.Timestamp(date) - START).days / 365.25, f.t, f.front))
