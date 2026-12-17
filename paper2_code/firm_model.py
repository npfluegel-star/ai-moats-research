"""Firm (single-lab) version of paper 1's model.

Capability law of motion = paper 1's (model/core.py dK_dt) with the frontier term split, for the lab K and
a symmetric rival R (the rival's own exponent applies to R, its rival exponent to K):
    dK/dt = gamma (alpha C)^beta * K^lambda_own * R^lambda_rival * (1 - K/Kmax) - delta_K K
    dR/dt = gamma (alpha C)^beta * R^lambda_own * K^lambda_rival * (1 - R/Kmax) - delta_K R
The log lead l(t) = ln K - ln R is SIMULATED from this system (lead_path). Linearised, dl/dt ~ -A F^(lambda-1)
(1 + lambda_rival - lambda_own) l: a lead decays monotonically and never changes sign; lambda_own slows
the decay, lambda_rival speeds it. (An earlier discrete map l' = (lambda_own - lambda_rival) l was
inconsistent with this law and produced a spurious sign flip - independent critic finding 1.)

Revenue: log price premium over the commodity price = g * l * exp(-delta * a) for a model of age a with
lead l at release (g = price-capability gradient, delta = premium obsolescence from Prompt 3).
Values are in units of the lab's base (parity) gross profit per year.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.core import dK_dt, compute   # paper 1's law of motion (reused, not modified)


def direct_value(ell, g, delta, r, horizon=np.inf):
    """PV of the price premium of one model with release lead `ell`, held for `horizon` years."""
    f = lambda a: np.exp(-r * a) * (np.exp(g * ell * np.exp(-delta * a)) - 1.0)
    return quad(f, 0, horizon, limit=200)[0]


P1 = dict(gamma=1.0, beta=0.45, delta=0.1, C0=1.0, mu=0.45, alpha=0.5, K_max=1e6)


def lead_path(ell0, lam_own, lam_rival, T=30.0, dt=0.01, params=P1, K_level=1.0, t0=0.0):
    """Simulate the two-lab system from a log lead ell0 around capability level K_level, compute at C(t0).
    Returns t, l(t). K_level/t0 = 1/0 is paper 1's arbitrary normalisation; eci.py supplies calibrated values."""
    n = int(T / dt) + 1
    t = np.linspace(0, T, n)
    K, R = K_level * np.exp(ell0 / 2), K_level * np.exp(-ell0 / 2)
    out = np.empty(n); out[0] = ell0
    g, b, dk, a, km = params["gamma"], params["beta"], params["delta"], params["alpha"], params["K_max"]
    for i in range(1, n):
        C = params["C0"] * np.exp(params["mu"] * (t0 + t[i - 1]))
        base = g * (a * C) ** b
        dK = base * K ** lam_own * R ** lam_rival * max(1 - K / km, 0) - dk * K
        dR = base * R ** lam_own * K ** lam_rival * max(1 - R / km, 0) - dk * R
        K, R = max(K + dt * dK, 1e-12), max(R + dt * dR, 1e-12)
        out[i] = np.log(K / R)
    return t, out


def total_value(ell, g, delta, r, lam_own, lam_rival, tau, T=30.0):
    """PV of the lab's premium stream when it sells its NEWEST model: generation k (released at k*tau)
    carries the simulated capability lead l(k*tau); within its window its premium decays at delta.
    premium(t) = exp(g * l(k tau) * exp(-delta (t - k tau))) - 1,  t in [k tau, (k+1) tau)."""
    t, l = lead_path(ell, lam_own, lam_rival, T)
    k = np.arange(int(T / tau))
    lk = np.interp(k * tau, t, l)
    a = np.linspace(0, tau, max(41, int(60 * tau * max(delta, 1.0)) + 1))   # adaptive: fine grid for long windows
    prem = np.exp(g * lk[:, None] * np.exp(-delta * a)[None, :]) - 1.0
    disc = np.exp(-r * (k[:, None] * tau + a[None, :]))
    return float(np.trapezoid(prem * disc, a, axis=1).sum())


def continuation_value(ell, g, delta, r, lam_own, lam_rival, tau, T=30.0):
    """CV = value of the newest-model premium stream minus the no-continuation benchmark, in which the
    current model's premium simply decays at delta forever (no later generation inherits the lead)."""
    return total_value(ell, g, delta, r, lam_own, lam_rival, tau, T) - direct_value(ell, g, delta, r)


def carried_fraction(ell, lam_own, lam_rival, tau):
    """Share of a lead still present one generation later: l(tau)/l(0)."""
    t, l = lead_path(ell, lam_own, lam_rival, T=max(tau * 2, 0.05))
    return float(np.interp(tau, t, l) / ell)


def value_of_holding(t_years, ell, g, delta, r, lam_own, lam_rival, tau):
    """Value of holding the frontier for t years = direct harvest over [0, t] + continuation value."""
    return dict(direct=direct_value(ell, g, delta, r, t_years),
                continuation=continuation_value(ell, g, delta, r, lam_own, lam_rival, tau))


def effective_delta(ell, g, delta, r, lam_own, lam_rival, tau):
    """delta_eff: the single-model decay rate whose premium stream has the same PV as the full stream
    (direct + continuation): D(ell; delta_eff) = total_value. Returns (delta_eff, CV/D)."""
    D = direct_value(ell, g, delta, r)
    V = total_value(ell, g, delta, r, lam_own, lam_rival, tau)
    h = lambda d: direct_value(ell, g, d, r) - V
    lo, hi = 1e-4, 500.0
    if h(lo) < 0:
        return lo, (V - D) / D
    if h(hi) > 0:
        return hi, (V - D) / D
    return brentq(h, lo, hi, xtol=1e-6), (V - D) / D


# ── Industry frontier path (paper 1 law of motion, used by the runway solver) ──
def frontier_path(T, K_max, lam_total, params, alpha=0.5, n=2001, K0=1.0, t0=0.0):
    """Euler-integrate paper 1's dK_dt for the industry frontier at parity, starting at level K0 with the compute
    budget at C(t0) (ECI-calibrated start: eci.py). params needs gamma, beta, delta, C0, mu."""
    t = np.linspace(0, T, n)
    K = np.empty(n); K[0] = K0
    dt = t[1] - t[0]
    for i in range(1, n):
        C = compute(t0 + t[i - 1], params["C0"], params["mu"])
        K[i] = max(K[i - 1] + dt * dK_dt(K[i - 1], alpha, C, params["gamma"], params["beta"],
                                         lam_total, params["delta"], K_max), 1e-12)
    return t, K
