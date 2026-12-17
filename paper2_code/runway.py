"""Implied-runway solver (Prompt 5).

Runway Y (years) = time for the industry frontier K(t) to reach Kmax/2 under paper 1's law of motion, i.e.
when the logistic term has halved capability growth. Kmax is internal; only Y is reported.

Lab cash flows ($bn/yr):
    R(t) = R0 (1+pi) (K/K0)^theta                                     revenue (recognized; theta calibrated per lab in run_p5)
    S(t) = S0 exp(mu t) (1 - K/Kmax)/(1 - K0/Kmax)                    training spend: grows with compute but
                                                                      scales down as the ceiling nears (the
                                                                      marginal product of training is ∝ 1 - K/Kmax)
    O(t) = o R(t)                                                      other opex (S&M, G&A, non-training R&D)
    FCF  = (m - o) R - S
V1 break-even:  NPV_train = int_0^H e^{-rt} [ (m - o)(R - R_frozen) - S ] dt >= 0   (R_frozen: K stays K0)
V2 valuation:   EV = int_0^H e^{-rt} FCF dt + e^{-rH} max(FCF(H), 0)/r  ==  market value
pi = lab's expected frontier premium = frontier-time share x average premium over a holding spell
(uses g, the release lead, and delta_eff from Prompt 4, which embeds delta, lambda_own, lambda_rival).
"""
import numpy as np
from functools import lru_cache

import firm_model as FM

P1 = dict(gamma=1.0, beta=0.45, delta=0.1, C0=1.0, mu=0.45, alpha=0.5, theta=0.5, phi=0.0)
# phi = 0 for FIRM revenue: paper 1's (1-alpha)C^phi term is planner welfare from inference compute; for a firm,
# inference compute is a serving cost already inside the gross margin, and with phi = 0.5 revenue grew 22.5%/yr with
# capability frozen, making value independent of runway and the terminal value infinite at r < 22.5%.
LOGK = np.linspace(np.log10(1.05), 12, 260)         # Kmax grid (log10); floor just above K0 = 1 so 'runway ~0' is reachable
T_SIM, N_SIM = 15.0, 1501


@lru_cache(maxsize=None)
def scale(lam):
    """ECI-calibrated present state (eci.py): K_now and the compute-time offset t_now."""
    import eci
    s = eci.state(lam)
    return s["K_now"], s["t_now"]


@lru_cache(maxsize=None)
def paths(lam):
    """K paths (normalised to K_now = 1) for every Kmax on the grid (Kmax = K_now * 10^LOGK); returns t,
    K-matrix, runway Y per Kmax. Starts from TODAY's ECI-calibrated state, not paper 1's arbitrary K0 = 1."""
    K_now, t_now = scale(lam)
    t = np.linspace(0, T_SIM, N_SIM)
    Ks, Ys = [], []
    for lk in LOGK:
        _, K = FM.frontier_path(T_SIM, K_now * 10 ** lk, lam, P1, alpha=P1["alpha"], n=N_SIM, K0=K_now, t0=t_now)
        K = K / K_now
        Ks.append(K)
        hit = np.nonzero(K >= 10 ** lk / 2)[0]
        Ys.append(t[hit[0]] if len(hit) else np.inf)
    return t, np.array(Ks), np.array(Ys)


def spell_premium(ell, g, delta_eff, spell_years):
    """Average log-price premium over a frontier-holding spell: mean of exp(g ell e^{-delta_eff a}) - 1."""
    a = np.linspace(0, spell_years, 200)
    return float(np.mean(np.exp(g * ell * np.exp(-delta_eff * a)) - 1))


def cashflows(inp, lam):
    t, Ks, Ys = paths(lam)
    comp = np.exp(P1["mu"] * t)                        # C(t)/C0
    base = inp["R0"] * (1 + inp.get("pi", 0.0)) * comp ** P1["phi"]
    R = base[None, :] * Ks ** P1["theta"]
    Kmax = (10 ** LOGK)[:, None]
    gap = np.clip(1 - Ks / Kmax, 0, None) / (1 - 1 / Kmax)
    S = inp["S0"] * np.exp(inp.get("mu_S", P1["mu"]) * t)[None, :] * gap
    return t, R, base, S, Ys


def _pv(t, x, r, H):
    m = t <= H + 1e-9
    w = np.exp(-r * t[m])
    return np.trapezoid(x[..., m] * w, t[m], axis=-1)


def npv_train(inp, lam):
    t, R, Rf, S, Ys = cashflows(inp, lam)
    return _pv(t, (inp["m"] - inp["o"]) * (R - Rf[None, :]) - S, inp["r"], inp["H"]), Ys


def ev(inp, lam, terminal=True):
    t, R, Rf, S, Ys = cashflows(inp, lam)
    fcf = (inp["m"] - inp["o"]) * R - S
    v = _pv(t, fcf, inp["r"], inp["H"])
    if terminal:
        iH = np.searchsorted(t, inp["H"])
        v = v + np.exp(-inp["r"] * inp["H"]) * np.maximum(fcf[:, iH], 0) / inp["r"]
    return v, Ys


def solve_runway(values, Ys, target):
    """Return the smallest runway Y (first crossing along the Kmax grid) with value >= target.
    Returns (Y, status): status 'ok', 'below_grid' (any runway >= ~0 suffices), 'unattainable'."""
    ok = values >= target
    if ok[0]:                                           # met even at the smallest ceiling on the grid
        return float(Ys[0]), "below_grid"
    if not ok.any():
        return np.inf, "unattainable"
    i = np.argmax(ok)                                   # first Kmax meeting target
    # linear interpolation in value between grid points i-1, i
    v0, v1, y0, y1 = values[i - 1], values[i], Ys[i - 1], Ys[i]
    if not np.isfinite(y1) or not np.isfinite(y0):
        return np.inf, f"ceiling non-binding within {T_SIM:.0f}y simulation (runway > {T_SIM:.0f}y)"
    w = (target - v0) / (v1 - v0) if v1 != v0 else 1.0
    return float(y0 + w * (y1 - y0)), "ok"


def runway_breakeven(inp, lam):
    v, Ys = npv_train(inp, lam)
    return solve_runway(v, Ys, 0.0)


def runway_valuation(inp, lam, market_value, terminal=True):
    v, Ys = ev(inp, lam, terminal)
    return solve_runway(v, Ys, market_value)


def kmax_for_runway(Y, lam):
    """Round-trip check: Kmax whose runway equals Y (interpolated on the grid)."""
    _, _, Ys = paths(lam)
    f = np.isfinite(Ys)
    return 10 ** np.interp(Y, Ys[f], LOGK[f])
