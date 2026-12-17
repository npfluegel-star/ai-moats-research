"""Capability-model-free valuation engine for Part B (rebuilt after three failed reviews of the law-of-motion version).

Capability progress arrives at an observed rate v (ECI points / yr) from today until a further dE* points have
arrived (T* = dE*/v), then stops. Revenue responds to progress with theta_E (log-revenue per ECI point):
    R(t) = R_now * exp(g_R * min(t, T*)),       g_R = theta_E * v
Training spend grows at mu_S while progress continues, then drops to a maintenance level M:
    S(t) = S0 * exp(mu_S t)  (t < T*),   S(t) = M  (t >= T*)
Free cash flow FCF = (m - o) R - S.  Enterprise value = PV(FCF) at r, with the post-progress tail a perpetuity:
    EV = int_0^T* e^{-rt}[(m-o) R_now e^{g_R t} - S0 e^{mu_S t}] dt + e^{-r T*} [(m-o) R_now e^{g_R T*} - M] / r
Closed form throughout. No K scale, no logistic ceiling, no horizon artefact.
"""
import numpy as np


def _int_exp(a, r, T):
    """int_0^T e^{(a - r) t} dt, stable when a ~ r."""
    k = a - r
    if abs(k) < 1e-12:
        return T
    if k * T > 700:
        return np.inf
    return np.expm1(k * T) / k


def ev(R_now, m, o, S0, r, g_R, mu_S, T, M=0.0, tail_decay=0.0):
    """tail_decay = 0: progress stops INDUSTRY-WIDE at T*, so the lab keeps its revenue (perpetuity).
    tail_decay = delta > 0: only this lab stops; its post-T* revenue decays at delta as rivals keep advancing."""
    cm = m - o
    grow = cm * R_now * _int_exp(g_R, r, T) - S0 * _int_exp(mu_S, r, T)
    if g_R * T > 700:
        return np.inf if cm > 0 else -np.inf
    tail = np.exp(-r * T) * (cm * R_now * np.exp(g_R * T) / (r + tail_decay) - M / r)
    return grow + tail


def npv_training(R_now, m, o, S0, r, g_R, mu_S, T, H, M=0.0):
    """Break-even (V1): NPV over horizon H of the training programme vs no programme (no progress, no training).
    Incremental contribution (m - o)(R(t) - R_now) minus training spend S(t)."""
    t = np.linspace(0, H, 4001)
    R = R_now * np.exp(g_R * np.minimum(t, T))
    S = np.where(t < T, S0 * np.exp(mu_S * t), M)
    return float(np.trapezoid(np.exp(-r * t) * ((m - o) * (R - R_now) - S), t))


def solve_T(f, target, T_max=80.0, n=4001, T_min=0.0):
    """Smallest T in [T_min, T_max] with f(T) >= target (first crossing on a fine grid + bisection).
    Returns (T, status) with status in {'ok', 'at_zero', 'unreachable'}."""
    Ts = np.linspace(T_min, T_max, n)
    v = np.array([f(T) for T in Ts])
    ok = v >= target
    if ok[0]:
        return float(T_min), "at_zero"
    if not ok.any():
        return np.inf, "unreachable"
    i = int(np.argmax(ok))
    lo, hi = Ts[i - 1], Ts[i]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi), "ok"


def required_progress(inp, theta_E, v, mv, mu_S=0.45, M=0.0, T_max=80.0, tail_decay=0.0):
    """V2: ECI points of further progress (and years at v) at which EV = market value. Also reports whether the
    target is met on more than one interval of T (EV is hump-shaped when g_R < mu_S: more progress can destroy value)."""
    g = theta_E * v
    f = lambda T: ev(inp["R_now"], inp["m"], inp["o"], inp["S0"], inp["r"], g, mu_S, T, M, tail_decay)
    T, st = solve_T(f, mv, T_max)
    Ts = np.linspace(0, T_max, 2001)
    ok = np.array([f(x) >= mv for x in Ts])
    exits = int(np.sum(ok[:-1] & ~ok[1:]))
    T_exit = float(Ts[1:][ok[:-1] & ~ok[1:]][0]) if exits else np.inf
    return dict(dE=T * v if np.isfinite(T) else np.inf, years=T, status=st, upper_exit_years=T_exit)


def breakeven_progress(inp, theta_E, v, H, mu_S=0.45, M=0.0):
    """V1: minimum further ECI progress for training NPV >= 0 over H."""
    g = theta_E * v
    # T_min > 0: at T = 0 there is no programme and NPV = 0 trivially (bug caught on first run)
    T, st = solve_T(lambda T: npv_training(inp["R_now"], inp["m"], inp["o"], inp["S0"], inp["r"], g, mu_S, T, H, M), 0.0, H, T_min=0.02)
    return dict(dE=T * v if np.isfinite(T) else np.inf, years=T, status=st)


def implied_years_growth(inp, g_R, mv, mu_S=0.45, M=0.0, T_max=80.0):
    """C (reverse DCF): years of revenue growth at rate g_R that the market value implies (then zero growth)."""
    return solve_T(lambda T: ev(inp["R_now"], inp["m"], inp["o"], inp["S0"], inp["r"], g_R, mu_S, T, M), mv, T_max)


def npv_continue_vs_stop(R_now, m, o, S0, r, theta_E, v, mu_S, H, delta):
    """V1 (Part A enters here): NPV over H of continuing to train (capability progress at v, revenue response theta_E,
    training growing at mu_S) versus stopping (no training; the lab's revenue decays at the measured obsolescence
    rate delta as rivals overtake it)."""
    t = np.linspace(0, H, 4001)
    R_go = R_now * np.exp(theta_E * v * t)
    R_stop = R_now * np.exp(-delta * t)
    S = S0 * np.exp(mu_S * t)
    return float(np.trapezoid(np.exp(-r * t) * ((m - o) * (R_go - R_stop) - S), t))


def breakeven_theta(inp, v, H, mu_S, delta, th_max=0.5):
    """Minimum revenue response per ECI point at which continuing beats stopping. Returns (theta, status, npv_at_0)."""
    f = lambda th: npv_continue_vs_stop(inp["R_now"], inp["m"], inp["o"], inp["S0"], inp["r"], th, v, mu_S, H, delta)
    n0 = f(0.0)
    if n0 >= 0:
        return 0.0, "defence_alone", n0
    if f(th_max) < 0:
        return np.inf, "never", n0
    lo, hi = 0.0, th_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi), "ok", n0
