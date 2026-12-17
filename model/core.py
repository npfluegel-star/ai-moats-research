import numpy as np
from scipy.integrate import odeint

# Default parameters
PARAMS = dict(
    gamma   = 1.0,
    beta    = 0.45,    # restored — Kaplan/Chinchilla scaling law estimate
    lambda_ = 0.95,    # updated — empirically estimated from Epoch AI data
    delta   = 0.1,
    A       = 1.0,
    theta   = 0.5,
    phi     = 0.5,
    mu      = 0.45,    # Kaplan/Chinchilla model parameter — empirical FLOP growth (µ≈1.37) measures physical compute scale, not this normalised rate
    C0      = 1.0,
    K_max   = 1e6,     # logistic ceiling — non-binding at baseline, well-posedness guard for λ≥1
    T       = 10.0,
    rho     = 0.05,
)


def compute(t, C0, mu):
    return C0 * np.exp(mu * t)


def dK_dt(K, alpha, C, gamma, beta, lambda_, delta, K_max):
    meta    = max(alpha * C, 0.0)
    ceiling = max(1.0 - K / K_max, 0.0)
    return gamma * (meta ** beta) * (K ** lambda_) * ceiling - delta * K


def dW_dt(K, alpha, C, A, theta, phi):
    obj = (1.0 - alpha) * C
    if obj < 0:
        obj = 0.0
    return A * (K ** theta) * (obj ** phi)


def _odes(state, t, alpha, params):
    K, W = state
    C = compute(t, params["C0"], params["mu"])
    K = max(K, 1e-12)

    dK = dK_dt(K, alpha, C, params["gamma"], params["beta"],
               params["lambda_"], params["delta"], params["K_max"])
    dW = dW_dt(K, alpha, C, params["A"], params["theta"], params["phi"])
    return [dK, dW]


def _odes_varying(state, t, alpha_vec, t_nodes, params):
    """ODE RHS for a time-varying alpha policy defined on t_nodes."""
    K, W = state
    alpha = float(np.interp(t, t_nodes, alpha_vec))
    C = compute(t, params["C0"], params["mu"])
    K = max(K, 1e-12)

    dK = dK_dt(K, alpha, C, params["gamma"], params["beta"],
               params["lambda_"], params["delta"], params["K_max"])
    dW = dW_dt(K, alpha, C, params["A"], params["theta"], params["phi"])
    return [dK, dW]


def simulate(alpha, t_grid=None, K0=1.0, W0=0.0, params=None):
    """
    Simulate the system forward.

    Parameters
    ----------
    alpha : scalar or 1-D array
        Scalar → constant policy.
        Array of length N → piecewise policy defined on N equally-spaced
        nodes over [0, T], interpolated at each ODE step.

    Returns
    -------
    t  : 1-D array of time points
    K  : capability trajectory
    W  : accumulated welfare trajectory
    V  : cumulative discounted welfare  ∫₀ᵗ e^{-ρs} Ẇ(s) ds
    """
    p = {**PARAMS, **(params or {})}
    if t_grid is None:
        t_grid = np.linspace(0, p["T"], 500)

    scalar_alpha = np.isscalar(alpha)

    if scalar_alpha:
        sol = odeint(_odes, [K0, W0], t_grid, args=(alpha, p),
                     rtol=1e-8, atol=1e-10)
        alpha_grid = np.full(len(t_grid), alpha)
    else:
        alpha_vec = np.asarray(alpha, dtype=float)
        t_nodes = np.linspace(0, p["T"], len(alpha_vec))
        sol = odeint(_odes_varying, [K0, W0], t_grid,
                     args=(alpha_vec, t_nodes, p),
                     rtol=1e-8, atol=1e-10)
        alpha_grid = np.interp(t_grid, t_nodes, alpha_vec)

    K = sol[:, 0]
    W = sol[:, 1]

    dW_dt_vals = np.array([
        dW_dt(max(K[i], 1e-12), alpha_grid[i],
              compute(t_grid[i], p["C0"], p["mu"]),
              p["A"], p["theta"], p["phi"])
        for i in range(len(t_grid))
    ])
    integrand = np.exp(-p["rho"] * t_grid) * dW_dt_vals
    V = np.zeros_like(t_grid)
    for i in range(1, len(t_grid)):
        V[i] = np.trapezoid(integrand[: i + 1], t_grid[: i + 1])

    return t_grid, K, W, V


def total_discounted_welfare(alpha, t_grid=None, K0=1.0, W0=0.0, params=None):
    """Return scalar: total discounted welfare over [0, T]."""
    _, _, _, V = simulate(alpha, t_grid, K0, W0, params)
    return V[-1]
