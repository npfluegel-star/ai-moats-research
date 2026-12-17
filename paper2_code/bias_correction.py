"""Indirect-inference correction for the Nickell-type bias in lambda_own under org x benchmark FE.

log_own is a running max of the same lab's earlier scores on the same benchmark, i.e. a lagged outcome;
demeaning within small org x benchmark cells biases its coefficient toward zero (independent critic,
2026-12-10, verified by simulation). DGP below (adapted from the critic's script): the estimated equation
plus model, benchmark and org x benchmark effects, simulated on the REAL panel structure (same models,
dates, orgs, benchmarks), with noise and effect dispersions calibrated to the actual fit.
We then find the true (lambda_own, lambda_rival) whose mean estimate matches the observed estimate."""
import numpy as np
import pandas as pd


class Simulator:
    def __init__(self, p, sig_e, sd_model, sd_cell, sd_bench, seed=1):
        p = p.sort_values(["benchmark", "release_date"]).reset_index(drop=True)
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.mi = pd.factorize(p.model_name)[0]
        self.ki = pd.factorize(p.org + "|" + p.benchmark)[0]
        self.bi = pd.factorize(p.benchmark)[0]
        self.sig, self.sm, self.sk, self.sb = sig_e, sd_model, sd_cell, sd_bench
        dates, orgv = p.release_date.values, p.org.values
        self.groups = [np.where(self.bi == b)[0] for b in range(self.bi.max() + 1)]
        self.prior = {}
        for idx in self.groups:
            for k in idx:
                pr = idx[dates[idx] < dates[k]]
                self.prior[k] = (pr[orgv[pr] == orgv[k]], pr[orgv[pr] != orgv[k]])

    def draw(self, lo, lr):
        r = self.rng
        am = r.normal(0, self.sm, self.mi.max() + 1)
        ak = r.normal(0, self.sk, self.ki.max() + 1)
        ab = r.normal(-1, self.sb, self.bi.max() + 1)
        n = len(self.p)
        ys, L, R = np.zeros(n), np.zeros(n), np.zeros(n)
        no, nr = np.ones(n), np.ones(n)
        for idx in self.groups:
            for k in idx:
                o, rv = self.prior[k]
                if len(o): L[k] = ys[o].max(); no[k] = 0
                if len(rv): R[k] = ys[rv].max(); nr[k] = 0
                ys[k] = am[self.mi[k]] + ab[self.bi[k]] + ak[self.ki[k]] + lo * L[k] + lr * R[k] + r.normal(0, self.sig)
        q = self.p.copy()
        q["log_score"], q["log_own"], q["log_rival"] = ys, L, R
        q["no_own_prior"], q["no_rival_prior"] = no, nr
        return q


def calibrate(p, fit_fn, X):
    """Noise and effect dispersions from the actual OB-FE fit."""
    import twfe
    ob = pd.get_dummies(p["org"] + "|" + p["benchmark"], dtype=float).add_prefix("ob:")
    q = pd.concat([p, ob.set_index(p.index)], axis=1)
    y, Xd, names = twfe.design(q, X, trend=True, extra=list(ob.columns))
    beta = np.linalg.lstsq(Xd, y, rcond=None)[0]
    e = y - Xd @ beta
    dof = len(y) - Xd.shape[1]
    sig = float(np.sqrt(e @ e / dof))
    coef = pd.Series(beta, index=names)
    sd_model = float(coef[[n for n in names if n.startswith("fe1:")]].std())
    sd_cell = float(coef[[n for n in names if n.startswith("ob:")]].std())
    sd_bench = float(coef[[n for n in names if n.startswith("fe2:")]].std()) if any(n.startswith("fe2:") for n in names) else 0.3
    return dict(sig_e=sig, sd_model=sd_model, sd_cell=sd_cell, sd_bench=sd_bench)


def indirect_inference(p, fit_fn, X, observed, grid_own, lam_rival, reps=6, seed=1):
    cal = calibrate(p, fit_fn, X)
    sim = Simulator(p, seed=seed, **cal)
    rows = []
    for lo in grid_own:
        est = [fit_fn(sim.draw(lo, lam_rival), X, True)["coef"] for _ in range(reps)]
        o = np.array([e["log_own"]["b"] for e in est]); r = np.array([e["log_rival"]["b"] for e in est])
        rows.append(dict(true_own=lo, mean_est_own=o.mean(), sd_est_own=o.std(ddof=1),
                         mean_est_rival=r.mean(), bias_own=o.mean() - lo))
    tab = pd.DataFrame(rows)
    # invert: true lambda_own whose mean estimate equals the observed estimate (monotone in practice)
    corrected = float(np.interp(observed, tab.mean_est_own, tab.true_own))
    return corrected, tab, cal
