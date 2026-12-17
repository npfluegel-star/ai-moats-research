"""Q9 (round3_preregistration.md v2): how much of a round price rests on the short-lived capability premium?
Transparent 10-year DCF + terminal multiple; exclusivity decay from the Round 2 Q4 Kaplan-Meier curves.
v2 after the critic: self-checks that can fail; running-behind firm's premium uses exclusivity shifted by the lag;
'passed on' is a definition (company keeps none of the saving), not a mechanical result."""
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT, FIG, ROOT
import survival as S

P3D = ROOT / "data" / "paper3"
T0 = 10
ARCH = {"thin wrapper": dict(pi=0.6, c=0.40, g=0.8, pricing="usage"),
        "workflow product": dict(pi=0.25, c=0.20, g=0.6, pricing="seat"),
        "outcome-priced service": dict(pi=0.15, c=0.25, g=0.6, pricing="outcome")}
O = 0.5
LAG = 7 / 12


def surv_curve(spec="primary", level=0.5, shift=0.0, T=T0):
    """KM P(still exclusive) at the middle of each year (+shift years); held at its last value beyond follow-up."""
    f = "q4_windows.csv" if spec == "primary" else "q4_windows_priceonly.csv"
    w = pd.read_csv(P3D / f); g = w[np.isclose(w.level, level)]
    sf, _ = S.km(g.window_days, g.closed)
    tt, pp = np.asarray(sf.surv_times), np.asarray(sf.surv_prob)
    at = lambda yrs: float(pp[tt <= yrs * 365.25][-1]) if (tt <= yrs * 365.25).any() else 1.0
    return np.array([at(y - 0.5 + shift) for y in range(1, T + 1)])


def growth_path(g, T=T0, fade=True):
    gs = np.linspace(g, 0.05, T) if fade else np.full(T, g)
    return np.cumprod(1 + gs)


def value(pi, c, g, r, M, surv, retain=0.0, behind_saving=0.0, o=O, T=T0, fade=True):
    """FCF = revenue - inference - opex (both proportional to revenue); terminal = M x final-year revenue."""
    yrs = np.arange(1, T + 1)
    R = growth_path(g, T, fade)
    prem = pi * (surv + retain * (1 - surv))
    rev = R * ((1 - pi) + prem)
    fcf = rev - c * rev * (1 - behind_saving) - o * rev
    disc = (1 + r) ** -yrs
    return float((fcf * disc).sum() + M * rev[-1] * disc[-1])


def var(pi, c, g, r, M, surv, retain=0.0):
    nd = value(pi, c, g, r, M, np.ones_like(surv))
    return (nd - value(pi, c, g, r, M, surv, retain=retain)) / nd


def self_checks():
    """Checks that exercise value() and can fail."""
    out = {}
    T = 5000
    v = value(0.0, 0.2, 0.0, 0.4, 0.0, np.ones(T), T=T, fade=False)          # Gordon through value()
    out["gordon_via_value"] = bool(abs(v - (1 - 0.2 - O) / 0.4) < 1e-9)
    # hand-computed 2-year DCF: pi=.5,c=.2,o=.5,g=0,r=.25,M=2,S=[1,0] -> 0.3/1.25 + 0.15/1.5625 + 2*0.5/1.5625 = 0.976
    v2 = value(0.5, 0.2, 0.0, 0.25, 2.0, np.array([1.0, 0.0]), T=2, fade=False)
    out["hand_2yr"] = bool(abs(v2 - 0.976) < 1e-12)
    z = np.zeros(T0)                                                              # identity: S==0 -> VaR = pi(1-rho)
    out["identity_S0"] = bool(all(abs(var(p, 0.3, 0.6, 0.4, 6, z, retain=rho) - p * (1 - rho)) < 1e-12
                                  for p in (0.1, 0.4, 0.7) for rho in (0.0, 0.5)))
    out["S1_zero_via_var"] = bool(abs(var(0.5, 0.2, 0.6, 0.4, 6, np.ones(T0), retain=0.3)) < 1e-12)
    # (6) independent loop implementation on the running-behind path (fade=True, shifted S, behind_saving>0)
    pi_, c_, g_, r_, M_, sv_ = 0.4, 0.3, 0.7, 0.35, 5.0, 0.6
    sl = surv_curve("primary", 0.5, shift=LAG)
    gs = np.linspace(g_, 0.05, T0); R_, tot = 1.0, 0.0
    for t in range(T0):
        R_ *= 1 + gs[t]
        rev_ = R_ * ((1 - pi_) + pi_ * sl[t])
        tot += (rev_ - c_ * rev_ * (1 - sv_) - O * rev_) / (1 + r_) ** (t + 1)
    tot += M_ * rev_ / (1 + r_) ** T0
    out["independent_behind_fade_shift"] = bool(abs(value(pi_, c_, g_, r_, M_, sl, behind_saving=sv_) - tot) < 1e-9)
    s = surv_curve(); vals = [value(p, 0.2, 0.6, 0.4, 6, s) for p in np.linspace(0, 0.8, 9)]
    out["monotone_pi"] = bool(all(np.diff(vals) < 0))
    return out


def main():
    chk = self_checks()
    if not all(chk.values()):
        res = dict(stop=True, checks=chk); (OUT / "q9_results.json").write_text(json.dumps(res, indent=1)); return res
    rb = json.loads((OUT / "round2_bench_results.json").read_text())["q4b"]
    deltas = {"carry (low bound)": -rb["carry_to_2026"]["slope"], "calendar (headline)": -rb["primary"]["slope"],
              "new lows (inflated upper bound)": -rb["changes_only"]["slope"]}
    curves = {(sp, lv): surv_curve(sp, lv) for sp in ("primary", "price only") for lv in (0.5, 0.9)}
    PIS = sorted(set(np.round(np.linspace(0, 0.8, 9), 2)) | {a["pi"] for a in ARCH.values()})
    rows = []
    for (sp, lv), s in curves.items():
        for pi, r, M, ret in itertools.product(PIS, (0.3, 0.4, 0.5), (3, 6, 10), (0.0, 0.5)):
            for name, a in ARCH.items():
                v = var(pi, a["c"], a["g"], r, M, s, retain=ret)
                rows.append(dict(spec=sp, level=lv, pi=pi, r=r, M=M, retain=ret, archetype=name,
                                 value_at_risk=v, var_per_pi=(v / pi) if pi > 0 else np.nan))
    G = pd.DataFrame(rows)
    head = {}
    for name, a in ARCH.items():
        h = G[(G.archetype == name) & np.isclose(G.pi.astype(float), a["pi"])]
        base = h[h.retain == 0]
        head[name] = dict(pi=a["pi"],
                          var_mid=float(base[(base.spec == "primary") & (base.level == 0.5) & (base.r == 0.4) & (base.M == 6)].value_at_risk.iloc[0]),
                          var_range=[float(base.value_at_risk.min()), float(base.value_at_risk.max())],
                          var_range_retain50=[float(h[h.retain == 0.5].value_at_risk.min()), float(h[h.retain == 0.5].value_at_risk.max())])
    vpp = G[G.pi > 0]; b0 = vpp[vpp.retain == 0]
    identity = dict(var_per_pi_base=[float(b0.var_per_pi.min()), float(b0.var_per_pi.max())],
                    max_spread_across_pi=float(b0.groupby(["spec", "level", "r", "M", "archetype"]).var_per_pi.agg(lambda x: x.max() - x.min()).max()),
                    by_curve={f"{k[0]}|{k[1]}": dict(median=float(g.var_per_pi.median()),
                                                     range=[float(g.var_per_pi.min()), float(g.var_per_pi.max())],
                                                     S_tail=float(curves[k][-1]))
                              for k, g in b0.groupby(["spec", "level"])})
    tv_share = []
    for name, a in ARCH.items():
        for r, M in itertools.product((0.3, 0.4, 0.5), (3, 6, 10)):
            s = curves[("primary", 0.5)]; V = value(a["pi"], a["c"], a["g"], r, M, s)
            tv = M * (growth_path(a["g"])[-1] * ((1 - a["pi"]) + a["pi"] * s[-1])) * (1 + r) ** -T0
            tv_share.append(tv / V)
    identity["terminal_share_range"] = [float(min(tv_share)), float(max(tv_share))]
    behind = {}
    s = curves[("primary", 0.5)]; s_late = surv_curve("primary", 0.5, shift=LAG)
    for name, a in ARCH.items():
        vf = value(a["pi"], a["c"], a["g"], 0.4, 6, s)
        out = {}
        for dn, d in deltas.items():
            sv = 1 - np.exp(-d * LAG)
            out[dn] = dict(saving=float(sv),
                           kept_shifted_S=(value(a["pi"], a["c"], a["g"], 0.4, 6, s_late, behind_saving=sv) - vf) / vf,
                           kept_no_premium=(value(a["pi"], a["c"], a["g"], 0.4, 6, np.zeros(T0), behind_saving=sv) - vf) / vf,
                           passed_on=0.0)
        behind[name] = out
    surv = {f"{k[0]}|{k[1]}": v.round(3).tolist() for k, v in curves.items()}
    G.to_csv(P3D / "q9_grid.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (sp, lv), s_ in curves.items():
        sub = G[(G.spec == sp) & (G.level == lv) & (G.r == 0.4) & (G.M == 6) & (G.retain == 0) & (G.archetype == "workflow product")]
        ax.plot(sub.pi, 100 * sub.value_at_risk, marker="o", ms=3, label=f"{sp}, {int(lv * 100)}% level (S tail {s_[-1]:.2f})")
    ax.set_xlabel("share of revenue that is a capability premium (π)"); ax.set_ylabel("value at risk, % of a no-decay price")
    ax.set_title("Value at risk is proportional to the premium share"); ax.legend(fontsize=7)
    plt.tight_layout(); fig.savefig(FIG / "q9_round_price.png", dpi=140); plt.close()
    res = dict(stop=False, checks=chk, survival_by_year=surv, headline=head, identity=identity, running_behind=behind, deltas=deltas)
    (OUT / "q9_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    print(r["checks"])
    if not r["stop"]:
        print(json.dumps(r["identity"], default=float))
        for k, v in r["headline"].items(): print(k, {a: (np.round(b, 3).tolist() if isinstance(b, list) else round(b, 3)) for a, b in v.items()})
        for k, v in r["running_behind"].items(): print(k, {d: {a: round(b, 3) for a, b in x.items()} for d, x in v.items()})
