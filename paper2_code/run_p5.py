"""Prompt 5: implied runway. Writes output/implied_runway.md + tornado figure."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as CFG
import epoch_io
import orgs
import survival as S
import runway as RW

FIN = pd.read_csv(CFG.DATA / "financials.csv")
BAND = CFG.DEFAULT_BAND
FLAGS = []          # (lab, input, note)
NEVER = 99.0


def row(lab, metric, period=None):
    s = FIN[(FIN.lab == lab) & (FIN.metric == metric)]
    if period:
        s = s[s.period == period]
    assert len(s) == 1, (lab, metric, period, len(s))
    return s.iloc[0]


def src(r):
    if r["confidence"] == "high":
        return "filing, read via secondary source" if "via" in str(r["source"]) else "filing-derived"
    return f"PRESS ({r['confidence']})"


def band(lab, name, r, scale=1.0, cap=None, note=""):
    mid = float(r["mid"]) * scale
    lo = float(r["low"]) * scale if pd.notna(r["low"]) else None
    hi = float(r["high"]) * scale if pd.notna(r["high"]) else None
    flag = ""
    if lo is None or hi is None:
        flag = "default ±25% band; "
    lo = lo if lo is not None else mid * (1 - BAND)
    hi = hi if hi is not None else mid * (1 + BAND)
    if cap is not None and hi > cap:
        hi, flag = cap, flag + f"upper band capped at {cap}; "
    FLAGS.append((lab, name, f"{flag}source: {src(r)}: {r['source']}" + (f"; {note}" if note else "")))
    return (lo, mid, hi)


def lnK_at(lam, years):
    """ln K(years)/K0 on the slack-ceiling path: the model's capability growth over the SAME window as the
    revenue growth used to calibrate theta (second critic finding 5: no instantaneous-rate shortcut)."""
    t, Ks, _ = RW.paths(lam)
    return float(np.log(np.interp(years, t, Ks[-1]) / Ks[-1][0]))


def inputs(lam_mid):
    A, O = {}, {}
    rev9 = row("Anthropic", "revenue", "9M_2026")
    A["R0"] = band("Anthropic", "R0 recognized revenue (9M_2026 × 4/3)", rev9, 4 / 3, note="9M annualized")
    A["m"] = band("Anthropic", "gross margin (inference-only)", row("Anthropic", "gross_margin_inference_only"), cap=1.0,
                  note="excludes training compute, which enters as S0")
    A["S0"] = band("Anthropic", "S0 training spend (H1_2026 proxy × 2)", row("Anthropic", "training_compute_proxy"), 2.0,
                   note="UPPER-BOUND proxy (compute_total − COGS includes some S&M compute); Q3 split NOT verified")
    A["r"] = CFG.COST_OF_CAPITAL["Anthropic"]
    oi = row("Anthropic", "operating_income", "Q2_2026")
    oi_margin = float(oi["mid"]) / 11.6          # on 11.6bn Q2 revenue (note in financials.csv)
    # period-consistent: H1 training proxy over H1 revenue (second critic finding 6)
    s_share_h1 = float(row("Anthropic", "training_compute_proxy")["mid"]) / float(row("Anthropic", "revenue", "H1_2026")["mid"])
    o = A["m"][1] - s_share_h1 - oi_margin
    A["o"] = (o * (1 - BAND), o, o * (1 + BAND))
    FLAGS.append(("Anthropic", "other opex share o", f"CALIBRATED so the t=0 operating margin = Q2_2026 operating margin "
                  f"{oi_margin:.3f} (0.974/11.6, {src(oi)}): o = m − (H1 training proxy / H1 revenue = {s_share_h1:.3f}) − margin = {o:.3f}; default ±25% band"))
    O["R0"] = band("OpenAI", "R0 recognized revenue (FY2026 projection)", row("OpenAI", "revenue_projected", "FY2026"),
                   note="company PROJECTION, not actual")
    O["m"] = band("OpenAI", "adjusted gross margin FY2025", row("OpenAI", "adjusted_gross_margin"))
    O["S0"] = band("OpenAI", "S0 training spend FY2026 (plan)", row("OpenAI", "training_spend_planned", "FY2026"), note="PLAN")
    O["r"] = CFG.COST_OF_CAPITAL["OpenAI"]
    burn = row("OpenAI", "cash_burn")
    # OpenAI has no opex line: band = opex share implied by its own FY2026 cash burn (low 25 / mid 45) around the
    # Anthropic-calibrated proxy. FCF = (m - o) R0 - S0 = -burn  ->  o = m + (burn - S0)/R0
    o_lo = O["m"][1] + (float(burn["low"]) - O["S0"][1]) / O["R0"][1]
    o_hi = O["m"][1] + (float(burn["mid"]) - O["S0"][1]) / O["R0"][1]
    O["o"] = (o_lo, A["o"][1], o_hi)
    FLAGS.append(("OpenAI", "other opex share o", f"NO OpenAI opex figure. Mid = Anthropic's calibrated share {A['o'][1]:.3f} (proxy). Band = share implied by "
                  f"OpenAI's own FY2026 cash burn ({src(burn)}): burn {burn['low']:.0f}bn → o = {o_lo:.3f}; burn {burn['mid']:.0f}bn → o = {o_hi:.3f}. "
                  "Cash burn may include capex, so the high end overstates opex. With o > m, extra revenue loses money and no runway helps"))
    # theta calibrated to each lab's own revenue growth (Nick, 2026-12-10)
    # theta grounded in ECI (eci.py): Anthropic's revenue growth per OBSERVED ECI frontier point over the same window
    # (FY2025 centred 2025-07-01; 9M_2026 centred 2026-05-16), converted to model units with the calibrated slope b
    # (ECI points per unit ln K). OpenAI: its own 2026->2030 projection over the model's forecast ECI growth.
    import eci
    st = eci.state(lam_mid)
    fy25 = row("Anthropic", "revenue", "FY2025")
    lnRA = np.log(A["R0"][1] / float(fy25["mid"]))
    dE = eci.eci_frontier_at("2026-05-16") - eci.eci_frontier_at("2025-07-01")
    A["theta_eci"] = lnRA / dE
    A["theta"] = A["theta_eci"] * st["b"]
    FLAGS.append(("Anthropic", "θ (revenue–capability elasticity)", f"CALIBRATED on observed ECI: ln(R0 / FY2025 revenue {fy25['mid']}) = {lnRA:.2f} "
                  f"while the ECI frontier rose {dE:.1f} points (2025-07 → 2026-05) → {A['theta_eci']:.4f} log-revenue per ECI point "
                  f"(≈{np.expm1(A['theta_eci']):.1%} per point); × b = {st['b']:.1f} ECI per ln K → θ = {A['theta']:.2f}. FY2025 revenue is {src(fy25)} ('approximate')"))
    p30 = row("OpenAI", "revenue_projected", "FY2030")
    lnRO = np.log(float(p30["mid"]) / O["R0"][1])
    dE_O = lnK_at(lam_mid, 4.0) * st["b"]
    O["theta_eci"] = lnRO / dE_O
    O["theta"] = O["theta_eci"] * st["b"]
    FLAGS.append(("OpenAI", "θ (revenue–capability elasticity)", f"CALIBRATED: ln(FY2030/FY2026 projected revenue {p30['mid']}/{O['R0'][1]}) = {lnRO:.2f} "
                  f"over the model's forecast {dE_O:.0f} ECI points in 4 yr → {O['theta_eci']:.4f} per ECI point (≈{np.expm1(O['theta_eci']):.1%}); "
                  f"θ = {O['theta']:.2f}. {src(p30)}; a projection"))
    A["eci_state"] = st
    gk = lnK_at(lam_mid, 1.0) * st["b"]          # model's forecast ECI points over the next year
    # Mistral: not computable
    return A, O, gk


def market_values():
    mc = row("Anthropic", "market_cap")
    A_mv = tuple(float(mc[k]) * 1000 for k in ("low", "mid", "high"))
    FLAGS.append(("Anthropic", "market value", f"financials.csv market_cap band (USD tn → bn), {src(mc)}: {mc['source']}. "
                  "Share-count basis differs across sources. EV is set equal to equity value (no net cash in the CSV), which biases implied runway UP"))
    ipo = row("Anthropic", "ipo_valuation_fully_diluted")
    fd = 126.00 * float(ipo["mid"]) * 1000 / 83.0
    FLAGS.append(("Anthropic", "FD market value (sensitivity only)", f"$126.00 (2026-12-04 close, quote site) × {float(ipo['mid']) * 1000 / 83:.2f}bn shares "
                  f"DERIVED from the $1.5tn FD IPO valuation ÷ $83 (press) = ${fd:.0f}bn. The S-1/A was not read directly (>10 MB for the fetch tool; EDGAR needs a declared UA)"))
    O_mv = band("OpenAI", "market value (private valuation)", row("OpenAI", "private_valuation"))
    return A_mv, fd, O_mv


def lab_premium(prm):
    """pi = lab's share of benchmark-days holding the frontier x average premium over a holding spell."""
    raw, _ = epoch_io.metadata_universe()
    omap, _ = orgs.mapping()
    share = S.frontier_time_share(raw, omap)
    e = prm["effective_obsolescence"]; B = prm["partB_inputs"]
    spell = 91 / 365.25          # median lab-level spell, 56 benchmarks (Prompt 3)
    out = {}
    for lab in ("Anthropic", "OpenAI"):
        sp = {w: RW.spell_premium(e["ell_mid"], B["g"][w], e["delta_eff_mid"], spell) for w in ("low", "mid", "high")}
        out[lab] = dict(share=share.get(lab, 0.0), spell_premium=sp,
                        pi=tuple(share.get(lab, 0.0) * sp[w] for w in ("low", "mid", "high")))
    return out, share


def lam_band(prm):
    B = prm["partB_inputs"]
    return tuple(B["lambda_own"][w] + B["lambda_rival"][w] for w in ("low", "mid", "high"))


def mid_inp(D, pi, H=10):
    return dict(R0=D["R0"][1], m=D["m"][1], S0=D["S0"][1], r=D["r"][1], o=D["o"][1], H=H, pi=pi[1])


def solve(v, inp, lam, mv):
    RW.P1["theta"] = inp.pop("theta")
    try:
        return RW.runway_breakeven(inp, lam) if v == "V1" else RW.runway_valuation(inp, lam, mv)
    finally:
        RW.P1["theta"] = 0.5


def Y(res):
    y, st = res
    if st == "below_grid":
        return 0.0
    return y if np.isfinite(y) else NEVER


def fmtY(res):
    y, st = res
    if st == "ok":
        return f"{y:.1f}"
    if st == "below_grid":
        return "~0"
    if st == "unattainable":
        return "never"
    return f">{RW.T_SIM:.0f}"


def run_lab(D, pi, lam, mv, H=10, mu_S=0.45):
    base = {**mid_inp(D, pi, H), "theta": D["theta"], "mu_S": mu_S}
    res = {"V1": solve("V1", dict(base), lam[1], None), "V2": solve("V2", dict(base), lam[1], mv[1])}
    # corners: all inputs at runway-shortening / lengthening ends
    short = {**base, "R0": D["R0"][2], "m": D["m"][2], "S0": D["S0"][0], "r": D["r"][0], "o": D["o"][0], "pi": pi[2]}
    long_ = {**base, "R0": D["R0"][0], "m": D["m"][0], "S0": D["S0"][2], "r": D["r"][2], "o": D["o"][2], "pi": pi[0]}
    res["V1_band"] = (solve("V1", dict(short), lam[2], None), solve("V1", dict(long_), lam[0], None))
    res["V2_band"] = (solve("V2", dict(short), lam[2], mv[0]), solve("V2", dict(long_), lam[0], mv[2]))
    return res


def tornado(D, pi, lam, mv, v):
    base = {**mid_inp(D, pi), "theta": D["theta"], "mu_S": 0.45}
    y0 = Y(solve(v, dict(base), lam[1], mv[1] if mv else None))
    rows = []
    def one(name, lo_inp, hi_inp, lam_lo=lam[1], lam_hi=lam[1], mv_lo=None, mv_hi=None):
        m1 = mv_lo if mv_lo is not None else (mv[1] if mv else None)
        m2 = mv_hi if mv_hi is not None else (mv[1] if mv else None)
        rows.append((name, Y(solve(v, dict(lo_inp), lam_lo, m1)), Y(solve(v, dict(hi_inp), lam_hi, m2))))
    for k, nm in (("R0", "revenue R0"), ("m", "gross margin"), ("S0", "training spend S0"), ("r", "cost of capital"), ("o", "opex share")):
        one(nm, {**base, k: D[k][0]}, {**base, k: D[k][2]})
    one("θ (×0.5 / ×1.5)", {**base, "theta": D["theta"] * 0.5}, {**base, "theta": D["theta"] * 1.5})
    one("training growth μ_S (0.45→0.71)", base, {**base, "mu_S": 0.71})
    one("industry λ (λ_own+λ_rival band)", base, base, lam[0], lam[2])
    one("frontier premium π (low/high)", {**base, "pi": pi[0]}, {**base, "pi": pi[2]})
    one("horizon H (5/15)", {**base, "H": 5}, {**base, "H": 15})
    if mv:
        one("market value (low/high)", base, base, mv_lo=mv[0], mv_hi=mv[2])
    d = pd.DataFrame(rows, columns=["input", "low", "high"])
    d["swing"] = (d.high - d.low).abs()
    return y0, d.sort_values("swing")


def implied_theta_eci(D, pi, lam, mv_target, Y_target, b, mu_S=0.45, H=10):
    """'Implied volatility' analogue: the revenue response per ECI point (log-revenue per point) at which the
    modelled EV equals the market value, if capability keeps growing for exactly Y_target years."""
    def ev_at(th_eci):
        inp = {**mid_inp(D, pi, H), "mu_S": mu_S}
        RW.P1["theta"] = th_eci * b
        try:
            v, Ys = RW.ev(inp, lam)
        finally:
            RW.P1["theta"] = 0.5
        f = np.isfinite(Ys)
        return float(np.interp(Y_target, Ys[f], v[f]))
    lo, hi = 0.0, 0.5
    if ev_at(hi) < mv_target:
        return np.inf
    if ev_at(lo) >= mv_target:
        return 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ev_at(mid) < mv_target else (lo, mid)
    return 0.5 * (lo + hi)


def grid(D, pi, lam, mv):
    out = []
    for th_mult in (0.5, 0.75, 1.0, 1.25):
        for mu in (0.225, 0.45, 0.71):
            base = {**mid_inp(D, pi), "theta": D["theta"] * th_mult, "mu_S": mu}
            out.append(dict(theta=D["theta"] * th_mult, mu_S=mu, V1=fmtY(solve("V1", dict(base), lam[1], None)),
                            V2=fmtY(solve("V2", dict(base), lam[1], mv[1]))))
    return pd.DataFrame(out)


def _main():
    prm = json.loads((CFG.OUT / "params_partA.json").read_text())
    lam = lam_band(prm)
    A, O, gk = inputs(lam[1])
    A_mv, fd_mv, O_mv = market_values()
    prem, share = lab_premium(prm)
    piA, piO = prem["Anthropic"]["pi"], prem["OpenAI"]["pi"]
    R, T, G = {}, {}, {}
    for lab, D, pi, mv in (("Anthropic", A, piA, A_mv), ("OpenAI", O, piO, O_mv)):
        for H in CFG.HORIZON_YEARS:
            for mu in (0.45, 0.71):
                R[(lab, H, mu)] = run_lab(D, pi, lam, mv, H, mu)
            R[(lab, H, "parity")] = run_lab(D, (0, 0, 0), lam, mv, H, 0.45)
        for v in ("V1", "V2"):
            T[(lab, v)] = tornado(D, pi, lam, mv if v == "V2" else None, v)
        G[lab] = grid(D, pi, lam, mv)
    fdA = solve("V2", {**mid_inp(A, piA), "theta": A["theta"], "mu_S": 0.45}, lam[1], fd_mv)
    rr = {}
    for lab, D, pi, mv in (("Anthropic", A, piA, A_mv), ("OpenAI", O, piO, O_mv)):
        r_ = row(lab, "run_rate_revenue")
        for lvl in ("low", "mid", "high"):
            R0 = float(r_[lvl]) if pd.notna(r_[lvl]) else float(r_["mid"])
            base = {**mid_inp(D, pi), "R0": R0, "theta": D["theta"], "mu_S": 0.45}
            rr[(lab, lvl)] = (R0, solve("V1", dict(base), lam[1], None), solve("V2", dict(base), lam[1], mv[1]))
    b = A["eci_state"]["b"]
    IMP = {}
    for lab, D, pi, mv in (("Anthropic", A, piA, A_mv), ("OpenAI", O, piO, O_mv)):
        for Yt in (1, 2, 3, 5, 8, 12):
            IMP[(lab, Yt)] = implied_theta_eci(D, pi, lam[1], mv[1], Yt, b)
    A["implied"] = IMP
    def Yd(res):
        y, st = res
        return {"years": (None if not np.isfinite(y) else float(y)), "status": st}
    dump = {"inputs": {lab: {k: (list(v) if isinstance(v, tuple) else v) for k, v in D.items() if k in ("R0", "m", "o", "S0", "r", "theta", "theta_eci")}
                       for lab, D in (("Anthropic", A), ("OpenAI", O))},
            "market_value": {"Anthropic": list(A_mv), "Anthropic_fd": fd_mv, "OpenAI": list(O_mv)},
            "premium": {lab: {"share": v["share"], "pi": list(v["pi"])} for lab, v in prem.items()},
            "frontier_share": share, "lambda_band": list(lam), "eci": {k: A["eci_state"][k] for k in ("b", "K_now", "t_now", "eci_per_year")},
            "eci_forecast_next_year": gk,
            "results": {f"{lab}|{H}|{mu}": {"V1": Yd(v["V1"]), "V2": Yd(v["V2"]), "V1_band": [Yd(x) for x in v["V1_band"]],
                                             "V2_band": [Yd(x) for x in v["V2_band"]]} for (lab, H, mu), v in R.items()},
            "implied_theta_eci": {f"{lab}|{Yt}": (None if not np.isfinite(x) else x) for (lab, Yt), x in IMP.items()},
            "grid": {lab: g.to_dict(orient="records") for lab, g in G.items()},
            "fd_runway": Yd(fdA), "flags": FLAGS}
    (CFG.OUT / "p5_results.json").write_text(json.dumps(dump, indent=1, default=float))
    plot_tornado(T)
    write_md(A, O, gk, A_mv, fd_mv, fdA, O_mv, prem, share, lam, R, T, G, rr)


def plot_tornado(T):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, ((lab, v), (y0, d)) in zip(axes.ravel(), T.items()):
        cap = 16
        for i, r in enumerate(d.itertuples()):
            lo, hi = sorted((r.low, r.high))
            never = hi >= NEVER
            ax.barh(i, min(hi, cap) - min(lo, cap), left=min(lo, cap), color="#c44e52" if never else "#4a78a8",
                    hatch="//" if never else None)
            lab_ = lambda x: "never" if x >= NEVER else f"{x:.1f}"
            ax.text(min(hi, cap) + 0.15, i, f"{lab_(r.low)} / {lab_(r.high)}", va="center", fontsize=7)
        if y0 < NEVER:
            ax.axvline(y0, color="k", lw=1)
        ax.set_yticks(range(len(d))); ax.set_yticklabels(d.input, fontsize=7.5); ax.set_xlim(0, cap + 4)
        ax.set_title(f"{lab}: {'break-even' if v == 'V1' else 'valuation-implied'} runway (mid {'never' if y0 >= NEVER else f'{y0:.1f}y'})", fontsize=9)
        ax.set_xlabel("years of runway at input low / high (red hatched = 'never' at one end)", fontsize=8)
    plt.tight_layout(); fig.savefig(CFG.FIG / "p5_tornado.png", dpi=140); plt.close()


def write_md(A, O, gk, A_mv, fd_mv, fdA, O_mv, prem, share, lam, R, T, G, rr):
    L = ["# Prompt 5: implied runway\n",
         "**Runway** is the number of years until the industry capability frontier reaches Kmax/2 under paper 1's law of motion, the point where the logistic ceiling has "
         "halved capability growth. Kmax is solved internally; only years are reported.\n",
         "**Units are grounded in Epoch's Capabilities Index (ECI).** Paper 1's capability K has one free scale. It is pinned by fitting the model's ln K path to the "
         "observed ECI frontier for 2023–2026 (`eci.py`; profile fit in `output/eci_calibration.md`). Runway starts from today's calibrated state, and θ is "
         "measured as revenue growth per ECI point.\n",
         "**Cash flows.**\n",
         "- Revenue R = R0·(1+π)·(K/K0)^θ.",
         "- Training spend S = S0·e^(μ_S·t)·(1 − K/Kmax)/(1 − K0/Kmax). It grows with compute but scales down as the ceiling nears, because the marginal product of training is ∝ 1 − K/Kmax.",
         "- Other operating costs are O = o·R.",
         "- Free cash flow is FCF = (m − o)·R − S.\n",
         "**Versions.**\n",
         "- **V1, break-even:** the minimum runway with NPV(training program) ≥ 0, against a world where capability stays where it is.",
         "- **V2, valuation-implied:** the runway at which PV(FCF) over H, plus a no-growth terminal value, equals market value.\n",
         "**Industry λ** = λ_own + λ_rival from Part A: "
         f"{lam[0]:.3f} / **{lam[1]:.3f}** / {lam[2]:.3f}. That agrees with Prompt 1's trend-adjusted 0.526.\n",
         "**Frontier premium π.** Each lab's measured share of benchmark-days holding the frontier, times the average premium over a "
         "holding spell. The spell premium uses g, the release lead and δ_eff from Prompt 4, which embeds δ, λ_own and λ_rival.\n",
         "**θ, the elasticity of revenue to capability, is calibrated per lab (Nick's choice, 2026-12-10).** No data source or Section 4 assumption fixes it, "
         "and the answer is very sensitive to it; see the grid below. "
         f"Anthropic θ = **{A['theta']:.2f}**, matched to its recent recognized-revenue growth. OpenAI θ = **{O['theta']:.2f}**, matched to its own 2026→2030 projection. "
         f"Per ECI point: Anthropic {A['theta_eci']:.4f}, OpenAI {O['theta_eci']:.4f} log-revenue. The calibrated model forecasts {gk:.1f} ECI points of frontier growth over the next year.\n",
         "**Results are only as good as θ.** Anthropic's θ comes from one year of very fast growth off a small base, so its long-run elasticity is "
         "probably lower. OpenAI's comes from the company's own multi-year forecast.\n",
         "## Inputs\n", "| Lab | Input | Low | Mid | High |", "|---|---|---|---|---|"]
    for lab, D in (("Anthropic", A), ("OpenAI", O)):
        for k, nm in (("R0", "revenue R0 ($bn/yr, recognized)"), ("m", "gross margin m"), ("o", "other opex share o"),
                      ("S0", "training spend S0 ($bn/yr)"), ("r", "cost of capital r")):
            L.append(f"| {lab} | {nm} | {D[k][0]:.3g} | {D[k][1]:.3g} | {D[k][2]:.3g} |")
        L.append(f"| {lab} | θ (model units; per ECI point in brackets) | | {D['theta']:.2f} ({D['theta_eci']:.4f}) | |")
        p = prem[lab]
        L.append(f"| {lab} | frontier premium π (frontier-time share {p['share']:.1%} × spell premium) | {p['pi'][0]:.1%} | {p['pi'][1]:.1%} | {p['pi'][2]:.1%} |")
    L.append(f"| Anthropic | market value ($bn) | {A_mv[0]:.0f} | {A_mv[1]:.0f} | {A_mv[2]:.0f} |")
    L.append(f"| OpenAI | market value ($bn, private) | {O_mv[0]:.0f} | {O_mv[1]:.0f} | {O_mv[2]:.0f} |")
    top = ", ".join(f"{k} {v:.0%}" for k, v in list(share.items())[:6])
    L.append(f"\nFrontier-time shares, all 56 benchmarks: {top}.\n")
    L.append("**Mistral is not computed.** `financials.csv` has no training spend, margin or operating figures for Mistral, only a run-rate of 0.4 and a valuation of 24, "
             "so both versions would need invented inputs (ground rule 1). xAI, Google DeepMind and Meta are outside Part B by design.\n")
    L.append("## Results (years of runway; mid, with the band in brackets)\n")
    L.append("The band runs from every input at its runway-*shortening* end to every input at its *lengthening* end, including the λ band and the market-value band.\n")
    L.append("| Lab | H | Training growth μ_S | V1 break-even | V2 valuation-implied |")
    L.append("|---|---|---|---|---|")
    for (lab, H, mu), v in R.items():
        mus = "parity (π = 0), 0.45" if mu == "parity" else f"{mu}"
        L.append(f"| {lab} | {H} | {mus} | **{fmtY(v['V1'])}** [{fmtY(v['V1_band'][0])}, {fmtY(v['V1_band'][1])}] | "
                 f"**{fmtY(v['V2'])}** [{fmtY(v['V2_band'][0])}, {fmtY(v['V2_band'][1])}] |")
    L.append(f"\nAnthropic V2 at the derived fully diluted value (${fd_mv:.0f}bn, sensitivity only): {fmtY(fdA)} years.\n")
    L.append("'never' means no runway clears the bar within the simulation. '~0' means the bar is cleared even at the lowest ceiling on the grid "
             "(Kmax = 1.05 K0). Capability can still grow a little before the ceiling binds, so '~0' means *no meaningful further progress is required*, "
             "not that capability stops dead.\n")
    L.append("## Implied revenue response per ECI point (the 'implied volatility' analogue)\n")
    L.append("Turn the question around. If capability keeps growing for Y more years, **what revenue response per ECI point does each valuation require?** "
             "Compare that with what each lab has actually shown or projected. Mid inputs, H = 10, μ_S = 0.45. Values are log-revenue per ECI point, "
             "with the % change per point in brackets.\n")
    L.append("| Runway Y (years) | Anthropic required ($1.43tn) | OpenAI required ($852bn) |\n|---|---|---|")
    def pct(x):
        return "not reachable (> 0.5)" if not np.isfinite(x) else f"{x:.4f} ({np.expm1(x):.1%})"
    for Yt in (1, 2, 3, 5, 8, 12):
        L.append(f"| {Yt} | {pct(A['implied'][('Anthropic', Yt)])} | {pct(A['implied'][('OpenAI', Yt)])} |")
    L.append(f"\n**Realized or projected:** Anthropic **{A['theta_eci']:.4f}** ({np.expm1(A['theta_eci']):.1%} per point), from its recognized revenue against the "
             f"observed ECI frontier, 2025-07 → 2026-05. OpenAI **{O['theta_eci']:.4f}** ({np.expm1(O['theta_eci']):.1%} per point), from its own 2026 → 2030 projection.\n")
    L.append("## How much θ and μ_S matter (H = 10, mid inputs)\n")
    for lab in ("Anthropic", "OpenAI"):
        g = G[lab]
        L.append(f"**{lab}** (calibrated θ = {(A if lab == 'Anthropic' else O)['theta']:.2f}). Cells are V1 / V2:\n")
        piv = g.assign(cell=g.V1 + " / " + g.V2).pivot(index="theta", columns="mu_S", values="cell")
        L.append("| θ | " + " | ".join(f"μ_S = {c}" for c in piv.columns) + " |")
        L.append("|---|" + "---|" * len(piv.columns))
        for th, r in piv.iterrows():
            L.append(f"| {th:.2f} | " + " | ".join(r.values) + " |")
        L.append("")
    L.append("## Sensitivity: tornado (H = 10)\n")
    L.append("![tornado](figures/p5_tornado.png)\n")
    for (lab, v), (y0, d) in T.items():
        fin = d[(d.low < NEVER) & (d.high < NEVER)]
        nev = d[(d.low >= NEVER) | (d.high >= NEVER)]
        msg = f"- **{lab} {v}** (mid {'never' if y0 >= NEVER else f'{y0:.1f} years'}): "
        if y0 >= NEVER:
            reach = d[(d.low < NEVER) | (d.high < NEVER)]
            msg += ("inputs that, moved alone, bring it within reach: " + ", ".join(
                f"{r.input} ({'never' if r.low >= NEVER else f'{r.low:.1f}'} / {'never' if r.high >= NEVER else f'{r.high:.1f}'})" for r in reach.itertuples())
                    if len(reach) else "no single input brings it within reach.")
            L.append(msg); continue
        if len(nev):
            msg += "inputs that can push it to *never*: " + ", ".join(nev.input) + ". "
        if len(fin) and fin.swing.max() < 0.05:
            msg += "runway stays ≈ 0 under every single-input change."
        elif len(fin):
            t_ = fin.iloc[-1]
            msg += f"Largest finite swing: {t_.input} ({t_.low:.1f} → {t_.high:.1f} years)."
        L.append(msg)
    L.append("\n## Run-rate sensitivity (run-rate revenue in place of recognized revenue; never mixed)\n")
    L.append("| Lab | Run-rate level | R0 ($bn) | V1 | V2 |\n|---|---|---|---|---|")
    for (lab, lvl), (R0, v1, v2) in rr.items():
        L.append(f"| {lab} | {lvl} | {R0:.0f} | {fmtY(v1)} | {fmtY(v2)} |")
    L.append("\nThe labs may define run-rate differently (ground rule 2), so the two run-rate rows aren't directly comparable.\n")
    L.append("## Provenance flags (every press-reported or derived input that drives a result)\n")
    L.append("| Lab | Input | Flag |\n|---|---|---|")
    for lab, name, note in FLAGS:
        L.append(f"| {lab} | {name} | {note} |")
    L.append("\n- The `low`-confidence row (Anthropic's $832bn compute commitments) is **not used** anywhere, so it was not verified.")
    L.append("- Anthropic's Q3 compute split was **not verified**: the S-1/A and 424B4 are >10 MB, and EDGAR blocks undeclared clients. H1 × 2 is used instead.\n")
    L.append("## Interpretation\n\n_(added after review)_\n")
    (CFG.OUT / "implied_runway_lawofmotion.md").write_text("\n".join(L))


def _attach():
    import interp
    interp.attach("implied_runway_lawofmotion")


def main():
    out = _main()
    _attach()
    return out


if __name__ == "__main__":
    main()
