"""Prompt 5, rebuilt: what valuations imply, without the capability model on the critical path.
A. required ECI progress   B. iso-valuation curve (theta_E, dE*)   C. reverse DCF (capability-free).
Writes output/implied_bet.md, output/p5b_results.json, figures/p5b_iso.png."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as CFG
import eci
import valuation as V
from run_p5 import row, src

FLAGS = []
NOW = pd.Timestamp("2026-12-10")
FX = pd.read_csv(CFG.DATA / "filing_extract.csv")


def fx(item, period):
    """Primary-filing value (Anthropic S-1/A No. 3), USD bn."""
    return float(FX[(FX.item == item) & (FX.period == period)].value.iloc[0]) / 1000


def eci_at(date):
    return eci.eci_frontier_at(date)


def progress_rates():
    f = eci.frontier()
    full = np.polyfit(f.t, f.front, 1)[0]
    g = f[f.date >= pd.Timestamp("2024-01-01")]
    since24 = np.polyfit(g.t, g.front, 1)[0]
    last12 = eci_at(NOW) - eci_at(NOW - pd.DateOffset(years=1))
    return {"2023-26 linear": full, "2024-26 linear": since24, "last 12 months": last12}


def anthropic_windows():
    """Recognized revenue per observed ECI frontier point, over every window the filings allow."""
    fy25 = fx("revenue", "FY2025")             # PRIMARY FILING: 4.585bn (financials.csv's 10bn was a press approximation)
    h1 = float(row("Anthropic", "revenue", "H1_2026")["mid"])
    m9 = float(row("Anthropic", "revenue", "9M_2026")["mid"])
    q2 = 11.6                                         # operating_income row note: "On 11.6bn Q2 revenue"
    q1, q3 = h1 - q2, m9 - h1
    FLAGS.append(("Anthropic", "quarterly revenue", f"Q2 = 11.6 from the operating_income row note; Q1 = H1 − Q2 = {q1:.3f}; "
                  f"Q3 = 9M − H1 = {q3:.3f} (derived from filing figures read via secondary sources)"))
    pts = {"FY2025": (fy25, "2025-07-01"), "Q1_2026": (q1 * 4, "2026-02-14"), "Q2_2026": (q2 * 4, "2026-05-16"),
           "Q3_2026": (q3 * 4, "2026-08-15"), "9M_2026": (m9 * 4 / 3, "2026-05-16")}
    out = []
    for a, b in (("FY2025", "9M_2026"), ("Q1_2026", "Q2_2026"), ("Q2_2026", "Q3_2026"), ("Q1_2026", "Q3_2026")):
        (ra, da), (rb, db) = pts[a], pts[b]
        dE = eci_at(db) - eci_at(da)
        yrs = (pd.Timestamp(db) - pd.Timestamp(da)).days / 365.25
        out.append(dict(window=f"{a} → {b}", lnR=np.log(rb / ra), dE=dE, years=yrs,
                        theta_E=np.log(rb / ra) / dE, g_rev=np.log(rb / ra) / yrs))
    return pd.DataFrame(out), pts


def inputs():
    rev9, cogs9, comp9, opex9 = fx("revenue", "9M_2026"), fx("cost_of_revenue", "9M_2026"), fx("compute_and_infrastructure", "9M_2026"), fx("total_operating_expenses", "9M_2026")
    h1_rev, h1_cogs, h1_comp = (float(row("Anthropic", "revenue", "H1_2026")["mid"]), float(row("Anthropic", "cost_of_revenue", "H1_2026")["mid"]),
                                float(row("Anthropic", "compute_and_infra_total", "H1_2026")["mid"]))
    q3_rev, q3_cogs, q3_comp = rev9 - h1_rev, cogs9 - h1_cogs, comp9 - h1_comp
    m9 = 1 - cogs9 / rev9
    s9 = (comp9 - cogs9) / rev9                    # non-inference compute share (training proxy)
    o9 = (opex9 - cogs9 - (comp9 - cogs9)) / rev9  # everything else (personnel, S&M, G&A, partnerships)
    A = dict(m=m9, o=o9, S0=(q3_comp - q3_cogs) * 4, r=0.11, R_now=q3_rev * 4, s_share=s9, oi=m9 - s9 - o9)
    FLAGS.append(("Anthropic", "cost structure (m, o, training share)", f"PRIMARY FILING, 9M_2026: gross margin m = 1 − cost of revenue/revenue = {m9:.3f}; "
                  f"non-inference compute (compute & infrastructure − cost of revenue) = {s9:.3f} of revenue; other operating expenses o = {o9:.3f}. "
                  f"Together they reproduce the reported 9M operating margin m − s − o = {m9 - s9 - o9:.3f} (operating loss 1.26bn on 33.2bn). Includes stock-based compensation"))
    FLAGS.append(("Anthropic", "revenue today and training spend", f"Q3_2026 = 9M (filing) − H1 (S-1 via secondary): revenue {q3_rev:.3f} → ×4 = {q3_rev * 4:.1f}bn; "
                  f"non-inference compute {q3_comp - q3_cogs:.3f} → ×4 = {(q3_comp - q3_cogs) * 4:.1f}bn. "
                  "Same quarter for both, fixing an earlier mismatch (Q3 revenue with H1 training). Revenue lies inside the press run-rate band (validation only)"))
    O = dict(m=float(row("OpenAI", "adjusted_gross_margin")["mid"]), S0=float(row("OpenAI", "training_spend_planned", "FY2026")["mid"]),
             r=0.16, R_now=float(row("OpenAI", "revenue_projected", "FY2026")["mid"]))
    burn = row("OpenAI", "cash_burn")
    O["o_band"] = {"low burn (25bn)": O["m"] + (float(burn["low"]) - O["S0"]) / O["R_now"],
                   "Anthropic proxy": A["o"],
                   "high burn (45bn)": O["m"] + (float(burn["mid"]) - O["S0"]) / O["R_now"]}
    FLAGS.append(("OpenAI", "all inputs", "press-reported (med): FY2026 revenue PROJECTION, FY2025 adjusted gross margin, FY2026 training PLAN, cash burn"))
    FLAGS.append(("OpenAI", "opex share o", "no OpenAI opex figure; results reported CONDITIONALLY on o ∈ {low-burn-implied, Anthropic proxy, high-burn-implied}. "
                  "With o ≥ m extra revenue loses money and no capability path reaches the valuation, by construction"))
    mc = row("Anthropic", "market_cap")
    A_mv = {k: float(mc[k]) * 1000 for k in ("low", "mid", "high")}
    FLAGS.append(("Anthropic", "market value", f"financials.csv market_cap band (press/quote sites); EV = equity value (no net cash in data)"))
    O_mv = {"low": 852 * 0.75, "mid": 852.0, "high": 852 * 1.25}
    FLAGS.append(("OpenAI", "market value", "private valuation 852bn (press); default ±25% band"))
    return A, O, A_mv, O_mv


def r_now_extrapolated(R_ref, ref_date, theta_E):
    """Reality check only: revenue today if theta_E had held since the revenue figure's reference date."""
    return R_ref * np.exp(theta_E * (eci_at(NOW) - eci_at(ref_date)))


def lab_inp(L, o=None):
    return dict(R_now=L["R_now"], m=L["m"], o=L["o"] if o is None else o, S0=L["S0"], r=L["r"])


THETA_GRID = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10]


def _main():
    vs = progress_rates()
    v_mid = vs["2023-26 linear"]
    win, pts = anthropic_windows()
    A, O, A_mv, O_mv = inputs()
    thA = float(win.loc[0, "theta_E"])                 # FY2025 -> 9M_2026 (the window used before)
    g_O = np.log(float(row("OpenAI", "revenue_projected", "FY2030")["mid"]) / O["R_now"]) / 4

    # ── A. required progress, across revenue responses (theta_E is not measurable as a durable elasticity) ──
    g_O_name = "OpenAI projection"
    A_rows = []
    def addA(lab, oname, o, L, mv, th, v, vname, mu, Mname, M, tag):
        inp = lab_inp(L, o)
        r2 = V.required_progress(inp, th, v, mv, mu, M)
        r1 = V.breakeven_progress(inp, th, v, 10, mu, M)
        A_rows.append(dict(lab=lab, opex=oname, theta_E=th, tag=tag, v_name=vname, v=v, mu_S=mu, M=Mname,
                           dE_V2=r2["dE"], yrs_V2=r2["years"], st_V2=r2["status"], dE_V1=r1["dE"], yrs_V1=r1["years"], st_V1=r1["status"]))
    thO = g_O / v_mid
    grid_A = sorted(set(THETA_GRID + [round(thO, 4)]))
    for th in grid_A:
        tag = "OpenAI projection" if abs(th - thO) < 1e-4 else ""
        addA("Anthropic", "calibrated", A["o"], A, A_mv["mid"], th, v_mid, "mid", 0.45, "0", 0.0, tag)
        for oname, o in O["o_band"].items():
            addA("OpenAI", oname, o, O, O_mv["mid"], th, v_mid, "mid", 0.45, "0", 0.0, tag)
    # robustness at two revenue responses
    for th in (0.03, 0.05):
        for vname, v in vs.items():
            for mu in (0.45, 0.71):
                for Mname, M in (("0", 0.0), ("S0", A["S0"])):
                    addA("Anthropic", "calibrated", A["o"], A, A_mv["mid"], th, v, vname, mu, Mname, M, "robustness")
    Atab = pd.DataFrame(A_rows)

    # ── V1: continue vs stop, with Part A's obsolescence rates ─────────────
    import json as _j
    d = _j.loads((CFG.OUT / "p3_results.json").read_text())["deltas"]
    deltas = {"price decay (1.79)": d["price_all_priced"]["delta"], "lab-level catch-up (2.25)": d["catchup_lab_all_56"]["delta"],
              "usage decay (5.88)": d["usage_openrouter"]["delta"]}
    V1 = []
    for lab, L, olist in (("Anthropic", A, {"calibrated": A["o"]}), ("OpenAI", O, O["o_band"])):
        for oname, o in olist.items():
            for dname, dl in deltas.items():
                for mu in (0.45, 0.71):
                    th, st, n0 = V.breakeven_theta(lab_inp(L, o), v_mid, 10, mu, dl)
                    V1.append(dict(lab=lab, opex=oname, delta=dname, mu_S=mu, theta_BE=th, status=st, npv_defence=n0))
    V1 = pd.DataFrame(V1)

    # ── B. iso-valuation curves ─────────────────────────────────────────────
    thetas = np.linspace(0.004, 0.24, 120)
    iso = []
    for lab, L, mv, olist in (("Anthropic", A, A_mv, {"calibrated": A["o"]}), ("OpenAI", O, O_mv, O["o_band"])):
        for oname, o in olist.items():
            for mvname in ("low", "mid", "high"):
                for th in thetas:
                    r2 = V.required_progress(lab_inp(L, o), th, v_mid, mv[mvname])
                    iso.append(dict(lab=lab, o_name=oname, mv=mvname, theta_E=th, dE=r2["dE"], status=r2["status"]))
    iso = pd.DataFrame(iso)

    # ── C. reverse DCF: years of growth at the observed revenue growth rate ─
    C_rows = []
    for _, w in win.iterrows():
        for mu in (0.45, 0.71):
            inp = lab_inp(A)
            T, st = V.implied_years_growth(inp, w.g_rev, A_mv["mid"], mu)
            C_rows.append(dict(lab="Anthropic", growth_from=w.window, g_rev=w.g_rev, mu_S=mu, years=T, status=st,
                               eci_equiv=T * v_mid if np.isfinite(T) else np.inf))
    for oname, o in O["o_band"].items():
        for mu in (0.45, 0.71):
            inp = lab_inp(O, o)
            T, st = V.implied_years_growth(inp, g_O, O_mv["mid"], mu)
            C_rows.append(dict(lab="OpenAI", growth_from=f"projection 2026→2030; o = {oname}", g_rev=g_O, mu_S=mu, years=T,
                               status=st, eci_equiv=T * v_mid if np.isfinite(T) else np.inf))
    Ctab = pd.DataFrame(C_rows)

    # reality check: revenue today implied by each window's theta vs reported run-rate
    rr = row("Anthropic", "run_rate_revenue")
    refs = {"FY2025 → 9M_2026": (float(row("Anthropic", "revenue", "9M_2026")["mid"]) * 4 / 3, "2026-05-16"),
            "Q1_2026 → Q2_2026": (pts["Q2_2026"][0], "2026-05-16"), "Q2_2026 → Q3_2026": (pts["Q3_2026"][0], "2026-08-15"),
            "Q1_2026 → Q3_2026": (pts["Q3_2026"][0], "2026-08-15")}
    check = [dict(window=w.window, theta_E=w.theta_E, implied_R_now=r_now_extrapolated(*refs[w.window], w.theta_E)) for _, w in win.iterrows()]

    # ── Quarterly panel (S-1 + S-1/A): ln(quarterly revenue x4) on the ECI frontier at quarter midpoints ──
    import statsmodels.api as sm
    qs = [("Q1_2025", "2025-02-14"), ("Q2_2025", "2025-05-16"), ("Q3_2025", "2025-08-15"), ("Q4_2025", "2025-11-15"),
          ("Q1_2026", "2026-02-14"), ("Q2_2026", "2026-05-16"), ("Q3_2026", "2026-08-15")]
    qd = pd.DataFrame([dict(q=q, date=d, R=4 * float(row("Anthropic", "revenue", q)["mid"]), E=eci_at(d)) for q, d in qs])
    qreg = {}
    for name, sub in (("all 7 quarters (2025Q1–2026Q3)", qd), ("2026 quarters only", qd.iloc[4:]), ("2025 quarters only", qd.iloc[:4])):
        X = sm.add_constant(sub.E.to_numpy())
        f = sm.OLS(np.log(sub.R.to_numpy()), X).fit()
        qreg[name] = dict(n=len(sub), theta=float(f.params[1]), se=float(f.bse[1]))
    # commitments validation: committed compute spend before end-2030 vs the model's training path
    commit = float(row("Anthropic", "compute_commitments_unstarted")["mid"])
    t_ = np.linspace(0, 4.06, 4001)                  # 2026-12-10 -> 2030-12-31
    train_path = float(np.trapezoid(A["S0"] * np.exp(0.45 * t_), t_))
    infer_path = float(np.trapezoid((1 - A["m"]) * A["R_now"] * np.exp(thO * v_mid * t_), t_))

    # ── Sensitivity (round-4 review): Anthropic dE* at two revenue responses, one input at a time ──
    d3 = _j.loads((CFG.OUT / "p3_results.json").read_text())["deltas"]
    dl = d3["catchup_lab_all_56"]["delta"]
    sens = []
    for th in (thO, 0.02):
        base = dict(inp=lab_inp(A), v=v_mid, mv=A_mv["mid"], mu=0.45, M=0.0, tail=0.0)
        def run(label, **kw):
            c = {**base, **kw}
            r2 = V.required_progress(c["inp"], th, c["v"], c["mv"], c["mu"], c["M"], tail_decay=c["tail"])
            sens.append(dict(theta_E=th, change=label, dE=r2["dE"], years=r2["years"], status=r2["status"], exit=r2["upper_exit_years"]))
        run("base")
        run("r = 0.08", inp={**lab_inp(A), "r": 0.08}); run("r = 0.15", inp={**lab_inp(A), "r": 0.15})
        run("μ_S = 0.71", mu=0.71); run("maintenance M = S0", M=A["S0"])
        run(f"v = {vs['2024-26 linear']:.1f}", v=vs["2024-26 linear"])
        run("market value low (1.27tn)", mv=A_mv["low"]); run("market value high (1.72tn)", mv=A_mv["high"])
        for k in (0.75, 0.5):
            run(f"training spend × {k} (part of non-inference compute is not training)", inp={**lab_inp(A), "S0": A["S0"] * k})
        run("training spend at 9M-average level (9M share × Q3 revenue)", inp={**lab_inp(A), "S0": A["s_share"] * A["R_now"]})
        run(f"only this lab stops: tail decays at δ_lab = {dl:.2f}", tail=dl)
        run("only this lab stops: tail decays at δ = 0.5", tail=0.5)
        aged = A["R_now"] * np.exp(th * (eci_at(NOW) - eci_at("2026-08-15")))
        run("revenue aged from mid-Aug to today at θ_E", inp={**lab_inp(A), "R_now": aged})
    sens = pd.DataFrame(sens)

    # ── Reality check at the run-rate's own dates (round-4 review: date mismatch) ──
    rr_pts = {"2026-07-31": (float(rr["low"]), "Reuters via Bloomberg Gov, med"), "2026-10-31": (float(rr["high"]), "Sacra estimate, low")}
    check2 = []
    for c in check:
        R_ref, ref_date = refs[c["window"]]
        for dte, (rep, srcn) in rr_pts.items():
            if pd.Timestamp(dte) <= pd.Timestamp(ref_date):
                continue
            check2.append(dict(window=c["window"], date=dte, extrapolated=R_ref * np.exp(c["theta_E"] * (eci_at(dte) - eci_at(ref_date))),
                               reported=rep, source=srcn))
    check2 = pd.DataFrame(check2)

    # ── OpenAI: threshold is the ratio mu_S / v; mu_S sweep at its projected response, low-burn opex ──
    o_low = O["o_band"]["low burn (25bn)"]
    mu_sweep = []
    for mu in (0.40, 0.45, 0.50, 0.55, 0.60, 0.71):
        r2 = V.required_progress(lab_inp(O, o_low), thO, v_mid, O_mv["mid"], mu)
        mu_sweep.append(dict(mu_S=mu, dE=r2["dE"], years=r2["years"], status=r2["status"], ratio=mu / v_mid))
    mu_sweep = pd.DataFrame(mu_sweep)
    FLAGS.append(("OpenAI", "cash burn 25bn", "the 25bn figure is the EARLIER forecast in financials.csv, superseded by 45bn; the only reachable OpenAI case rests on it. "
                  "OpenAI's margin is FY2025 while revenue, training and burn are FY2026"))

    # ── V1 across horizons and stop-decay (round-4: delta barely matters; training growth drives it) ──
    V1h = []
    for lab, L, o in (("Anthropic", A, A["o"]), ("OpenAI", O, o_low)):
        for H in (5, 10, 15):
            for dname, dd in (("0 (keeps all revenue)", 0.0), ("1.79", 1.79), ("2.25", dl), ("5.88", 5.88), ("∞ (instant exit)", 1e6)):
                th, st, n0 = V.breakeven_theta(lab_inp(L, o), v_mid, H, 0.45, dd)
                V1h.append(dict(lab=lab, H=H, delta=dname, theta_BE=th, status=st))
    V1h = pd.DataFrame(V1h)

    # ── Final-review additions: common discount rate, matched changes for both labs, lab-only-stop delta sweep ──
    matched = []
    for lab, L, o, mvd in (("Anthropic", A, A["o"], A_mv), ("OpenAI", O, o_low, O_mv)):
        def go(label, inp=None, mv=None, tail=0.0):
            r2 = V.required_progress(inp or lab_inp(L, o), thO, v_mid, mv or mvd["mid"], 0.45, 0.0, tail_decay=tail)
            matched.append(dict(lab=lab, change=label, dE=r2["dE"], years=r2["years"], status=r2["status"]))
        go("base (own discount rate)")
        go("common r = 0.11", inp={**lab_inp(L, o), "r": 0.11})
        go("r = 0.08", inp={**lab_inp(L, o), "r": 0.08})
        go("market value low", mv=mvd["low"])
        go(f"only this lab stops (δ_lab = {dl:.2f})", tail=dl)
    matched = pd.DataFrame(matched)
    tail_sweep = []
    for dd in (0.5, 1.79, dl, 3.15, 5.88, 1e6):
        r2 = V.required_progress(lab_inp(A), thO, v_mid, A_mv["mid"], 0.45, 0.0, tail_decay=dd)
        tail_sweep.append(dict(delta=dd, dE=r2["dE"]))
    tail_sweep = pd.DataFrame(tail_sweep)

    plot(iso, win, g_O, vs, v_mid)
    _V1 = V1
    res = dict(v=vs, windows=win.to_dict(orient="records"), theta_O={k: g_O / v for k, v in vs.items()}, g_O=g_O,
               inputs={"Anthropic": {k: v for k, v in A.items()}, "OpenAI": {k: v for k, v in O.items()}},
               mv={"Anthropic": A_mv, "OpenAI": O_mv}, A=Atab.to_dict(orient="records"), C=Ctab.to_dict(orient="records"),
               check=check, run_rate=[float(rr["low"]), float(rr["high"])], flags=FLAGS)
    (CFG.OUT / "p5b_results.json").write_text(json.dumps(res, indent=1, default=lambda x: None if (isinstance(x, float) and not np.isfinite(x)) else float(x)))
    res["V1"] = V1.to_dict(orient="records")
    res["sens"] = sens.to_dict(orient="records"); res["check2"] = check2.to_dict(orient="records")
    res["mu_sweep"] = mu_sweep.to_dict(orient="records"); res["V1h"] = V1h.to_dict(orient="records")
    res["matched"] = matched.to_dict(orient="records"); res["tail_sweep"] = tail_sweep.to_dict(orient="records")
    res["qreg"] = qreg; res["quarters"] = qd.to_dict(orient="records")
    res["commit_check"] = dict(committed_before_2031=451.6, total_commitments=commit, model_training_to_2031=train_path, model_inference_to_2031=infer_path)
    (CFG.OUT / "p5b_results.json").write_text(json.dumps(res, indent=1, default=lambda x: None if (isinstance(x, float) and not np.isfinite(x)) else float(x)))
    write_md(vs, v_mid, win, thA, g_O, A, O, A_mv, O_mv, Atab, iso, Ctab, check, rr, V1, sens, check2, mu_sweep, V1h, matched, tail_sweep, qreg, qd, res["commit_check"])


def plot(iso, win, g_O, vs, v_mid):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, lab in enumerate(("Anthropic", "OpenAI")):
        s = iso[iso.lab == lab]
        for (oname, mv), g in s.groupby(["o_name", "mv"]):
            g = g[np.isfinite(g.dE)]
            if not len(g):
                continue
            ls = {"low": ":", "mid": "-", "high": "--"}[mv]
            ax[i].plot(g.theta_E, g.dE, ls, label=(f"opex {oname}, " if lab == "OpenAI" else "") + f"market value {mv}")
        ax[i].set_yscale("log")
        y_top = ax[i].get_ylim()[1]
        if lab == "Anthropic":
            for _, w in win.iterrows():
                ax[i].axvline(w.theta_E, color="grey", lw=0.8, alpha=0.7)
                ax[i].text(w.theta_E, y_top, " " + w.window.replace("_2026", "").replace("_", " "), rotation=90, fontsize=6, va="top")
        else:
            for k, v in vs.items():
                ax[i].axvline(g_O / v, color="grey", lw=0.8, alpha=0.7)
            ax[i].text(g_O / v_mid, y_top, " own 2026-30 projection", rotation=90, fontsize=6, va="top")
            ax[i].text(0.13, 12, "opex at proxy or high-burn level:\nnot reachable at any θ_E", fontsize=7, ha="center")
        for yrs in (1, 3, 5, 10):
            ax[i].axhline(yrs * v_mid, color="k", lw=0.4, alpha=0.4)
            ax[i].text(0.235, yrs * v_mid, f"{yrs}y", fontsize=6, va="bottom", ha="right")
        ax[i].set_xlim(0, 0.24)
        ax[i].set_xlabel("revenue response θ_E (log-revenue per ECI point)")
        ax[i].set_ylabel("further ECI points required (ΔE*)"); ax[i].set_title(f"{lab}: combinations that justify the valuation")
        ax[i].legend(fontsize=6, loc="upper right")
    plt.tight_layout(); fig.savefig(CFG.FIG / "p5b_iso.png", dpi=140); plt.close()


def fmt(x, st):
    return "never" if st == "unreachable" else ("0 (already met)" if st == "at_zero" else f"{x:.0f}")


def write_md(vs, v_mid, win, thA, g_O, A, O, A_mv, O_mv, Atab, iso, Ctab, check, rr, V1, sens, check2, mu_sweep, V1h, matched, tail_sweep, qreg, qd, cc):
    L = ["# Prompt 5 (rebuilt): what the valuations imply\n",
         "The earlier version ran through paper 1's law of motion and a logistic ceiling. It failed three independent reviews: "
         "the capability scale was unidentified, the runway definition saturated, and θ came from a single window. That version is kept as an appendix "
         "(`implied_runway_lawofmotion.md`). This rebuild takes the capability model **off the critical path**. Every number rests on observables and labeled assumptions.\n",
         "## Setup\n",
         "- **Progress.** The ECI frontier rises at an observed rate v until a further ΔE* points have arrived, then stops. "
         + ", ".join(f"{k}: {v:.1f}/yr" for k, v in vs.items()) + f". The mid value is {v_mid:.1f}.",
         "- **Revenue.** Revenue responds to progress with θ_E, in log-revenue per ECI point: R(t) = R_now·exp(θ_E·ΔECI(t)). "
         "R_now is the latest *recognized* revenue (Anthropic: Q3_2026 × 4; OpenAI: FY2026 projection).",
         "- **Costs and value.** FCF = (m − o)·R − S. Training S grows at μ_S while progress continues, then drops to maintenance M ∈ {0, S0}. "
         "EV is the PV of FCF at Section 4 r, with a perpetuity after progress stops. There is no horizon artifact and no ceiling to saturate.",
         "- **Three readings of the same price.** (A) the further ECI progress required at the lab's measured θ_E; (B) the full iso-value curve of (θ_E, ΔE*); "
         "(C) a reverse DCF giving the years of growth at the lab's *observed revenue growth rate*, with no capability concept at all.\n",
         "## Anthropic's revenue response per ECI point, across every window the filings allow\n",
         "| Window | Δln revenue | ΔECI | Years | θ_E (log-revenue per point) | % per point | Revenue growth (/yr) |", "|---|---|---|---|---|---|---|"]
    for _, w in win.iterrows():
        L.append(f"| {w.window} | {w.lnR:.2f} | {w.dE:.1f} | {w.years:.2f} | {w.theta_E:.4f} | {np.expm1(w.theta_E):.1%} | {w.g_rev:.2f} |")
    L.append("\n**Quarterly regression (S-1 quarterly table + S-1/A).** ln(quarterly recognized revenue × 4) on the ECI frontier at each quarter's midpoint:\n")
    L.append("| Sample | Quarters | θ_E (log-revenue per point) | SE | % per point |\n|---|---|---|---|---|")
    for k, v in qreg.items():
        L.append(f"| {k} | {v['n']} | {v['theta']:.4f} | {v['se']:.4f} | {np.expm1(v['theta']):.1%} |")
    L.append("\n**Validation of the training-growth assumption.** Anthropic's S-1/A reports ~$451.6bn of committed spend before end-2030, substantially all compute "
             f"and infrastructure. Over the same window, the model's training path (S0 = {A['S0']:.1f}bn growing at 45%/yr) sums to ${cc['model_training_to_2031']:.0f}bn, "
             f"and its inference cost at the projected response to ${cc['model_inference_to_2031']:.0f}bn, a total of ${cc['model_training_to_2031'] + cc['model_inference_to_2031']:.0f}bn. "
             "The assumption is of the same order as the lab's own commitments.\n")
    L.append(f"\nOpenAI's own 2026→2030 projection implies revenue growth of {g_O:.3f}/yr, that is θ_E = "
             + ", ".join(f"{g_O / v:.4f} at v = {v:.1f}" for v in vs.values()) + ".\n")
    L.append("**Reality check at the run-rate's own dates.** Recognized revenue extrapolated at each window's θ_E is compared with the reported run-rate "
             "(a different revenue definition, so this is a loose plausibility check and is not mixed into any calculation):\n")
    L.append("| Window | Date | Extrapolated ($bn) | Reported run-rate ($bn) | Source |\n|---|---|---|---|---|")
    for _, c in check2.iterrows():
        L.append(f"| {c.window} | {c.date} | {c.extrapolated:.0f} | {c.reported:.0f} | {c.source} |")
    L.append("\nWith FY2025 revenue taken from the filing ($4.585bn), every window gives 16–25% per point, and by end-October every extrapolation overshoots the "
             "reported run-rate (by 1.5–2.7×). The 2025–26 response reflects a one-off adoption surge, not a durable elasticity. θ_E is therefore varied below, "
             "and the filing windows serve as an upper envelope.\n")
    L.append(f"## A. Further ECI progress each valuation requires (Anthropic ${A_mv['mid'] / 1000:.2f}tn, OpenAI ${O_mv['mid']:.0f}bn)\n")
    L.append(f"Revenue today: Anthropic ${A['R_now']:.1f}bn (Q3_2026 recognized × 4), OpenAI ${O['R_now']:.1f}bn (FY2026 projection). "
             f"v = {v_mid:.1f} ECI/yr, μ_S = 0.45, maintenance 0. θ_E is varied because no filing window gives a durable value (see the reality check). "
             "Each cell is ΔE*, the ECI points of further progress at which EV = market value (V2), with years at v in brackets.\n")
    L.append("| θ_E | % per point | Anthropic | OpenAI, o low-burn | OpenAI, o proxy | OpenAI, o high-burn |")
    L.append("|---|---|---|---|---|---|")
    main = Atab[Atab.tag != "robustness"]
    for th, g in main.groupby("theta_E"):
        a = g[g.lab == "Anthropic"].iloc[0]
        def c(x, st, y):
            return fmt(x, st) + ("" if not np.isfinite(y) or st != "ok" else f" ({y:.1f}y)")
        cells = [c(a.dE_V2, a.st_V2, a.yrs_V2)]
        for oname in O["o_band"]:
            o_ = g[(g.lab == "OpenAI") & (g.opex == oname)].iloc[0]
            cells.append(c(o_.dE_V2, o_.st_V2, o_.yrs_V2))
        tag = " (OpenAI's projection)" if (g.tag == "OpenAI projection").any() else ""
        L.append(f"| {th:.4f}{tag} | {np.expm1(th):.1%} | " + " | ".join(cells) + " |")
    L.append("\n**Robustness (Anthropic V2 ΔE\*, ECI points):** progress rate, training-spend growth and maintenance spend.\n")
    L.append("| θ_E | v | μ_S | Maintenance | ΔE* (years) |\n|---|---|---|---|---|")
    for _, a in Atab[Atab.tag == "robustness"].iterrows():
        L.append(f"| {a.theta_E} | {a.v_name} ({a.v:.1f}) | {a.mu_S} | {a.M} | {fmt(a.dE_V2, a.st_V2)}"
                 + ("" if a.st_V2 != "ok" else f" ({a.yrs_V2:.1f}y)") + " |")
    L.append("\n**Value is hump-shaped when g_R < μ_S.** If revenue grows more slowly than the training bill, value first rises and then falls with more progress, so the "
             "price is met only on a bounded range of progress (for Anthropic at θ_E = 0.02, roughly 7.6–16 years). The tables report the first crossing.\n")
    L.append("\n## Sensitivity: Anthropic, one input at a time\n")
    L.append("ΔE* in ECI points (years in brackets), at OpenAI's projected response and at 2% per point. This table replaces the tornado chart.\n")
    L.append("| Change | ΔE* at θ_E = " + f"{sens.theta_E.iloc[0]:.4f}" + " | ΔE* at θ_E = 0.02 |\n|---|---|---|")
    for ch in sens.change.unique():
        cells = []
        for th in sens.theta_E.unique():
            x = sens[(sens.change == ch) & (sens.theta_E == th)].iloc[0]
            cells.append(fmt(x.dE, x.status) + ("" if x.status != "ok" else f" ({x.years:.1f}y)"))
        L.append(f"| {ch} | " + " | ".join(cells) + " |")
    b0 = sens[(sens.change == "base") & (sens.theta_E == sens.theta_E.iloc[0])].dE.iloc[0]
    fin = sens[(sens.theta_E == sens.theta_E.iloc[0]) & np.isfinite(sens.dE)].dE
    L.append(f"\nAt the projected response: base {b0:.0f} points, single-input range {fin.min():.0f}–{fin.max():.0f}. The cost structure is now measured "
             "from the filing, not calibrated as a residual, so treating part of non-inference compute as not-training changes the answer little.\n")
    L.append("\n## Matched changes for both labs (projected response; OpenAI at low-burn opex)\n")
    L.append("| Change | Anthropic ΔE* | OpenAI ΔE* |\n|---|---|---|")
    for ch in matched.change.unique():
        cells = [fmt(x.dE, x.status) + ("" if x.status != "ok" else f" ({x.years:.1f}y)") for x in matched[matched.change == ch].itertuples()]
        L.append(f"| {ch} | " + " | ".join(cells) + " |")
    L.append("\nAnthropic is discounted at 11% (public) and OpenAI at 16% (private), per brief Section 4. At a common 11%, OpenAI's requirement falls but stays well above Anthropic's.\n")
    L.append("\n**Lab-only stop across decay rates (Anthropic):** " + ", ".join(f"δ = {('∞' if x.delta > 1e5 else f'{x.delta:.2f}')}: {x.dE:.0f}" for x in tail_sweep.itertuples())
             + ". What matters is *whether* progress stops for everyone. Which measured δ is used hardly matters.\n")
    L.append("\n## OpenAI: training-growth sensitivity (projected response, low-burn opex)\n")
    L.append(f"g_R = θ_E·v exceeds μ_S once θ_E > μ_S/v. At μ_S = 0.45 that is {0.45 / v_mid:.4f}, so the 'reachability threshold' is a parameter ratio, not a finding.\n")
    L.append("| μ_S | ΔE* (years) |\n|---|---|")
    for _, x in mu_sweep.iterrows():
        L.append(f"| {x.mu_S} | {fmt(x.dE, x.status)}" + ("" if x.status != "ok" else f" ({x.years:.1f}y)") + " |")
    L.append("\nOpenAI's own 2026→27 training plan (32 → 65bn) implies μ_S ≈ 0.71.\n")
    L.append("\n## V1 across horizons and stop-decay rates\n")
    L.append("Break-even θ_E, continuing vs stopping, μ_S = 0.45. The stop-decay rate δ barely matters, because a training bill compounding at 45%/yr dominates both "
             "paths. **V1 is therefore not a channel through which Part A's obsolescence rates bite.**\n")
    L.append("| Lab | H | " + " | ".join(V1h.delta.unique()) + " |\n|---|---|" + "---|" * V1h.delta.nunique())
    for (lab, H), g in V1h.groupby(["lab", "H"]):
        L.append(f"| {lab} | {H} | " + " | ".join("never" if x.status == "never" else ("defense" if x.status == "defence_alone" else f"{x.theta_BE:.4f}") for x in g.itertuples()) + " |")
    L.append("\n## V1 detail (H = 10)\n")
    L.append("Detail at H = 10 by opex assumption and training growth. Continuing means training spend growing at μ_S, progress at v, and revenue response θ_E. "
             "Stopping means no training, with revenue decaying at δ. The table gives the **minimum θ_E at which continuing beats stopping**. As the horizon table above shows, "
             "δ barely matters. The last column (continuing with zero revenue response) is negative in every case because the training bill compounds.\n")
    L.append("| Lab | Opex | δ if it stops | μ_S | Break-even θ_E | NPV of defense alone ($bn) |\n|---|---|---|---|---|---|")
    for _, x in V1.iterrows():
        th = "defense alone" if x.status == "defence_alone" else ("never" if x.status == "never" else f"{x.theta_BE:.4f} ({np.expm1(x.theta_BE):.1%}/pt)")
        L.append(f"| {x.lab} | {x.opex} | {x.delta} | {x.mu_S} | {th} | {x.npv_defence:,.0f} |")
    L.append("\n## B. Iso-value curves\n")
    L.append("Each curve is the set of (θ_E, ΔE*) pairs at which modeled EV equals the market value (low / mid / high). Grey lines mark measured θ_E "
             "(Anthropic: the filing windows; OpenAI: the projection at each v). Horizontal lines mark 1, 3, 5 and 10 years of progress at the mid v.\n")
    L.append("![iso-value](figures/p5b_iso.png)\n")
    for lab in ("Anthropic", "OpenAI"):
        s = iso[(iso.lab == lab) & (iso.mv == "mid")]
        for oname, g in s.groupby("o_name"):
            fin = g[np.isfinite(g.dE)]
            if len(fin):
                def at(x):
                    gg = g.iloc[(g.theta_E - x).abs().argsort()[:1]]
                    return "never" if not np.isfinite(gg.dE.iloc[0]) else f"{gg.dE.iloc[0]:.0f} points"
                L.append(f"- **{lab}** ({oname}): ΔE* reachable for θ_E ≥ {fin.theta_E.min():.3f}. At θ_E ≈ 0.02 → {at(0.02)}; at ≈ 0.05 → {at(0.05)}.")
            else:
                L.append(f"- **{lab}** ({oname}): **not reachable at any θ_E in [0.004, 0.24]**.")
    L.append("\n## C. Reverse DCF (no capability concept)\n")
    L.append(f"Years of revenue growth at the observed rate that the price implies, then zero growth. The ECI equivalent is at the mid v = {v_mid:.1f}.\n")
    L.append("| Lab | Growth rate from | g (/yr) | μ_S | Implied years | ECI-equivalent points |\n|---|---|---|---|---|---|")
    for _, c in Ctab.iterrows():
        yrs = "never" if c.status == "unreachable" else ("0" if c.status == "at_zero" else f"{c.years:.1f}")
        eq = "—" if not np.isfinite(c.eci_equiv) else f"{c.eci_equiv:.0f}"
        L.append(f"| {c.lab} | {c.growth_from} | {c.g_rev:.2f} | {c.mu_S} | {yrs} | {eq} |")
    L.append("\n## Provenance flags\n\n| Lab | Input | Flag |\n|---|---|---|")
    for lab, nm, note in FLAGS:
        L.append(f"| {lab} | {nm} | {note} |")
    L.append("\n## Interpretation\n\n_(added after review)_\n")
    (CFG.OUT / "implied_bet.md").write_text("\n".join(L))


def _attach():
    import interp
    interp.attach("implied_bet")


def main():
    out = _main()
    _attach()
    return out


if __name__ == "__main__":
    main()
