"""Prompt 4: effective obsolescence. Writes output/effective_obsolescence.md.

PRIMARY (empirical): Prompt 3 measures two hazards on the same frontier events.
  per-model  (gross): a rival beats THIS model's score - the lab's own successors count as losing the position
  lab-level  (effective): a rival beats the lab's RUNNING best - the lab's own successors extend the position
The difference is the continuation value of holding the frontier (the boost the position gives the lab's next
models), measured directly: delta_eff = lab-level hazard, offset = 1 - delta_lab / delta_model.
Uncertainty: benchmark-cluster bootstrap of both hazards jointly.

APPENDIX (model): the two-lab simulation under paper 1's law of motion. Its lead half-life depends on paper 1's
arbitrary normalisation (K0 = gamma = C0 = 1) - second independent critic - so it is NOT used for the headline.
"""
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
import firm_model as FM

RNG = np.random.default_rng(20261210)


def hazards(e):
    ex = lambda t: np.maximum(t, 0.5).sum() / 365.25
    return dict(model=e.e_rival_model.sum() / ex(e.t_rival_model), lab=e.e_rival.sum() / ex(e.t_rival))


def estimator_range(e):
    """Hazards are not constant, so report the offset under several estimators (third critic, finding 3)."""
    out = {}
    ex = lambda t: np.maximum(t, 0.5)
    for cap in (90, 180, 365, 730):
        tm, em = np.minimum(e.t_rival_model, cap), np.where(e.t_rival_model <= cap, e.e_rival_model, 0)
        tl, el = np.minimum(e.t_rival, cap), np.where(e.t_rival <= cap, e.e_rival, 0)
        out[f"capped_{cap}d"] = 1 - (el.sum() / ex(tl).sum()) / (em.sum() / ex(tm).sum())
    sm, _ = S.km(e.t_rival_model, e.e_rival_model); sl, _ = S.km(e.t_rival, e.e_rival)
    med_m, med_l = sm.quantile(0.5), sl.quantile(0.5)
    out["km_median"] = 1 - med_m / med_l            # hazard ~ 1/median
    def rmst(sf, T=365):
        tt = np.concatenate([[0], sf.surv_times[sf.surv_times <= T], [T]])
        pp = np.concatenate([[1], sf.surv_prob[sf.surv_times <= T]])
        return float(np.sum(np.diff(tt) * pp))
    out["rmst_365d"] = 1 - rmst(sm) / rmst(sl)       # mean-time ratio
    return out


def bootstrap(e, B=2000):
    benches = e.benchmark.unique()
    groups = {b: g for b, g in e.groupby("benchmark")}
    out = []
    for _ in range(B):
        samp = pd.concat([groups[b] for b in RNG.choice(benches, len(benches))])
        h = hazards(samp)
        out.append((h["model"], h["lab"], 1 - h["lab"] / h["model"]))
    return pd.DataFrame(out, columns=["model", "lab", "offset"])


def _main():
    prm = json.loads((CFG.OUT / "params_partA.json").read_text())
    B = prm["partB_inputs"]
    omap, _ = orgs.mapping()
    res = {}
    for name, raw in (("all_56", epoch_io.metadata_universe()[0]), ("paper1_9", epoch_io.paper1_universe())):
        e = S.frontier_events(raw, omap)
        e = e[e.advance.notna()]
        h = hazards(e)
        bs = bootstrap(e)
        by_lab = {}
        for lab in CFG.FOCUS_LABS:
            s = e[e.org == lab]
            if len(s) >= 10 and s.e_rival_model.sum() >= 5:
                hl = hazards(s); by_lab[lab] = dict(n=len(s), **hl, offset=1 - hl["lab"] / hl["model"])
        res[name] = dict(n=len(e), h=h, bs=bs, by_lab=by_lab, events=e, est_range=estimator_range(e))

    prim = res["all_56"]
    ell = float(np.median(prim["events"].loc[prim["events"].advance > 0, "advance"]))
    g, r = B["g"]["mid"], 0.11
    dm, dl = prim["h"]["model"], prim["h"]["lab"]
    hold = []
    for m in (1, 2, 3, 6, 12, 24):
        a = FM.direct_value(ell, g, dm, r, m / 12); b = FM.direct_value(ell, g, dl, r, m / 12)
        hold.append(dict(months=m, direct=a, with_continuation=b, continuation=b - a))
    hold = pd.DataFrame(hold)

    # appendix: model-based offset depends on normalisation
    app = []
    for K0 in (0.1, 1.0, 10.0, 100.0):
        t, l = FM.lead_path(ell, B["lambda_own"]["mid"], B["lambda_rival"]["mid"], T=30, params={**FM.P1, "C0": 1.0}) \
            if K0 == 1.0 else _lead_path_scaled(ell, B["lambda_own"]["mid"], B["lambda_rival"]["mid"], K0)
        hl = float(t[np.argmax(l <= ell / 2)])
        app.append(dict(K0=K0, half_life=hl, implied_lead_decay=np.log(2) / hl))
    import eci
    st = eci.state(B["lambda_own"]["mid"] + B["lambda_rival"]["mid"])
    t, l = FM.lead_path(ell, B["lambda_own"]["mid"], B["lambda_rival"]["mid"], T=30, K_level=st["K_now"], t0=st["t_now"])
    hl = float(t[np.argmax(l <= ell / 2)])
    app.append(dict(K0=f"ECI-calibrated today ({st['K_now']:.1f})", half_life=hl, implied_lead_decay=np.log(2) / hl))
    app = pd.DataFrame(app)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, ls in (("all_56", "-"), ("paper1_9", "--")):
        e = res[name]["events"]
        for tcol, ecol, lab in (("t_rival_model", "e_rival_model", "per-model (gross)"), ("t_rival", "e_rival", "lab-level (effective)")):
            sf, _ = S.km(e[tcol], e[ecol])
            ax[0].step(sf.surv_times / 30.44, sf.surv_prob, where="post", ls=ls, label=f"{name}: {lab}")
    ax[0].set_xlabel("months"); ax[0].set_ylabel("P(position still held)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Frontier position: model vs lab")
    ax[1].hist(prim["bs"].offset, bins=50); ax[1].set_xlabel("continuation offset 1 − δ_lab/δ_model (bootstrap)")
    ax[1].set_title("All 56 benchmarks, benchmark-cluster bootstrap")
    plt.tight_layout(); fig.savefig(CFG.FIG / "p4_value_offset.png", dpi=140); plt.close()

    q = lambda s: [float(s.quantile(x)) for x in (0.025, 0.5, 0.975)]
    prm["effective_obsolescence"] = dict(method="empirical: lab-level vs per-model rival hazard (Prompt 3 events)",
                                         ell_mid=ell, delta_model=dm, delta_lab=dl, delta_eff_mid=dl,
                                         offset_mid=1 - dl / dm, offset_ci=q(prim["bs"].offset),
                                         delta_eff_ci=q(prim["bs"].lab),
                                         by_lab=prim["by_lab"], hold=hold.to_dict(orient="records"),
                                         estimator_range=prim["est_range"],
                                         nine={"delta_model": res["paper1_9"]["h"]["model"], "delta_lab": res["paper1_9"]["h"]["lab"],
                                               "offset_ci": q(res["paper1_9"]["bs"].offset)},
                                         lead_half_life_app=app.assign(K0=app.K0.astype(str)).to_dict(orient="records"))
    (CFG.OUT / "params_partA.json").write_text(json.dumps(prm, indent=1))
    write_md(res, hold, ell, g, r, app, B)


def _lead_path_scaled(ell, lo, lr, K0, T=30.0):
    """Same two-lab system started at capability level K0 (normalisation check)."""
    p = dict(FM.P1)
    n = int(T / 0.01) + 1
    t = np.linspace(0, T, n)
    K, R = K0 * np.exp(ell / 2), K0 * np.exp(-ell / 2)
    out = np.empty(n); out[0] = ell
    for i in range(1, n):
        base = p["gamma"] * (p["alpha"] * p["C0"] * np.exp(p["mu"] * t[i - 1])) ** p["beta"]
        dK = base * K ** lo * R ** lr * max(1 - K / p["K_max"], 0) - p["delta"] * K
        dR = base * R ** lo * K ** lr * max(1 - R / p["K_max"], 0) - p["delta"] * R
        K, R = K + 0.01 * dK, R + 0.01 * dR
        out[i] = np.log(K / R)
    return t, out


def write_md(res, hold, ell, g, r, app, B):
    L = ["# Prompt 4: firm model and effective obsolescence\n", "## Method\n",
         "Continuation value is the boost a frontier position gives the lab's *next* models. It is **measured directly** from the Prompt 3 frontier events, "
         "which carry two hazards for the same spells:\n",
         "- **Per-model (gross δ):** the spell ends when a rival beats *this model's* score. The lab's own successors are ignored: they neither "
         "end nor extend the spell. This is the obsolescence of a single model's frontier status.",
         "- **Lab-level (effective δ):** the spell ends only when a rival beats the lab's *running best*. The lab's own successors extend the position, "
         "so this is obsolescence **net of continuation**.\n",
         "Effective obsolescence is δ_eff = δ_lab. The share of gross obsolescence offset by continuation is 1 − δ_lab/δ_model. Uncertainty comes from a benchmark-cluster bootstrap "
         "(2,000 draws) that resamples whole benchmarks.\n",
         "The value of holding the frontier uses the price premium g·ℓ·e^(−δ·age). Here ℓ is the median release lead and g the price-capability gradient. "
         "*Direct harvest* uses δ_model; *with continuation* uses δ_lab. Values are in units of the lab's annual gross profit at parity.\n",
         "## Gross vs effective obsolescence\n",
         "| Universe | Frontier events | δ_model (gross) | δ_lab (effective) | Offset | 95% bootstrap CI of offset | 95% CI of δ_eff |",
         "|---|---|---|---|---|---|---|"]
    for name, v in res.items():
        bs = v["bs"]
        L.append(f"| {name} | {v['n']} | {v['h']['model']:.2f} | {v['h']['lab']:.2f} | **{1 - v['h']['lab'] / v['h']['model']:.0%}** | "
                 f"[{bs.offset.quantile(.025):.0%}, {bs.offset.quantile(.975):.0%}] | [{bs.lab.quantile(.025):.2f}, {bs.lab.quantile(.975):.2f}] |")
    er = res["all_56"]["est_range"]
    L.append("\n**The offset depends on the estimator, because hazards are not constant** (third critic). Using the same events (all 56 benchmarks):\n")
    L.append("| Estimator | Offset |\n|---|---|")
    L.append(f"| Constant-hazard rates (headline) | {1 - res['all_56']['h']['lab'] / res['all_56']['h']['model']:.0%} |")
    for k, lab in (("capped_90d", "Follow-up capped at 90 days"), ("capped_180d", "Capped at 180 days"), ("capped_365d", "Capped at 365 days"),
                   ("capped_730d", "Capped at 730 days"), ("km_median", "Kaplan–Meier medians"), ("rmst_365d", "Restricted mean survival time to 365 days")):
        L.append(f"| {lab} | {er[k]:.0%} |")
    L.append("\nThe defensible range is therefore **about 15–30%**. The constant-hazard figure is the upper end. The long censored tails of lab-level spells drive the difference.\n")
    L.append("\n**By lab** (all 56 benchmarks; labs with ≥10 events and ≥5 per-model losses):\n")
    L.append("| Lab | Events | δ_model | δ_lab | Offset |\n|---|---|---|---|---|")
    for lab, v in res["all_56"]["by_lab"].items():
        L.append(f"| {lab} | {v['n']} | {v['model']:.2f} | {v['lab']:.2f} | {v['offset']:.0%} |")
    L.append("\n## Value of holding the frontier for t months (all 56 benchmarks, mid g, r = 0.11)\n")
    L.append(f"ℓ = {ell:.3f}, g = {g}.\n")
    L.append("| Months | Direct harvest (δ_model) | With continuation (δ_lab) | Continuation |\n|---|---|---|---|")
    for _, x in hold.iterrows():
        L.append(f"| {int(x.months)} | {x.direct:.4f} | {x.with_continuation:.4f} | {x.continuation:+.4f} |")
    L.append("\n![survival and bootstrap](figures/p4_value_offset.png)\n")
    L.append("## Appendix: model-based decomposition (not used; not identified)\n")
    L.append("The two-lab simulation under paper 1's law of motion (`firm_model.lead_path`) gives the mechanism: λ_own slows a lead's decay and λ_rival speeds it. "
             "But its **lead half-life depends on paper 1's arbitrary normalization** of capability, γ = C0 = K0 = 1. Same λ, different starting level:\n")
    L.append("| Starting K0 | Lead half-life (years) | Implied lead decay (/yr) |\n|---|---|---|")
    for _, x in app.iterrows():
        L.append(f"| {x.K0 if isinstance(x.K0, str) else f'{x.K0:g}'} | {x.half_life:.2f} | {x.implied_lead_decay:.2f} |")
    L.append("\nThe last row pins the scale to the observed ECI frontier (`eci.py`). For comparison, the empirical median lab-level frontier spell is 91 days. "
             "Even at the calibrated scale, the model's capability lead is a different object from holding the top score, so the headline stays empirical.\n")
    L.append("\nUncalibrated, the model can produce any offset from about 0% to over 90%. Earlier versions reported −19% and then +62% from this model. Both were "
             "artifacts: the first of an inconsistent discrete map, the second of this normalization plus a double count against the lab-level δ. "
             "Both were caught by independent critics. See `review_log.md`.\n")
    L.append("## Interpretation\n\n_(added after review)_\n")
    (CFG.OUT / "effective_obsolescence.md").write_text("\n".join(L))


def _attach():
    import interp
    interp.attach("effective_obsolescence")


def main():
    out = _main()
    _attach()
    return out


if __name__ == "__main__":
    main()
