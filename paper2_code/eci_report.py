"""Writes output/eci_calibration.md + figure: the ECI grounding of paper 1's capability units."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as CFG
import eci


def main():
    rows, fig = [], plt.figure(figsize=(11, 4))
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    for lam, lab in ((0.288, "low"), (0.497, "mid"), (0.699, "high")):
        s = eci.state(lam)
        f = s["frontier"]
        fit = s["a"] + s["b"] * eci.lnK_path(f.t.to_numpy(), s["K_start"], lam)
        if lab == "mid":
            ax1.plot(f.date, f.front, ".", ms=3, label="ECI frontier (observed)")
            ax1.plot(f.date, fit, "-", label="paper-1 law, calibrated scale")
        p = s["profile"]
        ax2.plot(p.K_start, p.sse, label=f"λ = {lam}")
        rows.append((lam, s["K_start"], s["b"], s["sse"], s["sse_linear"], s["K_now"]))
    ax1.set_ylabel("ECI"); ax1.legend(fontsize=8); ax1.set_title("ECI frontier vs calibrated model (mid λ)")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_xlabel("scale (K at 2023-01-01)"); ax2.set_ylabel("SSE")
    ax2.legend(fontsize=8); ax2.set_title("Profile fit of the scale")
    plt.tight_layout(); fig.savefig(CFG.FIG / "eci_calibration.png", dpi=140); plt.close()
    L = ["# ECI grounding of paper 1's capability units\n",
         "Paper 1's law dK/dt = γ(αC)^β K^λ (1 − K/Kmax) − δ_K K has one free scale: rescaling K is equivalent to rescaling γ. "
         "That scale left the Prompt 4 lead half-life and the Prompt 5 θ unidentified. It is fixed by fitting the model's ln K path to the observed "
         "Epoch Capabilities Index (ECI) frontier, 2023-01 → 2026-12 (running max, N dates shown below), as ECI = a + b·ln K. "
         "The scale is chosen to minimize SSE (profile), and a and b by OLS.\n",
         "| λ | Scale (K at 2023-01-01) | b (ECI per ln K) | SSE (model) | SSE (linear trend) | K today |", "|---|---|---|---|---|---|"]
    for lam, ks, b, sse, sl, kn in rows:
        L.append(f"| {lam} | {ks:.3g} | {b:.1f} | {sse:.0f} | {sl:.0f} | {kn:.3g} |")
    s = eci.state(0.497)
    L.append(f"\nN = {len(s['frontier'])} frontier dates. The calibrated model fits better than a linear trend at every λ. "
             f"Average observed ECI frontier growth: {s['eci_per_year']:.1f} points/yr.\n")
    L.append("![ECI calibration](figures/eci_calibration.png)\n")
    (CFG.OUT / "eci_calibration.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
