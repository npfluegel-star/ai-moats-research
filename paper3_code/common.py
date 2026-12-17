"""Shared setup for Paper 3 (startup lens). Reuses Paper 2 modules and the 2026-12-10 data pull."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper2_code"))
sys.path.insert(0, str(ROOT))
import config as C2            # noqa: E402  (paper2 config: paths)
import survival as _S          # noqa: E402

_km_orig = _S.km


def _km_std(t, ev):
    """Paper 3: KM median = smallest t with S(t) <= 0.5 (statsmodels returns the NEXT event time when S hits exactly
    0.5, which inflated small cells; full-retest fix). Paper 2's survival.km is not modified on disk."""
    sf, st = _km_orig(t, ev)
    tt, ss = np.asarray(sf.surv_times), np.asarray(sf.surv_prob)
    hit = tt[ss <= 0.5 + 1e-12]
    st["median_days"] = float(hit[0]) if len(hit) else np.nan
    return sf, st


_S.km = _km_std
BENCH = C2.BENCH_DIR
OUT = ROOT / "output" / "paper3"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

OPEN = {"Open weights (unrestricted)", "Open weights (restricted use)", "Open weights (non-commercial)"}
OPEN_STRICT = {"Open weights (unrestricted)"}
CLOSED = {"API access", "Hosted access (no API)"}


def access_map():
    mm = pd.read_csv(BENCH / "model_metadata.csv").dropna(subset=["model_version"])
    return dict(zip(mm.model_version, mm.accessibility))


def fmt_ci(b, se):
    return f"{b:.3f} (SE {se:.3f})"
