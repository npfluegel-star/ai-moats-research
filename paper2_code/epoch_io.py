"""Load Epoch benchmark CSVs into one long frame: benchmark, model, org, date, score, compute."""
import numpy as np
import pandas as pd

from config import BENCH_DIR, PAPER1_BENCHMARKS


def load_benchmark(path, score_col, scale, name):
    df = pd.read_csv(path, low_memory=False)
    if score_col not in df.columns:
        return None
    out = pd.DataFrame({
        "benchmark": name,
        "model_name": df["Model version"],
        "organization_raw": df.get("Organization"),
        "release_date": pd.to_datetime(df.get("Release date"), errors="coerce"),
        "score": pd.to_numeric(df[score_col], errors="coerce") * scale,
        "training_compute": pd.to_numeric(df.get("Training compute (FLOP)"), errors="coerce"),
    })
    return out


def paper1_universe(bench_dir=BENCH_DIR):
    frames = []
    for name, (f, col, scale) in PAPER1_BENCHMARKS.items():
        p = bench_dir / f
        if p.exists():
            d = load_benchmark(p, col, scale, name)
            if d is not None:
                frames.append(d)
    return pd.concat(frames, ignore_index=True)


def metadata_universe(bench_dir=BENCH_DIR):
    """Every non-superseded benchmark in Epoch's metadata with a file + score column.
    Log scores are scale-invariant under benchmark FE, so `scale` only matters for readability."""
    meta = pd.read_csv(bench_dir / "benchmark_metadata.csv")
    meta = meta[meta["source_file"].notna() & meta["score_column"].notna() & meta["superseded_by"].isna()]
    frames, used = [], []
    for _, r in meta.iterrows():
        p = bench_dir / r["source_file"]
        if not p.exists():
            continue
        name = r["source_file"].replace("_external", "").replace(".csv", "")
        d = load_benchmark(p, r["score_column"], float(r["scale"]), name)
        if d is not None and d["score"].notna().sum() > 0:
            frames.append(d); used.append(name)
    return pd.concat(frames, ignore_index=True), used
