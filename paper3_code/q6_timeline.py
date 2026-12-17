"""Q6 (descriptive fallback, pre-registered): lab product launches by category, 2023-01 -> 2026-11.
Reports first lab entry per category, launches by year, and the share of the 10 categories entered over time."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT, FIG, ROOT

CATS = ["coding tools", "search/answers", "productivity/docs", "customer support", "sales/marketing content",
        "design/creative", "voice/telephony", "browser/RPA agents", "data/analytics", "education"]


def main():
    d = pd.read_csv(ROOT / "data" / "paper3" / "q6_launches.csv", parse_dates=["date"])
    bad = d[~d.category.isin(CATS)]
    assert bad.empty, f"uncoded categories: {bad.category.unique()}"
    d = d[(d.date >= "2023-01-01") & (d.date <= "2026-11-30")].sort_values("date")
    first = d.groupby("category").date.min().reindex(CATS)
    first_lab = d.groupby("category").apply(lambda g: g.sort_values("date").iloc[0][["lab", "product"]].to_dict(), include_groups=False).reindex(CATS)
    by_year = d.groupby([d.date.dt.year, "category"]).size().unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
    labs_per_cat = d.groupby("category").lab.nunique().reindex(CATS).fillna(0).astype(int)
    months = pd.date_range("2023-01-01", "2026-11-01", freq="MS")
    share = pd.Series([(first <= m).sum() / len(CATS) for m in months], index=months)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.step(share.index, 100 * share.values, where="post")
    ax.set_ylabel("% of 10 app categories with a lab product"); ax.set_title("Frontier-lab products across ten application categories")
    plt.tight_layout(); fig.savefig(FIG / "q6_lab_entry.png", dpi=140); plt.close()
    res = dict(n_launches=len(d), by_lab=d.lab.value_counts().to_dict(), by_category=d.category.value_counts().reindex(CATS).fillna(0).astype(int).to_dict(),
               first_entry={c: (None if pd.isna(first[c]) else str(first[c].date())) for c in CATS},
               first_entry_who={c: first_lab[c] if isinstance(first_lab[c], dict) else None for c in CATS},
               labs_per_category=labs_per_cat.to_dict(), by_year=by_year.to_dict(orient="index"),
               share_entered={str(m.date()): float(share[m]) for m in [pd.Timestamp(x) for x in ("2023-06-01", "2023-12-01", "2024-06-01", "2024-12-01", "2025-06-01", "2025-12-01", "2026-06-01", "2026-11-01")]},
               launches_per_year=d.groupby(d.date.dt.year).size().to_dict())
    (OUT / "q6_results.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = main()
    for k, v in r.items():
        print(k, v)
