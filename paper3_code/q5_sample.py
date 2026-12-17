"""Q5 step 1 (pre-registered): freeze the sample of AI-exposed public companies BEFORE any margin data is pulled.
Rule: 10-K/10-Q/S-1 filed 2025-01-01..2026-12-10 matching any of three EDGAR full-text queries; exclude chip/hardware
makers (SIC 3500-3699), compute/infrastructure providers and model labs (named list, logged)."""
import os
import json
import subprocess
import time
import urllib.parse
import pandas as pd

from common import ROOT

UA = os.environ.get("SEC_USER_AGENT", "research-project (set SEC_USER_AGENT to 'Your Name your@email')")
P3D = ROOT / "data" / "paper3"
QUERIES = ['"inference costs" "cost of revenue"', '"third-party AI model" "gross margin"',
           '"large language model" "cost of revenue" "inference"']
EXCLUDE_NAMES = ["anthropic", "space exploration", "spacex", "openai", "cerebras", "coreweave", "hive digital", "sharonai",
                 "exascale", "nebius", "lambda", "iren", "applied digital", "corvex", "spectral capital", "xmax"]
EXCLUDE_REASON = "compute/infrastructure provider or model lab (seller of compute/models)"


def get(url):
    out = subprocess.run(["curl", "-sS", "--max-time", "60", "-A", UA, url], capture_output=True, text=True).stdout
    time.sleep(0.15)
    return json.loads(out)


def main():
    hits = []
    for q in QUERIES:
        frm = 0
        while True:
            u = (f"https://efts.sec.gov/LATEST/search-index?q={urllib.parse.quote(q)}&forms=10-K,10-Q,S-1"
                 f"&dateRange=custom&startdt=2025-01-01&enddt=2026-12-10&from={frm}")
            d = get(u)
            hh = d.get("hits", {}).get("hits", [])
            for h in hh:
                s = h["_source"]
                for cik, name in zip(s.get("ciks", []), s.get("display_names", [])):
                    hits.append(dict(query=q, cik=cik.lstrip("0"), name=name, form=s.get("form"), file_date=s.get("file_date"),
                                     adsh=s.get("adsh"), doc=h["_id"].split(":")[-1]))
            frm += len(hh)
            if not hh or frm >= d.get("hits", {}).get("total", {}).get("value", 0):
                break
    hits = pd.DataFrame(hits)
    firms = hits.groupby("cik").agg(name=("name", "first"), n_hits=("adsh", "nunique"), queries=("query", lambda x: len(set(x)))).reset_index()
    sic = []
    for c in firms.cik:
        try:
            s = get(f"https://data.sec.gov/submissions/CIK{int(c):010d}.json")
            sic.append((s.get("sic"), s.get("sicDescription")))
        except Exception:
            sic.append((None, None))
    firms["sic"], firms["sic_desc"] = zip(*sic)
    firms["sic_num"] = pd.to_numeric(firms.sic, errors="coerce")
    excl = []
    for _, r in firms.iterrows():
        nm = r["name"].lower()
        if pd.notna(r.sic_num) and 3500 <= r.sic_num <= 3699:
            excl.append("chip/hardware maker (SIC 3500-3699)")
        elif any(x in nm for x in EXCLUDE_NAMES):
            excl.append(EXCLUDE_REASON)
        else:
            excl.append("")
    firms["excluded"] = excl
    firms.to_csv(P3D / "q5_sample.csv", index=False)
    hits.to_csv(P3D / "q5_hits.csv", index=False)
    return firms, hits


if __name__ == "__main__":
    f, h = main()
    print("hits", len(h), "firms", len(f), "included", (f.excluded == "").sum())
    print(f[f.excluded == ""][["name", "sic_desc", "n_hits"]].to_string())
    print("excluded:\n", f[f.excluded != ""][["name", "excluded"]].to_string())
