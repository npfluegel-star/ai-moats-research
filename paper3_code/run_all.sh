#!/bin/zsh
# Rebuild every Paper 3 output from data on disk.
# The Q5 sample (q5_sample.py) is FROZEN and is deliberately not re-run: re-running it would re-query EDGAR.
# q5_measures.py uses cached filings and only fetches what is missing.
set -e
setopt pipefail
cd "$(dirname "$0")"
run() { echo "== $*"; "$@" 2>&1 | grep -v -i warn | tail -3; }
run python3 q1_model_vs_scaffold.py
run python3 q2_open_lag.py
run python3 q3_treadmill.py
run python3 write_round1.py
run python3 d1_prices.py
for s in primary prereg5 allprices priceonly legacy; do echo "== round2_bench $s"; R2_SPEC=$s python3 round2_bench.py >/dev/null 2>&1; done
R2_SPEC=primary python3 round2_bench.py >/dev/null 2>&1   # leave primary figure/outputs last
run python3 q5_measures.py
run python3 write_round2.py
run python3 so_what.py
run python3 harness_pooled.py
run python3 write_so_what.py
run python3 q9_round_price.py
run python3 write_q9.py
[ -f ../data/paper3/q6_launches.csv ] && run python3 q6_timeline.py && run python3 write_q6.py
run python3 write_scorecard_v3.py
run python3 robustness.py
run python3 make_paper3_assets.py
(cd ../paper3 && tectonic -X compile main.tex >/dev/null 2>&1 && tectonic -X compile memo.tex >/dev/null 2>&1 && echo "== paper3/main.pdf + memo.pdf built")
echo "Paper 3 rebuild complete."
