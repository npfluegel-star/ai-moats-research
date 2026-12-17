#!/bin/zsh
# Rebuild every Paper 4 result from cached inputs (no network). Frozen inputs (sample/exposure CSVs) are NOT
# regenerated: re-running those stages would overwrite pre-registered freezes. Then rebuild Paper 3 assets/PDFs.
set -e; setopt pipefail
cd "${0:A:h}"
for s in "q1_category_windows.py" "q2_harness_absorption.py" "q4_passthrough_scaled.py panel" "q4f_exposure_v2.py panel" \
         "q4f_exposure_v2.py robust" "r2_lockin.py" "r2_s1_case.py" "r3_lab_margin.py" "write_round1.py" "write_round2.py" "write_round3.py"; do
  echo "== $s"; python3 ${=s} > /dev/null 2>&1
done
echo "Paper 4 rebuild complete."
