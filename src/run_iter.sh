#!/bin/bash
# Iteration on leak-free preprocessing (report Sec. 3.9): decode QA answers averaged over 30 s windows from residual brain + text,
# held-out feature maps, on responses reprocessed with drift removals that mix no time points (poly3, lingsr) or only a short span
# (sg41 = 80 s, sg21 = 40 s Savitzky-Golay). Each variant: past windows (t >= 90) and future windows ending 40-120 s ahead.
# Usage: src/run_iter.sh [variants...]   (default: poly3 lingsr sg41 sg21); at most 8 runs at once, retried on out-of-memory.
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
vars=("${@:-poly3 lingsr sg41 sg21}"); [ $# -eq 0 ] && vars=(poly3 lingsr sg41 sg21)
jobs=()
for r in "${vars[@]}"; do for s in UTS01 UTS02 UTS03; do
  jobs+=("$s $r qa_resid_feat16_$r --wins 15")
  jobs+=("$s $r qa_resid_feat16_${r}_future --wins 15 --delays=-60,-45,-30,-20 --t0 20")
done; done
i=0
for j in "${jobs[@]}"; do
  set -- $j; s=$1; r=$2; tag=$3; shift 3; g=$((i % 8)); log=results/logs/${s}_${tag}_03.log
  if grep -q "^done" $log 2>/dev/null; then continue; fi
  ( for try in 1 2 3 4 5; do .venv/bin/python -I src/03_long_decode.py --subj $s --target qa --brain resid --featsplit 16 --resp $r --tag $tag \
      --device cuda:$g "$@" >> $log 2>&1 && break; sleep 90; done ) &
  i=$((i + 1)); [ $((i % 8)) -eq 0 ] && wait
done
wait
