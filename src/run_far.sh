#!/bin/bash
# Longer reach (report Fig. pf and Sec. 3.4): 30 s windows ending 150-240 s ago, plus 40 and 120 s ago as anchors on the same rows.
# Needs "now" >= row 130 (t0) instead of 90, so every story loses its first 40 rows relative to the other runs.
#   qa_resid_feat16_lin_pq_far     all 40 questions, per-question r stored
#   qa_resid_feat16_lin_q4q28_far  the decoder for questions 4 and 28 only
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
i=0
for c in "lin_pq_far|" "lin_q4q28_far|--qtarget 4,28"; do for s in UTS01 UTS02 UTS03; do
  tag=qa_resid_feat16_${c%%|*}; extra=${c#*|}; g=$((i % 8)); log=results/logs/${s}_${tag}_03.log
  if ! grep -q "^done" $log 2>/dev/null; then
    ( for try in 1 2 3 4 5; do .venv/bin/python -I src/03_long_decode.py --subj $s --target qa --brain resid --featsplit 16 --resp lin --perq \
        --wins 15 --delays 20,60,75,90,105,120 --t0 130 --tag $tag --device cuda:$g $extra >> $log 2>&1 && break; sleep 90; done ) &
  fi
  i=$((i + 1))
done; done
wait
