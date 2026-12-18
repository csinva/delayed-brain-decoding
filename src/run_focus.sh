#!/bin/bash
# Focused decoder (report Sec. 3.5): targets are only the two QA questions that the per-question analysis found and the
# split-half test confirmed (4: physical action or movement; 28: something visual), on leak-free responses (linear trend per run),
# residual brain, held-out maps; 30 and 60 s windows; story-to-fold shuffles 0 and 1; and future windows as the control.
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
jobs=()
for s in UTS01 UTS02 UTS03; do
  jobs+=("$s|qa_resid_feat16_lin_q4q28|--wins 15,30")
  jobs+=("$s|qa_resid_feat16_lin_q4q28_seed1|--wins 15,30 --seed 1")
  jobs+=("$s|qa_resid_feat16_lin_q4q28_future|--wins 15 --delays=-60,-45,-30,-20 --t0 20")
done
i=0
for j in "${jobs[@]}"; do
  IFS='|' read -r s tag extra <<< "$j"; g=$((i % 8)); log=results/logs/${s}_${tag}_03.log
  if grep -q "^done" $log 2>/dev/null; then continue; fi
  ( for try in 1 2 3 4 5; do .venv/bin/python -I src/03_long_decode.py --subj $s --target qa --qtarget 4,28 --brain resid --featsplit 16 --resp lin \
      --perq --tag $tag --device cuda:$g $extra >> $log 2>&1 && break; sleep 90; done ) &
  i=$((i + 1))
done
wait
