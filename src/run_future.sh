#!/bin/bash
# Future-content check (report 03): decode QA answers averaged over 30 s windows ending 40-120 s AFTER now, from residual
# brain + text, on responses with the release's 240 s filter vs linear detrend only. A brain cannot hold content it has not
# heard yet beyond what the current text predicts, so a gain here measures how much later BOLD a filter mixes into "now".
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpus=(1 3 5 7 1 3); i=0
for s in UTS01 UTS02 UTS03; do
  for r in sg121 lin; do
    g=${gpus[$i]}; i=$((i+1)); log=results/logs/${s}_qa_resid_feat16_${r}_future_03.log
    grep -q "^done" $log 2>/dev/null && continue
    ( for try in 1 2 3 4; do .venv/bin/python -I src/03_long_decode.py --subj $s --target qa --brain resid --featsplit 16 --resp $r \
        --wins 15 --delays=-60,-45,-30,-20 --t0 20 --tag qa_resid_feat16_${r}_future --device cuda:$g >> $log 2>&1 && break; sleep 60; done ) &
    [ $i -eq 4 ] && wait   # at most 4 at once
  done
done
wait
