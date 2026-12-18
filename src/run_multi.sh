#!/bin/bash
# Multi-subject decoder (report Sec. 3.4): the three subjects heard the same stories, so the brain block combines all three brains
# at the same moment (per-subject maps, joint PCA; spatial only). Controls: each subject alone on the same stories and split (UTS0Xm).
# Residual brain, held-out maps (16 stories from the shared story set), QA targets over 30 s windows, past and future, per response variant.
# Usage: src/run_multi.sh [variants...]  (default: lin)
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
vars=("$@"); [ $# -eq 0 ] && vars=(lin)
jobs=()
for r in "${vars[@]}"; do for u in UTS01,UTS02,UTS03 UTS01 UTS02 UTS03; do
  m=$([ "$u" = UTS01,UTS02,UTS03 ] && echo ms || echo ms1)   # separate tags: 04_analyze_long.py pools all files of a tag
  jobs+=("$u $r qa_resid_feat16_${r}_$m --wins 15")
  jobs+=("$u $r qa_resid_feat16_${r}_${m}_future --wins 15 --delays=-60,-45,-30,-20 --t0 20")
done; done
i=0
for j in "${jobs[@]}"; do
  set -- $j; u=$1; r=$2; tag=$3; shift 3; g=$(( (i + 4) % 8 )); lab=$([ "$u" = UTS01,UTS02,UTS03 ] && echo ALL3 || echo ${u}m)
  log=results/logs/${lab}_${tag}_03.log
  if grep -q "^done" $log 2>/dev/null; then continue; fi
  ( for try in 1 2 3 4 5; do .venv/bin/python -I src/03_long_decode.py --subjs $u --target qa --brain resid --featsplit 16 --resp $r --tag $tag \
      --device cuda:$g "$@" >> $log 2>&1 && break; sleep 90; done ) &
  i=$((i + 1)); [ $((i % 4)) -eq 0 ] && wait
done
wait
