#!/bin/bash
# "Making it work" iteration (report Sec. 3.5): leak-free responses (linear trend per run), residual brain, held-out maps,
# QA targets over 30 s windows, past and future windows, per-question correlations stored (--perq). Configurations:
#   lin_pq      voxels chosen by the current-text encoding model (as before)
#   lin_vsp     voxels chosen by how well past QA windows predict their residual (--voxsel past; feature stories only)
#   lin_vsp256  the same with 256 brain PCs per row instead of 1,024
cd "$(dirname "$0")/.." && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cfgs=("lin_pq|" "lin_vsp|--voxsel past" "lin_vsp256|--voxsel past --npc 256")
jobs=()
for c in "${cfgs[@]}"; do for s in UTS01 UTS02 UTS03; do
  jobs+=("$s|qa_resid_feat16_${c%%|*}|${c#*|} --wins 15")
  jobs+=("$s|qa_resid_feat16_${c%%|*}_future|${c#*|} --wins 15 --delays=-60,-45,-30,-20 --t0 20")
done; done
i=0
for j in "${jobs[@]}"; do
  IFS='|' read -r s tag extra <<< "$j"; g=$((i % 8)); log=results/logs/${s}_${tag}_03.log
  if grep -q "^done" $log 2>/dev/null; then continue; fi
  ( for try in 1 2 3 4 5; do .venv/bin/python -I src/03_long_decode.py --subj $s --target qa --brain resid --featsplit 16 --resp lin --perq --tag $tag \
      --device cuda:$g $extra >> $log 2>&1 && break; sleep 90; done ) &
  i=$((i + 1)); [ $((i % 8)) -eq 0 ] && wait
done
wait
