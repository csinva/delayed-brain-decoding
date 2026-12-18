#!/bin/bash
# Leakage checks (report 03): (a) simulated evoked brain through a Savitzky-Golay detrend over 61 or 121 TRs (--sim; 121 matches the release),
# (b) feature maps (text PCA, voxel selection, residual model, brain PCA) fit on 16 held-out stories (--featsplit 16).
# 36 runs over 8 GPUs, retried on out-of-memory; runs with a finished log are skipped.
cd "$(dirname "$0")/.." && mkdir -p results/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
jobs=()
for s in UTS01 UTS02 UTS03; do
  for m in evoked_sg_noise evoked_sg evoked evoked_sg121_noise evoked_sg121; do jobs+=("01 $s --vox 10000 --sim $m --tag sim_$m"); done
  jobs+=("01 $s --vox 10000 --featsplit 16 --tag feat16")
  for m in evoked_sg_noise evoked_sg evoked_sg121_noise evoked_sg121; do jobs+=("03 $s --target qa --sim $m --tag qa_sim_$m"); done
  jobs+=("03 $s --target qa --featsplit 16 --tag qa_feat16" "03 $s --target qa --brain resid --featsplit 16 --tag qa_resid_feat16")
done
for g in 0 1 2 3 4 5 6 7; do
  ( for ((i=g; i<${#jobs[@]}; i+=8)); do
      set -- ${jobs[$i]}; script=$1; shift; subj=$1; tag=${@: -1}
      [ "$script" = 01 ] && py=src/01_delay_decode.py || py=src/03_long_decode.py
      log=results/logs/${subj}_${tag}_${script}.log
      grep -q "^done" $log 2>/dev/null && continue
      for try in 1 2 3 4; do
        .venv/bin/python -I $py --subj "$@" --device cuda:$g >> $log 2>&1 && break
        sleep 30
      done
    done ) &
done
wait
