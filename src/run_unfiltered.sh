#!/bin/bash
# Responses reprocessed from raw BOLD (src/05_reprocess_raw.py): 'sg121' re-creates the release (Savitzky-Golay over 240 s
# high-pass), 'lin' keeps slow signals (linear detrend only). Feature maps fit on 16 held-out stories (--featsplit 16).
# Usage: src/run_unfiltered.sh UTS03 [UTS01 UTS02]; 6 runs per subject, spread over 8 GPUs, retried on out-of-memory.
cd "$(dirname "$0")/.." && mkdir -p results/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
jobs=()
for s in "$@"; do
  for r in sg121 lin; do
    jobs+=("01 $s --vox 10000 --featsplit 16 --resp $r --tag feat16_$r"
           "03 $s --target qa --featsplit 16 --resp $r --tag qa_feat16_$r"
           "03 $s --target qa --brain resid --featsplit 16 --resp $r --tag qa_resid_feat16_$r")
  done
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
