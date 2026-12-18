#!/bin/bash
# Iteration 2: long-window targets (QA / embedding), brain preprocessing (raw / resid), story-randomization checks.
# 18 runs over 8 GPUs; each GPU runs its share sequentially. Needs data/qa_feats.pkl (src/00_prep_qa.py).
cd "$(dirname "$0")/.." && mkdir -p results/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ONLY="${ONLY:-}"  # optional regex on <subj>_<tag>: run only matching jobs; otherwise jobs with a finished log are skipped
jobs=()
for s in UTS01 UTS02 UTS03; do
  jobs+=("$s --target qa --brain raw --tag qa" "$s --target emb --brain raw --tag emb"
         "$s --target qa --brain resid --tag qa_resid" "$s --target emb --brain resid --tag emb_resid"
         "$s --target qa --brain raw --seed 1 --tag qa_seed1" "$s --target qa --brain raw --seed 2 --tag qa_seed2")
done
for g in 0 1 2 3 4 5 6 7; do
  ( for ((i=g; i<${#jobs[@]}; i+=8)); do
      set -- ${jobs[$i]}; tag=${@: -1}
      [ -n "$ONLY" ] && ! [[ "$1_$tag" =~ $ONLY ]] && continue
      [ -z "$ONLY" ] && [ -f results/$1_${tag}_long.json.gz ] && grep -q "^done" results/logs/$1_${tag}_long.log 2>/dev/null && continue
      for try in 1 2 3 4; do  # shared GPUs: retry after out-of-memory; finished folds are kept (results/partial)
        .venv/bin/python -I src/03_long_decode.py --subj ${jobs[$i]} --device cuda:$g >> results/logs/$1_${tag}_long.log 2>&1 && break
        sleep 30
      done
    done ) &
done
wait
