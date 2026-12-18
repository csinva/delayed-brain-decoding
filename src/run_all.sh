#!/bin/bash
# Full pipeline for the report (run from the repo root). Data download is described in README.md.
# GPU decoding (01_delay_decode.py) takes about 6.5 min per subject and experiment on one shared H100.
set -e
export HF_HOME=$PWD/.hf
.venv/bin/python -I src/00_prep_text.py cuda:0        # word->TR alignment, 6 s chunk embeddings -> data/text_feats.pkl
.venv/bin/python -I src/00_prep_textwin.py cuda:0     # whole-window embeddings -> data/textwin_feats.pkl
i=0
for s in UTS01 UTS02 UTS03; do   # one GPU per subject, the four experiments in sequence (they share the per-fold caches)
  ( .venv/bin/python -I src/01_delay_decode.py --subj $s --tag v1 --device cuda:$((i%8)) > results/logs/${s}_v1.log 2>&1
  .venv/bin/python -I src/01_delay_decode.py --subj $s --vox 10000 --tag vox10k --device cuda:$((i%8)) > results/logs/${s}_vox10k.log 2>&1
  .venv/bin/python -I src/01_delay_decode.py --subj $s --vox 10000 --tavg 5 --tag gist --device cuda:$((i%8)) > results/logs/${s}_gist.log 2>&1
  .venv/bin/python -I src/01_delay_decode.py --subj $s --vox 10000 --textwin --tag textwin --device cuda:$((i%8)) > results/logs/${s}_textwin.log 2>&1 ) &
  i=$((i+1))
done
wait
.venv/bin/python -I src/02_analyze.py v1 vox10k gist textwin   # results/gain_table_<tag>.csv
# ---- long-window QA / embedding targets, residual brain, story-randomization checks
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 0 1 2 3 4 5 6 7; do .venv/bin/python -I src/00_prep_qa.py --shard $i --nshard 8 --device cuda:$i --bs 96 > results/logs/qa_shard$i.log 2>&1 & done
wait
.venv/bin/python -I src/00_prep_qa.py --merge                  # data/qa_feats.pkl
bash src/run_long.sh                                           # 18 runs of src/03_long_decode.py
.venv/bin/python -I src/04_analyze_long.py                     # results/long_gain_<tag>.csv
.venv/bin/python -I src/02_analyze.py vox10k gist            # adds the shifted-brain comparison
# ---- leakage checks: raw BOLD reprocessing (CPU; raw runs and pycortex transforms downloaded as in README.md)
for s in UTS01 UTS02 UTS03; do
  ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=3 .venv/bin/python -I src/05_reprocess_raw.py --subj $s --jobs 30 > results/logs/${s}_reprocess.log 2>&1
  .venv/bin/python -I src/05_reprocess_raw.py --subj $s --assemble --variants sg121,lin,sg > results/logs/${s}_assemble.log 2>&1
done
bash src/run_checks.sh                                         # held-out feature maps, filter simulation
bash src/run_unfiltered.sh UTS01 UTS02 UTS03                   # reprocessed responses, 240 s filter vs linear detrend
bash src/run_future.sh                                         # future-content targets
# filter window control on UTS03 (Sec. 3.7): released responses on the same 82 stories (index-only variant) and the 120 s filter
ln -sf UTS03_resp.npy data/cache/UTS03_resp_rel82.npy && cp data/cache/UTS03_resp_sg_index.json data/cache/UTS03_resp_rel82_index.json
.venv/bin/python -I src/05_reprocess_raw.py --subj UTS03 --release_minus sg   # slow band only
for s in UTS01 UTS02 UTS03; do .venv/bin/python -I src/05_reprocess_raw.py --subj $s --scan_window; done   # filter window that matches the release
for r in rel82 sg diff; do .venv/bin/python -I src/03_long_decode.py --subj UTS03 --target qa --brain resid --featsplit 16 --resp $r --tag qa_resid_feat16_$r \
  --device cuda:0 > results/logs/UTS03_qa_resid_feat16_${r}_03.log 2>&1; done
.venv/bin/python -I src/02_analyze.py feat16 sim_evoked sim_evoked_sg sim_evoked_sg_noise sim_evoked_sg121 sim_evoked_sg121_noise feat16_sg121 feat16_lin
.venv/bin/python -I src/04_analyze_long.py qa_feat16 qa_resid_feat16 qa_sim_evoked_sg qa_sim_evoked_sg_noise qa_sim_evoked_sg121 qa_sim_evoked_sg121_noise \
    qa_feat16_sg121 qa_feat16_lin qa_resid_feat16_sg121 qa_resid_feat16_lin qa_resid_feat16_sg121_future qa_resid_feat16_lin_future \
    qa_resid_feat16_rel82 qa_resid_feat16_sg qa_resid_feat16_diff
# ---- leak-free preprocessing iteration: drift-removal variants and the three-subject decoder
for s in UTS01 UTS02 UTS03; do .venv/bin/python -I src/05_reprocess_raw.py --subj $s --assemble --variants poly3,lingsr,sg41,sg21; done
bash src/run_iter.sh; bash src/run_multi.sh
T=""; for v in poly3 lingsr sg41 sg21 lin_ms lin_ms1; do T="$T qa_resid_feat16_$v qa_resid_feat16_${v}_future"; done
.venv/bin/python -I src/04_analyze_long.py $T
# ---- per-question scoring (all 40 QA questions; also voxels chosen by past content) and the decoder for the two selected questions
bash src/run_memory.sh
.venv/bin/python -I src/06_perq.py qa_resid_feat16_lin_pq qa_resid_feat16_lin_pq_future
.venv/bin/python -I src/06_perq.py --confirm qa_resid_feat16_lin_pq     # split-half check of the question selection
bash src/run_focus.sh
T=""; for v in lin_pq lin_vsp lin_vsp256 lin_q4q28 lin_q4q28_seed1; do T="$T qa_resid_feat16_$v"; done
.venv/bin/python -I src/04_analyze_long.py $T qa_resid_feat16_lin_pq_future qa_resid_feat16_lin_vsp_future qa_resid_feat16_lin_vsp256_future qa_resid_feat16_lin_q4q28_future
.venv/bin/python -I src/06_perq.py qa_resid_feat16_lin_q4q28 qa_resid_feat16_lin_q4q28_seed1 qa_resid_feat16_lin_q4q28_future
bash src/run_far.sh                                              # windows ending 150-240 s ago
.venv/bin/python -I src/04_analyze_long.py qa_resid_feat16_lin_pq_far qa_resid_feat16_lin_q4q28_far
.venv/bin/python -I src/06_perq.py qa_resid_feat16_lin_pq_far qa_resid_feat16_lin_q4q28_far
.venv/bin/python -I src/report_00.py                           # reports/00_preprocessing_basics.html
.venv/bin/python -I src/report_01.py                           # reports/01_delayed_decoding.html + reports/index.html
