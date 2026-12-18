# delayed-brain-decoding

Can the fMRI response now decode what a listener heard tens of seconds to minutes ago, beyond what the current story text
already predicts? Tested on the Huth/LeBel story-listening data (OpenNeuro ds003020, subjects UTS01-03, 84 stories each).

- Results report: `reports/01_delayed_decoding.html` (one Results subsection per change to the experiment), rendered by `src/report_01.py`
  from the tables and figures in `src/rep_chunks.py`, `src/rep_long.py`, `src/rep_leak.py` and `src/rep_methods.py`.
- Preprocessing explainer: `reports/00_preprocessing_basics.html` (`src/report_00.py`).
- `src/run_all.sh`: the whole pipeline (features, decoders, reprocessing, checks, statistics, report).
- `src/00_prep_text.py`, `src/00_prep_textwin.py`: word-to-TR alignment and sentence embeddings of 6 s chunks and whole text windows.
- `src/00_prep_qa.py`: 40 yes/no question answers (QA-Emb style, Qwen2.5-3B-Instruct) per 6 s chunk.
- `src/01_delay_decode.py`: 6 s chunk decoders (text only, brain only, brain + text; 5-fold CV over stories; GPU, cached; `src/01_delay_decode_cpu.py` is the slower CPU reference). `src/02_analyze.py`: per-story gains and sign-flip tests.
- `src/03_long_decode.py`, `src/run_long.sh`, `src/04_analyze_long.py`: targets averaged over 6-60 s windows, residual brain, mismatched-story and fold-shuffle nulls.
- Leakage checks: `--featsplit 16` (feature maps fit on 16 held-out stories), `--sim` (memoryless simulated brain through the drift filter), `--resp` (responses reprocessed from raw BOLD by `src/05_reprocess_raw.py`: `sg121` re-creates the release, `lin` is a linear detrend); runners `src/run_checks.sh`, `src/run_unfiltered.sh`, `src/run_future.sh` (future-content targets); leak-free iteration `src/run_iter.sh` (drift-removal variants `poly3`, `lingsr`, `sg41`, `sg21`) and `src/run_multi.sh` (three-subject decoder, `--subjs`); per-question scoring `src/run_memory.sh` (`--perq`, `--voxsel past`) + `src/06_perq.py` (FDR, split-half check), and the two-question decoder `src/run_focus.sh` (`--qtarget 4,28`); report figures in `src/rep_memory.py`.
- `notes/00_prior_session.md`: literature search and dataset notes from the first session.

Data (`data/`, symlinked to `/data20/chandan.singh/delayed-brain-decoding/data`; raw BOLD and pycortex transforms for the reprocessing in `/data20/chandan.singh/delayed-brain-decoding/raw`):
```bash
for s in UTS01 UTS02 UTS03; do aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/preprocessed_data/$s data/preprocessed_data/$s; done
aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/TextGrids data/TextGrids
aws s3 cp --no-sign-request s3://openneuro.org/ds003020/derivatives/respdict.json data/
git clone https://github.com/HuthLab/deep-fMRI-dataset third_party/huth_repo
R=/data20/chandan.singh/delayed-brain-decoding/raw
for s in UTS01 UTS02 UTS03; do
  aws s3 sync --no-sign-request --exclude '*' --include '*_bold.nii.gz' s3://openneuro.org/ds003020/sub-$s/ $R/sub-$s/
  aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/pycortex-db/$s/transforms/${s}_auto/ $R/pycortex/${s}_auto/
done
```
Environment: `uv venv .venv --python 3.11; uv pip install numpy scipy scikit-learn h5py pandas torch sentence-transformers playwright antspyx`; set `HF_HOME=$PWD/.hf`.

## Results (2026-12-17)
On the released responses the brain appears to add past content beyond the current text for 1 to 1.5 min (largest with 30-60 s
QA targets and text-residualized brain features). Leakage checks show this comes mostly from the release's drift filter, a
two-sided Savitzky-Golay filter that spans 240 s (not the 120 s in the paper): a memoryless simulated brain reproduces it, a linear
detrend on the same raw data removes most of it, and the filtered data also "decode" future content. PCA and voxel selection do not
leak. What survives without the filter is about 1 identification point for windows ending 12-24 s ago; shorter filters, a cubic trend,
global-signal removal and a three-subject decoder did not raise it without also raising the future-content control.
Scored per QA question, two questions (physical action, visual description) carry the leak-free signal; a decoder for these alone
adds content from windows ending up to 60 s ago (+0.09 / +0.06 in r at 40 s over 12 s of text), with no future gain, and falls back to about 0 for windows ending 150-240 s ago (`src/run_far.sh`). Details in the report.
