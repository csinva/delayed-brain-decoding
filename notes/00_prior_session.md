# Notes from the prior session (2026-12-14): literature search and dataset scouting

Copied verbatim from the exported desktop session before it was deleted (2026-12-17).

## Literature search

I found almost no work that does exactly what you're asking. Nobody seems to have trained a decoder that reads out story content from much earlier (tens of seconds to minutes) using the current brain recording, and then tested it against a stimulus-only baseline. The closest work is listed below. (I took "Who et al." to mean the Huth / Tang et al. 2023 line of story-listening decoders.)

## Closest direct attempt

**Xia, Yin & Li (arXiv 2024), "Decoding the Echoes of Vision from fMRI"**. This uses the Natural Scenes Dataset, where a new image appears every 4 s. From the fMRI at trial *t*, they decode CLIP embeddings of the images at *t*, *t*−1 and *t*−2, then turn them into captions.
- Their ridge analysis says the signal mostly holds about 3 trials' worth (~12 s) of images and reaches the floor around k = 3.
- Caption quality (CIDEr) falls about 3× from k = 0 to k = 1, then levels off. Their "memory disentangling" method only helps at k = 0; at k = 1 and 2 it is within noise of a plain MLP. The authors themselves call it suboptimal for extracting past memory information.
- **They have no stimulus-only baseline.** Their only control randomly re-pairs brain data with images, which keeps the image sequence intact. So it doesn't separate memory from stimulus autocorrelation, which is your exact concern.
- Also, with a 4 s trial spacing, k ≤ 2 sits inside the BOLD response window. Most of what they decode is probably just the slow blood-flow response to the earlier image, not memory.

## Fast-timescale versions (MEG/EEG): the past stays decodable briefly
- **King & Wyart (J Neurosci 2021)**: in EEG, several images flashed in a row (every 250 ms) can be decoded at the same moment, each held at a different stage of the visual hierarchy.
- **Gwilliams et al. (Nat Commun 2022)**: in MEG during story listening, several past phonemes are represented at once, along with their order.
- These cover hundreds of milliseconds, not story-level delays.

## Your confound, as it has shown up in the prediction literature
The best guide to your baseline question comes from the debate about whether the brain predicts upcoming words:
- **"Reassessing prediction in the brain" (arXiv 2412.19622, eLife reviewed preprint)**: brain activity before a word's onset seems to encode that word, but this is largely explained by embeddings of the *preceding* words, which already predict the upcoming one. That is your confound run forward in time.
- **Antonello & Huth (Neurobiol Lang 2024)**: makes the related argument that apparent predictive-coding effects may just reflect rich features of the stimulus.
- **A Llama 3.2 decoding preprint (arXiv 2607.12079)**: a decoder given no fMRI at all scored almost the same as one given real data. The language-model prior did most of the work, which is a strong reason to always report a no-brain baseline.

## Evidence the brain *should* hold long-range past content
These are encoding or similarity studies, not decoders for specific past content:
- **Hasson-lab temporal receptive windows**: default-mode regions integrate information over minutes.
- **Tikochinski et al. (Nat Commun 2025)**: adding a running summary of earlier story content improves prediction of higher-order cortex beyond what the local context gives.
- **Reinstatement at event boundaries**: past scenes relevant to the current situation are reactivated at boundaries during movies and stories.
- **Nau et al. (Nat Commun 2025)** and **hippocampal reconstruction of an event's prior temporal context (bioRxiv 2025)**: reinstatement during recall or cued retrieval.

These suggest a signal exists. But reinstatement is selective and tied to particular moments, so a decoder of "what happened 3 minutes ago" may only work at certain points, such as event boundaries or callbacks to earlier plot.

## Bottom line on your question
I found no published test of whether the stimulus plus the current brain recording predicts content from long ago better than the stimulus alone. Here is how I'd design it, which fits the Huth / LeBel story data well:

1. **Target:** an embedding of the story segment at *t*−k, with k from about 20 s to several minutes. Below about 15–20 s you are mostly decoding the leftover BOLD response, not memory.
2. **Baselines, from weaker to stronger:**
   - (a) the current window of text;
   - (b) all text from *t*−k+w up to *t*;
   - (c) the whole story with only the target segment removed.

   (c) is the cleanest test. A language model given everything except the target sets the bar, so any gain from the brain has to come from a trace of the target itself.
3. **Model:** stimulus features plus brain data at *t*, compared with stimulus features alone. Use cross-validation across held-out stories, and permute the brain data across stories (not within a story) for the null distribution.
4. **Analyses worth adding:** split the gain by region (default-mode network vs. auditory cortex) and by event boundaries vs. mid-event. You could also do a within-story variant on repeated listens.

My guess: in passive listening the gain over baseline (c) will be small. It may be detectable mainly in the default-mode network, at event boundaries, and for plot-relevant earlier content. A cued-recall paradigm would give a much larger effect.

Sources:
- [Decoding the Echoes of Vision from fMRI (arXiv 2409.20428)](https://arxiv.org/html/2409.20428v1)
- [King & Wyart, chronicle of visual events (PMC8387111)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8387111)
- [Gwilliams et al. 2022, phoneme sequences](https://www.nature.com/articles/s41467-022-34326-1.pdf)
- [Reassessing prediction in the brain (arXiv 2412.19622)](https://arxiv.org/html/2412.19622v2) / [eLife](https://elifesciences.org/reviewed-preprints/110085)
- [Antonello & Huth, Predictive coding or feature discovery (PMC11025645)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11025645)
- [Llama 3.2 semantic decoding / zero-fMRI control (arXiv 2607.12079)](https://arxiv.org/pdf/2607.12079)
- [Incremental accumulation of linguistic context (Nat Commun 2025)](https://www.nature.com/articles/s41467-025-56162-9)
- [Reactivation of past information at event boundaries (PMC7614642)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7614642/)
- [Hasson lab temporal hierarchy (eLife)](https://hassonlab.princeton.edu/sites/g/files/toruqf3591/files/documents/elife-79045-v2.pdf)
- [Nau et al. 2025, neural and behavioral reinstatement](https://www.nature.com/articles/s41467-025-62375-9)
- [Hippocampal-guided reconstruction of prior temporal context](https://www.biorxiv.org/content/10.1101/2025.08.05.668710.full.pdf)
- [Tang et al., semantic reconstruction (bioRxiv)](https://www.biorxiv.org/content/10.1101/2022.09.29.509744v1.full.pdf)
- [Dynadiff, decoding from continuously evolving fMRI](https://arxiv.org/pdf/2505.14556)

## Datasets

The Huth dataset has what you're looking for. Its sessions contain several different stories each, and for most subjects the order within a session can be recovered. It also contains a design that removes your stimulus confound outright.

## Huth / LeBel dataset (OpenNeuro ds003020)

**How it's stored.** Files are organized by subject, then session, then one file per story, named like `sub-UTS01/ses-N/func/sub-UTS01_ses-N_task-<story>_bold.nii.gz`. Each story session has 5–7 different stories, recorded as separate scans. The preprocessed data in `derivatives/preprocessed_data/UTS0x/<story>.hf5` is keyed by story name only. Session and order are lost there, so you have to rebuild them from the raw file tree.

| Subjects | Story sessions | Story runs |
|---|---|---|
| UTS01–03 | 15 | 93 each |
| UTS04–08 | 5 | 30–31 each |
| UTS09–10 (added 2024–26) | 10 | 58 / 52 |

**Order within a session.** I pulled the JSON sidecar files, which hold each run's `AcquisitionTime` and `SeriesNumber`. They give the exact order for sessions 2–6 for UTS01–08, which is 247 of the 543 story runs. Later sessions (UTS01–03 sessions 7–20, and all of UTS09–10) have no sidecar, and the NIfTI headers carry no time stamp, so their order isn't in the public data. You would have to ask the Huth lab for it. Two examples:

- **UTS01, session 2:** alternateithicatom, souls, **wheretheressmoke**, avatar, legacy, odetostepfather. Gaps between stories were about 140–170 s.
- **UTS05, session 3:** the same stories as UTS01's session 3 but in a different order. So order varies somewhat across subjects.

**The useful feature: a repeated story.** `wheretheressmoke` is played once in every session, at different positions (run-1 … run-10 in the filenames). The stimulus is identical each time; only the story heard just before it changes. So any stimulus-only model has zero information about which story came before. If you can decode the previous story's content from the response to `wheretheressmoke`, that is clean evidence for a memory or context trace. It's the strongest form of the baseline you described.

**Caveats:**
- **Few pairs.** With known order there are only about 5 sessions × about 5 transitions per subject, roughly 25 story-to-story transitions. Only about 4–5 per subject end in `wheretheressmoke`, though 15-session subjects would get up to about 10 if the Huth lab shares the later orders. It's feasible but small, so pool across subjects or use generous permutation tests.
- **Gaps help.** The 2–3 minute breaks mean no blood-flow response from the previous story leaks into the next one, so any signal has to be memory or state.
- **Preprocessing may remove some signal.** The `.hf5` files are detrended and z-scored per run, and the first and last TRs are trimmed. That removes shifts in a run's average signal. A slow "mood" carryover from the previous story could partly disappear, so consider working from the raw BOLD files.

## Other datasets
- **HCP 7T movie (about 184 subjects).** Each run has 4–5 different clips with 20 s of rest between them. Clip timing is published in a [CSV](https://wiki.humanconnectome.org/docs/7T%20Movie%20watching%20task%20clip%20info%20timing%20versions%20shown%20per%20individual%20subject.html). The **same 84 s validation clip ends every run**, after different clips. That's the same identical-stimulus trick as `wheretheressmoke`, with about 4 instances per subject but far more subjects. The 20 s gap is short, so check for leftover blood-flow response.
- **MEG-MASC (Gwilliams et al. 2023).** 27 subjects, two sessions each. Four stories, split into roughly 3-minute pieces and mixed with word lists, in a Latin-square order that differs across subjects. You get millisecond resolution and order varies across subjects, but the four stories are always the same, so there's little variety in what "the previous story" can be.
- **CNeuroMod (Friends, Movie10).** Six subjects, hundreds of hours, with consecutive episodes over months. This suits "remember earlier plot" more than "previous unrelated story". The plot continuity is itself a confound that your stimulus-only baseline would have to handle.
- **Narratives (Nastase et al. 2021).** 345 subjects, 27 stories, and some subjects heard several stories. I didn't confirm whether order within a session is recorded. It probably comes down to `acq_time` or run numbers in the BIDS files.
- **NSD.** Fine for decoding the previous image a few trials back, but the 4 s spacing makes it mostly a blood-flow-overlap problem, as with the Xia et al. paper.

My recommendation: start with the repeated `wheretheressmoke` runs in ds003020 sessions 2–6, then repeat the analysis on the HCP 7T validation clip, which has many more subjects.

Sources:
- [OpenNeuro ds003020 (GitHub mirror)](https://github.com/OpenNeuroDatasets/ds003020)
- [HuthLab deep-fMRI-dataset](https://github.com/HuthLab/deep-fMRI-dataset)
- [LeBel et al. 2023, Sci Data](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10447563/)
- [HCP 7T movie clip timing](https://wiki.humanconnectome.org/docs/7T%20Movie%20watching%20task%20clip%20info%20timing%20versions%20shown%20per%20individual%20subject.html)
- [HCP 7T protocol](https://humanconnectome.org/hcp-protocols-ya-7t-imaging)
- [Finn 2021, HCP movie details](https://thefinnlab.github.io/files/Finn_NeuroImage2021.pdf)
- [MEG-MASC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10695966/) / [code](https://github.com/kingjr/meg-masc/)
- [Narratives](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479122)
- [CNeuroMod / Movie10 context](https://arxiv.org/pdf/2507.18104)
- [Dynadiff (NSD previous/next-image offsets)](https://arxiv.org/pdf/2505.14556)

Want me to write a script that pulls the story order for ds003020 sessions 2–6 and lists, for each subject, the story that came right before every `wheretheressmoke` run?
