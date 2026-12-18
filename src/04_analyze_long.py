"""Paired statistics for 03_long_decode.py runs: gain of (X + text) over text per story, for X = brain and the two nulls
(brainmm: another story's brain; brainshift: brain rolled by half the story), per target window, delay and text window C,
and 'brain-mm' = brain + text minus brainmm + text: the main test, since the joint ridge models gain slightly over text alone
from their extra hyperparameter choices even with an unrelated brain block (the null calibration printed below shows this).

Writes results/long_gain_<tag>.csv (columns as gain_table_*.csv plus win, win_sec) and prints, per tag, the calibration of
the nulls (share of null tests with p < 0.05; about 0.05 if the pipeline does not overfit) and of the real brain.
With several seed tags it also prints how well the gain profile reproduces across story-to-fold shuffles.
  .venv/bin/python -I src/04_analyze_long.py qa emb qa_resid emb_resid qa_seed1 qa_seed2
"""
import glob, gzip, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLIPS = {}


def signflip_p(x, n=20000):
    x = np.asarray(x)
    if len(x) not in FLIPS:
        FLIPS[len(x)] = np.random.default_rng(len(x)).choice([-1.0, 1.0], size=(n, len(x)))
    return float(((FLIPS[len(x)] @ x) / len(x) >= x.mean()).mean())


def load(tag):
    fs = sorted(glob.glob(f'{ROOT}/results/UTS0?_{tag}_long.json.gz')) + sorted(glob.glob(f'{ROOT}/results/ALL3_{tag}_long.json.gz')) + sorted(glob.glob(f'{ROOT}/results/UTS0?m_{tag}_long.json.gz'))  # ALL3: multi-subject decoder; UTS0Xm: one subject on its split
    return pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in fs]) if fs else None


def gain_table(tag):
    df = load(tag)
    rows = []
    for metric in ['ident', 'r2']:
        piv = df.pivot_table(index=['subj', 'story', 'win', 'delay'], columns='model', values=metric).reset_index()
        Cs = sorted(int(c[4:]) for c in piv.columns if c.startswith('text'))
        for subj in sorted(df.subj.unique()) + ['all']:
            p = piv if subj == 'all' else piv[piv.subj == subj]
            for (w, d), q in p.groupby(['win', 'delay']):
                for C in Cs:
                    for ctrl in ['brain', 'brainmm', 'brainshift', 'brain-mm', 'brainshift-mm']:
                        # 'brain-mm': brain + text against mismatched-brain + text (same model flexibility; the main test);
                        # 'brainshift-mm': null against null, the calibration of that test (shifted brain keeps story-level information)
                        ref = q[f'brainmm+text{C}'] if ctrl.endswith('-mm') else q[f'text{C}']
                        g = (q[f'{ctrl.split("-")[0]}+text{C}'] - ref).values
                        rows.append(dict(metric=metric, subj=subj, win=int(w), win_sec=2 * int(w), delay=int(d), sec=2 * int(d), C=C,
                                         brain=ctrl, text=ref.mean(), both=q[f'{ctrl.split("-")[0]}+text{C}'].mean(),
                                         brain_only=q['brain'].mean(), gain=g.mean(), se=g.std(ddof=1) / np.sqrt(len(g)), n=len(g),
                                         frac_pos=(g > 0).mean(), p=signflip_p(g)))
    G = pd.DataFrame(rows)
    G.to_csv(f'{ROOT}/results/long_gain_{tag}.csv', index=False)
    return G


def calibration(G):
    q = G[G.subj == 'all']
    return q.groupby(['metric', 'brain']).p.agg(n='size', frac_p05=lambda p: (p < 0.05).mean(), frac_p001=lambda p: (p < 0.001).mean())


if __name__ == '__main__':
    tags = sys.argv[1:] or ['qa', 'emb', 'qa_resid', 'emb_resid', 'qa_seed1', 'qa_seed2']
    Gs = {}
    for tag in tags:
        if load(tag) is None:
            print('skip', tag); continue
        Gs[tag] = G = gain_table(tag)
        print(f'== {tag}: calibration (pooled tests over windows x delays x C; nulls should give frac_p05 ~ 0.05)')
        print(calibration(G).round(3).to_string())
        t = G[(G.metric == 'ident') & (G.subj == 'all') & (G.brain == 'brain-mm')]
        print(' identification gain x100 (brain + text over mismatched brain + text):')
        print((t.pivot_table(index=['win_sec', 'C'], columns='sec', values='gain') * 100).round(2).to_string())
    seeds = [t for t in ['qa', 'qa_seed1', 'qa_seed2'] if t in Gs]
    if len(seeds) > 1:
        key = ['metric', 'win', 'delay', 'C']
        M = pd.concat({t: Gs[t][(Gs[t].subj == 'all') & (Gs[t].brain == 'brain-mm')].set_index(key).gain for t in seeds}, axis=1)
        for m in ['ident', 'r2']:
            print(f'== fold-shuffle stability ({m}): correlation of gain profiles across seeds')
            print(M.loc[m].corr().round(3).to_string())
