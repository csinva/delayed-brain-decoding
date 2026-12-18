"""Paired statistics for one experiment: gain of (brain + text) over text-only, per delay and text window.

Reads results/UTS0?_<tag>_delay.json.gz (from 01_delay_decode*.py), writes results/gain_table_<tag>.csv with, for every
metric (ident, r2), subject (UTS01-03 and 'all' pooled), delay and text window C: mean text-only score, mean brain+text
score, mean brain-only score, mean per-story gain, its SE over stories, share of stories with a positive gain and a
one-sided sign-flip p-value (20,000 flips) over stories. 'brainshift' rows are the time-shifted control; 'brain-shift'
rows compare brain + text with shifted brain + text (same model flexibility; see src/04_analyze_long.py).
  .venv/bin/python src/02_analyze.py vox10k      # tags: v1, vox10k, gist, textwin
"""
import glob, gzip, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)


def signflip_p(x, n=20000):
    x = np.asarray(x)
    flips = rng.choice([-1, 1], size=(n, len(x)))
    return float(((flips * x).mean(1) >= x.mean()).mean())


def gain_table(tag):
    df = pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in sorted(glob.glob(f'{ROOT}/results/UTS0?_{tag}_delay.json.gz'))])
    rows = []
    for metric in ['ident', 'r2']:
        piv = df.pivot_table(index=['subj', 'story', 'delay'], columns='model', values=metric).reset_index()
        for subj in sorted(df.subj.unique()) + ['all']:
            p = piv if subj == 'all' else piv[piv.subj == subj]
            for d in sorted(p.delay.unique()):
                q = p[p.delay == d]
                for C in sorted(int(c[4:]) for c in piv.columns if c.startswith('text')):
                    for ctrl in ['brain', 'brainshift', 'brain-shift']:  # brain-shift: brain + text vs shifted brain + text
                        both, ref = f'{ctrl.split("-")[0]}+text{C}', (f'brainshift+text{C}' if ctrl == 'brain-shift' else f'text{C}')
                        if both not in q or ref not in q:
                            continue
                        g = (q[both] - q[ref]).values
                        rows.append(dict(metric=metric, subj=subj, delay=int(d), sec=2 * int(d), C=C, brain=ctrl,
                                         text=q[ref].mean(), both=q[both].mean(), brain_only=q['brain'].mean(),
                                         gain=g.mean(), se=g.std(ddof=1) / np.sqrt(len(g)), n=len(g),
                                         frac_pos=(g > 0).mean(), p=signflip_p(g)))
    G = pd.DataFrame(rows)
    G.to_csv(f'{ROOT}/results/gain_table_{tag}.csv', index=False)
    return G


if __name__ == '__main__':
    for tag in sys.argv[1:] or ['v1', 'vox10k', 'gist', 'textwin']:
        G = gain_table(tag)
        t = G[(G.metric == 'ident') & (G.subj == 'all') & (G.brain == 'brain')]
        print(f'== {tag}: identification gain of brain+text over text (pooled)')
        print(t.pivot_table(index='C', columns='sec', values='gain').round(4).to_string())
