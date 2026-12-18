"""Per-question decoding gains (QA targets, results stored with 03_long_decode.py --perq).

For every QA question, text window C and target delay: per story, Pearson r between the predicted and true window mean of that
question's answers over time, for brain + text and for mismatched brain + text; gain = difference, mean over stories pooled
over subjects, one-sided sign-flip test over stories (20,000 flips), Benjamini-Hochberg FDR over questions x delays per C and
tag. Future-window tags (..._future) get the same test as a control.
  .venv/bin/python -I src/06_perq.py qa_resid_feat16_lin_pq qa_resid_feat16_lin_pq_future ...   -> results/perq_<tag>.csv
"""
import glob, gzip, importlib, json, os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
QUESTIONS = importlib.import_module('00_prep_qa').QUESTIONS


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


def analyze(tag, nflip=20000, seed=0):
    fs = sorted(glob.glob(f'{ROOT}/results/UTS0?_{tag}_long.json.gz'))
    df = pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in fs])
    df = df[df.rq.notna()]
    rng = np.random.default_rng(seed)
    rows = []
    m = re.search(r'_q(\d+)q(\d+)', tag)  # decoders trained on a subset of questions (--qtarget): map target slots to question ids
    qmap = [int(m.group(1)), int(m.group(2))] if m else list(range(len(QUESTIONS)))
    for C in sorted({int(m[-1]) for m in df.model if m.startswith('text')}):
        a = df[df.model == f'brain+text{C}'].set_index(['subj', 'story', 'win', 'delay']).rq
        b = df[df.model == f'brainmm+text{C}'].set_index(['subj', 'story', 'win', 'delay']).rq
        t = df[df.model == f'text{C}'].set_index(['subj', 'story', 'win', 'delay']).rq
        keys = a.index.intersection(b.index)
        D = pd.DataFrame({'d': [np.array(a[k]) - np.array(b[k]) for k in keys], 'rt': [np.array(t[k]) for k in keys]}, index=keys).reset_index()
        for (w, d), g in D.groupby(['win', 'delay']):
            X = np.stack(g.d.values)  # stories x questions
            X = np.nan_to_num(X)
            n = X.shape[0]; obs = X.mean(0)
            flips = rng.choice([-1.0, 1.0], size=(nflip, n))
            null = flips @ X / n
            p = ((null >= obs[None]).sum(0) + 1) / (nflip + 1)
            rt = np.nan_to_num(np.stack(g.rt.values)).mean(0)
            for qi in range(X.shape[1]):
                rows.append(dict(tag=tag, C=C, win=int(w), win_sec=2 * int(w), delay=int(d), sec=2 * int(d), q=qi, question=QUESTIONS[qmap[qi]],
                                 gain_r=float(obs[qi]), se=float(X[:, qi].std() / np.sqrt(n)), p=float(p[qi]), r_text=float(rt[qi]), n=n))
    R = pd.DataFrame(rows)
    R['q_fdr'] = np.nan
    for C, g in R.groupby('C'):
        R.loc[g.index, 'q_fdr'] = bh(g.p.values)
    R.to_csv(f'{ROOT}/results/perq_{tag}.csv', index=False)
    return R


def confirm(tag, nsplit=20, min_sec=24, nflip=20000, seed=0):
    """split-half confirmation: per random half of the stories (balanced over subjects), pick the questions whose past gain
    (delays >= min_sec, any C) passes FDR < 0.05 on that half; test their mean gain on the other half (one-sided sign flip).
    Returns, per split, the selected questions and the held-out p-value; and how often each question is selected."""
    fs = sorted(glob.glob(f'{ROOT}/results/UTS0?_{tag}_long.json.gz'))
    df = pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in fs]); df = df[df.rq.notna() & (2 * df.delay >= min_sec)]
    assert len(df), f'{tag}: no past delays >= {min_sec} s (the split-half test is for past windows)'
    rng = np.random.default_rng(seed)
    D = {}
    for C in sorted({int(m[-1]) for m in df.model if m.startswith('text')}):
        a = df[df.model == f'brain+text{C}'].set_index(['subj', 'story', 'win', 'delay']).rq
        b = df[df.model == f'brainmm+text{C}'].set_index(['subj', 'story', 'win', 'delay']).rq
        for k in a.index.intersection(b.index):
            D[(C,) + k] = np.nan_to_num(np.array(a[k]) - np.array(b[k]))
    keys = pd.DataFrame(list(D.keys()), columns=['C', 'subj', 'story', 'win', 'delay'])
    units = keys[['subj', 'story']].drop_duplicates().values.tolist()
    out = []
    for sp in range(nsplit):
        half = set(map(tuple, [units[i] for i in rng.permutation(len(units))[:len(units) // 2]]))
        res = {}
        for part in (0, 1):
            g = keys[[((u, s) in half) == (part == 0) for u, s in zip(keys.subj, keys.story)]]
            res[part] = g
        # discovery on half 0
        tests = []
        for (C, w, d), g in res[0].groupby(['C', 'win', 'delay']):
            X = np.stack([D[(C, r.subj, r.story, w, d)] for r in g.itertuples()]); n = X.shape[0]
            null = rng.choice([-1.0, 1.0], size=(nflip // 4, n)) @ X / n
            p = ((null >= X.mean(0)[None]).sum(0) + 1) / (nflip // 4 + 1)
            tests += [(C, w, d, qi, p[qi]) for qi in range(X.shape[1])]
        T_ = pd.DataFrame(tests, columns=['C', 'win', 'delay', 'q', 'p']); T_['q_fdr'] = bh(T_.p.values)
        sel = T_[T_.q_fdr < 0.05]
        if not len(sel):
            out.append(dict(split=sp, selected=[], p_heldout=np.nan, gain_heldout=np.nan)); continue
        # held-out: per story, mean gain over the selected (C, win, delay, question) cells
        per = {}
        for r in sel.itertuples():
            g = res[1][(res[1].C == r.C) & (res[1].win == r.win) & (res[1].delay == r.delay)]
            for x in g.itertuples():
                per.setdefault((x.subj, x.story), []).append(D[(r.C, x.subj, x.story, r.win, r.delay)][r.q])
        v = np.array([np.mean(x) for x in per.values()])
        null = rng.choice([-1.0, 1.0], size=(nflip, len(v))) @ v / len(v)
        out.append(dict(split=sp, selected=sorted(set(sel.q.tolist())), n_cells=len(sel), gain_heldout=float(v.mean()),
                        p_heldout=float(((null >= v.mean()).sum() + 1) / (nflip + 1))))
    O = pd.DataFrame(out)
    freq = pd.Series([q for x in O.selected for q in x]).value_counts() / nsplit
    json.dump(dict(tag=tag, min_sec=min_sec, splits=O.to_dict('records'), select_freq={QUESTIONS[int(k)]: float(v) for k, v in freq.items()}),
              open(f'{ROOT}/results/perq_confirm_{tag}.json', 'w'), indent=1, default=float)
    return O, freq


if __name__ == '__main__':
    if sys.argv[1] == '--confirm':
        for tag in sys.argv[2:]:
            O, freq = confirm(tag)
            print(tag, O[['split', 'n_cells', 'gain_heldout', 'p_heldout']].to_string(index=False))
            print({QUESTIONS[int(k)][:50]: round(v, 2) for k, v in freq.items()})
        sys.exit()
    for tag in sys.argv[1:]:
        R = analyze(tag)
        s = R[(R.q_fdr < 0.05)]
        print(f'{tag}: {len(R)} tests, {len(s)} at FDR < 0.05')
        print(s.sort_values('p').head(12)[['C', 'sec', 'question', 'gain_r', 'p', 'q_fdr']].to_string(index=False))
