"""Tables and figures for the long-window decoders (src/03_long_decode.py, src/04_analyze_long.py); used by src/report_01.py."""
import glob, importlib, json, os, re, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
r1 = importlib.import_module('rep_chunks')
ROOT, E, WIN, COL, GRAY, panel, legend = r1.ROOT, r1.E, r1.WIN, r1.COL, r1.GRAY, r1.panel, r1.legend
QA = importlib.import_module('00_prep_qa').QUESTIONS
TAGS = ['qa', 'qa_resid', 'emb', 'emb_resid', 'qa_seed1', 'qa_seed2']
NAME = {'qa': 'QA targets, raw brain', 'qa_resid': 'QA targets, residual brain', 'emb': 'embedding targets, raw brain',
        'emb_resid': 'embedding targets, residual brain', 'qa_seed1': 'QA, raw, fold shuffle 1', 'qa_seed2': 'QA, raw, fold shuffle 2'}


def load():
    return {t: pd.read_csv(f'{ROOT}/results/long_gain_{t}.csv') for t in TAGS if os.path.exists(f'{ROOT}/results/long_gain_{t}.csv')}


def g(G, t, W, C, sec, col='gain', brain='brain-mm', subj='all', metric='ident'):
    q = G[t]; q = q[(q.metric == metric) & (q.subj == subj) & (q.brain == brain) & (q.win_sec == W) & (q.C == C) & (q.sec == sec)]
    return float(q[col].iloc[0])


def ddv(v, p=None, nd=2):
    v = v * 100
    cls = 'pos' if round(v, nd) > 0 else 'neg' if round(v, nd) < 0 else ''
    star = '*' if p is not None and p < 1e-3 and round(v, nd) > 0 else ''
    return f'<span class="dd {cls}">{v:+.{nd}f}{star}</span>'


# ---------------------------------------------------------------- figures
def fig_gain(G, t, W, lo, hi, step, metric='ident', Cs=(2, 4, 8)):
    q = G[t]; q = q[(q.metric == metric) & (q.subj == 'all') & (q.win_sec == W)]
    unit = 'points' if metric == 'ident' else 'R2 x100'
    ser = []
    for C in Cs:
        z = q[(q.C == C) & (q.brain == 'brain-mm')].sort_values('sec')
        ser.append(dict(name=f'{WIN[C]} s', color=COL[C], pts=[
            (r.sec, r.gain, r.se, f'{W} s window ending {r.sec} s ago, {WIN[C]} s of text: brain vs mismatched brain {r.gain * 100:+.2f} ± {r.se * 100:.2f} {unit} (p = {r.p:.4f}, {r.frac_pos:.0%} of stories up)')
            for r in z.itertuples()]))
    z = q[(q.C == 4) & (q.brain == 'brainmm')].sort_values('sec')
    ser.append(dict(name='null', color=GRAY, dash='3 2', width=1.4, pts=[
        (r.sec, r.gain, r.se, f'mismatched brain + 24 s text vs text alone, {W} s window ending {r.sec} s ago: {r.gain * 100:+.2f} ± {r.se * 100:.2f}') for r in z.itertuples()]))
    ticks = list(np.round(np.arange(lo, hi + 1e-9, step), 4))
    return panel(f'{W} s target window', ser, lo, hi, ticks, lambda y: f'{y * 100:+.0f}' if y else '0', zero=0)


# ---------------------------------------------------------------- tables
SECS = [6, 12, 24, 40, 60, 80, 100, 120]


def tab_main(G):
    head = '<tr><th>text window</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    rows = []
    for tgt in ['qa', 'emb']:
        for W in [6, 30, 60]:
            rows.append(f'<tr class=sep><td colspan={1 + len(SECS)}>{"QA answers" if tgt == "qa" else "mpnet embedding"}, mean over a {W} s window ending d s ago</td></tr>')
            for C in WIN:
                cells = []
                for s in SECS:
                    v, p = g(G, tgt, W, C, s), g(G, tgt, W, C, s, 'p')
                    vr = g(G, f'{tgt}_resid', W, C, s) if f'{tgt}_resid' in G and C >= 4 else np.nan  # C = 2: residual leaks pre-window text
                    txt = g(G, tgt, W, C, s, 'text', brain='brainmm')
                    if txt > 0.97:
                        cells.append('<td class=note>in window</td>'); continue
                    star = '*' if p < 1e-3 and v > 0 else ''
                    cells.append(f'<td>{v * 100:+.2f}{star}{r1.dd(vr - v, 2) if vr == vr else ""}</td>')
                rows.append(f'<tr><td>{WIN[C]} s</td>' + ''.join(cells) + '</tr>')
    return f'<div class=wide><table id=tab-2><caption><b>Table 2.</b> Gain in identification (x100) of brain + text over mismatched-story brain + text, raw brain features, pooled over 252 held-out stories (* p &lt; 0.001, one-sided sign-flip over stories). In parentheses: the change when the brain features are residualized on the current text (blue: residualizing helps), shown for the 24 and 48 s text windows only, since with 12 s of text the residualization uses text from before the window (<a href="#sec-2">Sec. 2</a>). "in window": the mismatched model identifies the target above 97.</caption>{head}{"".join(rows)}</table></div>'


def tab_calib(G):
    head = '<tr><th>run</th><th>comparison</th><th>metric</th><th>tests</th><th>p &lt; 0.05</th><th>p &lt; 0.001</th><th>mean gain</th><th>max gain</th></tr>'
    rows = []
    lab = {'brainmm': 'mismatched brain + text vs text', 'brainshift': 'shifted brain + text vs text',
           'brainshift-mm': 'shifted vs mismatched brain (null vs null)', 'brain-mm': 'brain + text vs mismatched brain + text'}
    for t in ['qa', 'qa_resid', 'emb', 'emb_resid']:
        if t not in G:
            continue
        rows.append(f'<tr class=sep><td colspan=8>{E(NAME[t])}</td></tr>')
        for b in ['brainmm', 'brainshift', 'brainshift-mm', 'brain-mm']:
            for m in ['ident', 'r2']:
                q = G[t]; q = q[(q.subj == 'all') & (q.brain == b) & (q.metric == m)]
                cls = ' class=ref' if b == 'brain-mm' else ''
                rows.append(f'<tr{cls}><td></td><td>{lab[b]}</td><td>{"identification" if m == "ident" else "R&sup2;"}</td><td>{len(q)}</td>'
                            f'<td>{(q.p < 0.05).mean():.0%}</td><td>{(q.p < 0.001).mean():.0%}</td><td>{q.gain.mean() * 100:+.3f}</td><td>{q.gain.max() * 100:+.2f}</td></tr>')
    return f'<table id=tab-3><caption><b>Table 3.</b> Calibration over all 108 pooled tests per run (3 target windows x 12 delays x 3 text windows), gains x100. If nothing overfits, a null comparison is significant at p &lt; 0.05 in about 5% of tests and at p &lt; 0.001 in about 0.1%. Shaded rows: the main test.</caption>{head}{"".join(rows)}</table>'


def tab_seed(G):
    sel = [(30, 2, 12), (30, 4, 24), (60, 4, 40), (60, 8, 60), (30, 8, 80)]
    seeds = [t for t in ['qa', 'qa_seed1', 'qa_seed2'] if t in G]
    head = '<tr><th>window</th><th>text</th><th>delay</th>' + ''.join(f'<th>{"folds of 01" if t == "qa" else "shuffle " + t[-1]}</th>' for t in seeds) + '</tr>'
    rows = [f'<tr><td>{W} s</td><td>{WIN[C]} s</td><td>{s} s</td>' + ''.join(f'<td>{ddv(g(G, t, W, C, s), g(G, t, W, C, s, "p"))}</td>' for t in seeds) + '</tr>' for W, C, s in sel]
    key = ['metric', 'win', 'delay', 'C']
    M = pd.concat({t: G[t][(G[t].subj == 'all') & (G[t].brain == 'brain-mm')].set_index(key).gain for t in seeds}, axis=1)
    cors = {m: M.loc[m].corr().values[np.triu_indices(len(seeds), 1)] for m in ['ident', 'r2']}
    rows.append(f'<tr class=mean><td colspan=3>correlation of the 108 gains between shuffles (min, identification / R&sup2;)</td><td colspan={len(seeds)}>{cors["ident"].min():.3f} / {cors["r2"].min():.3f}</td></tr>')
    return f'<table id=tab-4><caption><b>Table 4.</b> Gain in identification (x100) of brain + text over mismatched brain + text (QA targets, raw brain) when the 84 stories are reshuffled into 5 folds with different seeds (new voxel selection, PCA and hyperparameters per fold); * p &lt; 0.001.</caption>{head}{"".join(rows)}</table>', cors


def tab_subj(G):
    sel = [('qa', 30, 2, 12), ('qa', 30, 4, 24), ('qa', 60, 4, 40), ('qa', 60, 8, 60), ('emb', 30, 4, 24), ('emb', 60, 8, 60)]
    head = '<tr><th>target</th><th>window</th><th>text</th><th>delay</th>' + ''.join(f'<th>{s}</th>' for s in ['UTS01', 'UTS02', 'UTS03', 'pooled']) + '</tr>'
    rows = [f'<tr><td>{"QA" if t == "qa" else "embedding"}</td><td>{W} s</td><td>{WIN[C]} s</td><td>{s} s</td>' +
            ''.join(f'<td>{ddv(g(G, t, W, C, s, subj=u), g(G, t, W, C, s, "p", subj=u))}</td>' for u in ['UTS01', 'UTS02', 'UTS03', 'all']) + '</tr>'
            for t, W, C, s in sel if t in G]
    return f'<table id=tab-5><caption><b>Table 5.</b> Gain in identification (x100) of brain + text over mismatched brain + text per subject (84 stories each) and pooled, raw brain; * p &lt; 0.001.</caption>{head}{"".join(rows)}</table>'


def tab_iter1():
    rows = []
    for t, C, s, lab in [('vox10k', 2, 20, '6 s chunk'), ('vox10k', 4, 60, '6 s chunk'), ('vox10k', 8, 50, '6 s chunk'), ('vox10k', 8, 100, '6 s chunk'),
                         ('gist', 8, 50, '30 s gist'), ('gist', 8, 80, '30 s gist')]:
        q = pd.read_csv(f'{ROOT}/results/gain_table_{t}.csv'); q = q[(q.metric == 'ident') & (q.subj == 'all') & (q.C == C) & (q.sec == s)]
        a, b = q[q.brain == 'brain'].iloc[0], q[q.brain == 'brain-shift'].iloc[0]
        rows.append(f'<tr><td>{lab}</td><td>{WIN[C]} s</td><td>{s} s</td><td>{ddv(a.gain, a.p)}</td><td>{ddv(b.gain, b.p)}</td></tr>')
    return ('<table id=tab-6><caption><b>Table 6.</b> Report 01 rechecked: gain in identification (x100) of brain + text over text alone (as reported there) and over time-shifted brain + text (same model flexibility); * p &lt; 0.001.</caption>'
            '<tr><th>target</th><th>text</th><th>delay</th><th>over text</th><th>over shifted brain + text</th></tr>' + ''.join(rows) + '</table>')


# ---------------------------------------------------------------- cost
def cost():
    runs = {}
    for f in glob.glob(f'{ROOT}/results/logs/UTS0?_*_long.log'):
        s = open(f).read()
        folds = [float(x) for x in re.findall(r'fold \d total (\d+)s', s)]
        runs[os.path.basename(f)[:-9]] = sum(folds)
    qa = [open(f).read() for f in glob.glob(f'{ROOT}/results/logs/qa_shard*.log')]
    qa_s = [int(re.search(r'^done (\d+) tokens (\d+)', s, re.M).group(1)) for s in qa]
    qa_tok = sum(int(re.search(r'^done (\d+) tokens (\d+)', s, re.M).group(2)) for s in qa)
    return dict(gpu_h=sum(runs.values()) / 3600, n_runs=len(runs), fold_min=np.median([v for v in runs.values()]) / 5 / 60,
                qa_gpu_h=sum(qa_s) / 3600, qa_tok=qa_tok, qa_tflops=2 * 3.1e9 * qa_tok / sum(qa_s) / 1e12)


