"""Tables and figures for the 6 s chunk decoders (src/01_delay_decode.py); used by src/report_01.py."""
import glob, gzip, html, json, os, re, subprocess, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = ['vox10k', 'textwin', 'gist', 'v1']
TITLE = {'vox10k': '6 s target, chunk-text baseline', 'textwin': '6 s target, stronger text baseline',
         'gist': '30 s gist target, chunk-text baseline', 'v1': '6 s target, all-voxel PCA (superseded)'}
WIN = {2: 12, 4: 24, 8: 48}                      # text window C -> seconds
COL = {2: '#6aabf1', 4: '#2370cd', 8: '#0e3d7e'}  # ordinal blue ramp (dataviz palette steps 300 / 500 / 700; validated, light end 2.25:1 on --surface-1)
ORANGE, GRAY = '#f47230', '#8a8a84'
E = html.escape


def load():
    res, gt = {}, {}
    for t in TAGS:
        res[t] = pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in sorted(glob.glob(f'{ROOT}/results/UTS0?_{t}_delay.json.gz'))])
        res[t]['sec'] = res[t].delay * 2
        gt[t] = pd.read_csv(f'{ROOT}/results/gain_table_{t}.csv')
    return res, gt


def G(gt, t, C, sec, col='gain', subj='all', brain='brain', metric='ident'):
    g = gt[t]
    r = g[(g.metric == metric) & (g.subj == subj) & (g.brain == brain) & (g.C == C) & (g.sec == sec)]
    return float(r[col].iloc[0])


def dd(x, nd=2, scale=100, p=None):
    v = x * scale
    s = f'{v:+.{nd}f}' if round(v, nd) != 0 else '0'
    cls = 'pos' if round(v, nd) > 0 else 'neg' if round(v, nd) < 0 else ''
    star = '*' if p is not None and p < 1e-3 and round(v, nd) > 0 else ''
    return f' <span class="dd {cls}">({s}{star})</span>'


# ---------------------------------------------------------------- figures (inline SVG, hover = <title>)
def xmap(sec):  # symlog: linear to 10 s, log beyond
    return sec / 10 if sec <= 10 else 1 + np.log10(sec / 10)


def panel(title, series, ylo, yhi, yticks, yfmt, zero=None, W=330, H=250):
    """series: list of dict(name, color, pts=[(sec, y, se_or_None, tip)], dash, width)."""
    L, R, T, B = 44, 8, 22, 34
    xm = xmap(120)
    X = lambda s: L + xmap(s) / xm * (W - L - R)
    Y = lambda y: H - B - (y - ylo) / (yhi - ylo) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(title)}" style="font:10.5px system-ui,sans-serif">',
         f'<text x="{L}" y="13" fill="var(--text-1)" font-weight="600">{E(title)}</text>']
    for s in [0, 5, 10, 20, 50, 100]:
        o.append(f'<line x1="{X(s):.1f}" y1="{T}" x2="{X(s):.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{X(s):.1f}" y="{H - B + 13}" text-anchor="middle" fill="var(--text-3)">{s}</text>')
    for y in yticks:
        o.append(f'<line x1="{L}" y1="{Y(y):.1f}" x2="{W - R}" y2="{Y(y):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 4}" y="{Y(y) + 3.5:.1f}" text-anchor="end" fill="var(--text-3)">{yfmt(y)}</text>')
    if zero is not None:
        o.append(f'<line x1="{L}" y1="{Y(zero):.1f}" x2="{W - R}" y2="{Y(zero):.1f}" stroke="var(--text-3)" stroke-width="1"/>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle" fill="var(--text-2)">delay (s before now)</text>')
    for sr in series:
        pts = [(X(s), Y(min(max(y, ylo), yhi)), se, tip, y) for s, y, se, tip in sr['pts']]
        d = ' '.join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y, *_r) in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" stroke="{sr["color"]}" stroke-width="{sr.get("width", 2)}"'
                 f'{" stroke-dasharray=" + chr(34) + sr["dash"] + chr(34) if sr.get("dash") else ""}/>')
        for x, y, se, tip, yv in pts:
            if se:
                y0, y1 = Y(min(yv - se, yhi)), Y(min(yv + se, yhi))
                o.append(f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{sr["color"]}" stroke-width="1.2"/>')
            o.append(f'<g><title>{E(tip)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="transparent"/>'
                     f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 if sr.get("dash") else 3.5}" fill="{sr["color"]}" stroke="var(--surface-1)" stroke-width="1.5"/></g>')
    o.append('</svg>')
    return ''.join(o)


def legend(items):
    return '<div class=legend>' + ' '.join(
        f'<span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="{c}" stroke-width="2"'
        f'{" stroke-dasharray=" + chr(34) + d + chr(34) if d else ""}/></svg>{E(n)}</span>' for n, c, d in items) + '</div>'


def fig_abs(res, t):
    m = res[t].groupby(['model', 'sec']).ident.mean().unstack(0)
    ser = []
    for C in WIN:
        ser.append(dict(name=f'text {WIN[C]} s', color=COL[C], dash='4 3', width=1.6,
                        pts=[(s, m.loc[s, f'text{C}'], None, f'text only, {WIN[C]} s window, delay {s} s: {m.loc[s, f"text{C}"] * 100:.1f}') for s in m.index]))
        ser.append(dict(name=f'brain+text {WIN[C]} s', color=COL[C],
                        pts=[(s, m.loc[s, f'brain+text{C}'], None, f'brain + text, {WIN[C]} s window, delay {s} s: {m.loc[s, f"brain+text{C}"] * 100:.1f}') for s in m.index]))
    ser.append(dict(name='brain only', color=ORANGE, pts=[(s, m.loc[s, 'brain'], None, f'brain only, delay {s} s: {m.loc[s, "brain"] * 100:.1f}') for s in m.index]))
    return panel(TITLE[t], ser, 0.48, 1.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], lambda y: f'{y * 100:.0f}')


def fig_gain(gt, t, ylo, yhi, step):
    g = gt[t]; g = g[(g.metric == 'ident') & (g.subj == 'all')]
    ser = []
    for C in WIN:
        q = g[(g.C == C) & (g.brain == 'brain')].sort_values('sec')
        ser.append(dict(name=f'{WIN[C]} s', color=COL[C], pts=[
            (r.sec, r.gain, r.se, f'gain over {WIN[C]} s text, delay {r.sec} s: {r.gain * 100:+.2f} ± {r.se * 100:.2f} (p = {r.p:.4f}, {r.frac_pos:.0%} of stories up)')
            for r in q.itertuples()]))
    q = g[(g.C == 8) & (g.brain == 'brainshift')].sort_values('sec')
    if len(q):
        ser.append(dict(name='control', color=GRAY, dash='3 2', width=1.4, pts=[
            (r.sec, r.gain, r.se, f'time-shifted brain, 48 s text, delay {r.sec} s: {r.gain * 100:+.2f} ± {r.se * 100:.2f}') for r in q.itertuples()]))
    ticks = list(np.round(np.arange(ylo, yhi + 1e-9, step), 4))
    return panel(TITLE[t], ser, ylo, yhi, ticks, lambda y: f'{y * 100:+.1f}' if y else '0', zero=0)


# ---------------------------------------------------------------- tables
SECS = [20, 30, 40, 50, 60, 80, 100, 120]


def tab_main(gt):
    head = '<tr><th>experiment</th><th>text window</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    rows = []
    for t in ['vox10k', 'textwin', 'gist']:
        rows.append(f'<tr class=sep><td colspan={2 + len(SECS)}>{E(TITLE[t])}</td></tr>')
        g = gt[t]; g = g[(g.metric == 'ident') & (g.subj == 'all') & (g.brain == 'brain')]
        bo = {s: g[(g.sec == s)].brain_only.iloc[0] for s in SECS}
        rows.append('<tr class=ref><td>brain only</td><td></td>' + ''.join(f'<td>{bo[s] * 100:.1f}</td>' for s in SECS) + '</tr>')
        for C in WIN:
            cells = []
            for s in SECS:
                r = g[(g.C == C) & (g.sec == s)].iloc[0]
                overlap = s < 6 * C - 6
                cells.append('<td class=note>in window</td>' if overlap else f'<td>{r.text * 100:.1f}{dd(r.gain, 2, 100, r.p)}</td>')
            rows.append(f'<tr><td>text, brain + text</td><td>{WIN[C]} s</td>' + ''.join(cells) + '</tr>')
    return f'<div class=wide><table id=tab-2>{head}{"".join(rows)}</table></div>'


def tab_subj(gt):
    sel = [('vox10k', 4, 30), ('vox10k', 4, 60), ('vox10k', 8, 50), ('textwin', 4, 40), ('textwin', 8, 60), ('gist', 4, 60), ('gist', 8, 50), ('gist', 8, 80)]
    head = '<tr><th>experiment</th><th>window</th><th>delay</th>' + ''.join(f'<th>{s}</th>' for s in ['UTS01', 'UTS02', 'UTS03', 'pooled']) + '</tr>'
    rows = []
    for t, C, s in sel:
        cells = []
        for subj in ['UTS01', 'UTS02', 'UTS03', 'all']:
            v, p = G(gt, t, C, s, subj=subj), G(gt, t, C, s, 'p', subj=subj)
            cells.append(f'<td><span class="dd {"pos" if v > 0 else "neg"}">{v * 100:+.2f}{"*" if p < 1e-3 and v > 0 else ""}</span></td>')
        rows.append(f'<tr><td>{E(TITLE[t].split(",")[0])}{", stronger text" if t == "textwin" else ""}</td><td>{WIN[C]} s</td><td>{s} s</td>' + ''.join(cells) + '</tr>')
    return f'<table id=tab-3>{head}{"".join(rows)}</table>'


def tab_v1(gt):
    head = '<tr><th>brain features</th><th>window</th>' + ''.join(f'<th>{s} s</th>' for s in [6, 20, 30, 50, 60]) + '</tr>'
    rows = []
    for t in ['vox10k', 'v1']:
        for C in [2, 4]:
            cells = ''.join(f'<td>{G(gt, t, C, s) * 100:+.2f}</td>' for s in [6, 20, 30, 50, 60])
            rows.append(f'<tr{" class=ref" if t == "vox10k" else ""}><td>{"top 10k voxels by encoding r, PCA 1024 (main)" if t == "vox10k" else "all ~90k voxels, PCA 1024"}</td><td>{WIN[C]} s</td>{cells}</tr>')
    return f'<table id=tab-4>{head}{"".join(rows)}</table>'


# ---------------------------------------------------------------- compute cost
def cost(res):
    logs = {}
    for f in glob.glob(f'{ROOT}/results/logs/UTS0?_*.log'):
        if os.path.basename(f)[6:-4] not in TAGS:  # only this report's runs
            continue
        s = open(f).read()
        m = re.search(r'^done (\d+(?:\.\d+)?)', s, re.M)
        logs[os.path.basename(f)[:-4]] = (float(m.group(1)) if m else None, 'fold 0 total' in s, s)
    gpu = {k: v for k, v in logs.items() if v[1]}
    cpu = {k: v for k, v in logs.items() if not v[1] and v[0]}
    threads = {k: 48 if k in ('UTS02_v1', 'UTS03_v1') else 40 for k in cpu}
    cpu_core_h = sum(v[0] * threads[k] for k, v in cpu.items()) / 3600
    cpu_wall_h = sum(v[0] for v in cpu.values()) / 3600
    # GPU MFU estimate for the fast run (UTS01 textwin): analytic FP64 FLOPs of the ridge stage / its time / H100 FP64 peak
    k, K, nd, alphas = 256, 17 * 256, 17, 22
    out = {}
    for name, (tot, _, s) in gpu.items():
        subj, tag = name.split('_', 1)
        r = res[tag][res[tag].subj == subj]
        one = r[(r.model == 'brain') & (r.delay == 0)]
        N = one.n.sum()
        ridge_s = float(json.loads(re.findall(r'^done \d+ (\{.*\})', s, re.M)[0])['ridge'])
        fl = 0.0
        for fi, fr in one.groupby('fold'):
            nte = fr.n.sum(); ntr = N - nte; nval = 0.2 * ntr; nitr = ntr - nval
            dT = lambda C: 256 * C + (256 if tag == 'textwin' else 0)
            cfgs = [dT(C) for C in WIN] + [4096] + [dT(C) + 4096 for C in WIN for _ in range(6)]
            if tag != 'textwin':
                cfgs += [dT(C) + 4096 for C in WIN for _ in range(6)]
            blocks = [256 * C for C in WIN] + ([256] * 3 if tag == 'textwin' else []) + [4096] * (1 if tag == 'textwin' else 2)
            for n_ in (nitr, ntr):  # block Grams (upper bound: all pairs) and X^T Y, once per split
                fl += sum(2 * n_ * a * b for a in blocks for b in blocks) / 2 + sum(2 * n_ * a * K for a in blocks)
            for d in cfgs:  # validation pass per config
                fl += 9 * d ** 3 + 2 * d * d * K + 2 * nval * d * d + alphas * 2 * nval * d * K
            nref = r[r.fold == fi].groupby('model').cfg.nunique().sum()  # refits actually done
            fl += nref * (9 * 6000 ** 3 + 4 * 6000 * 6000 * K) + len(r[r.fold == fi].model.unique()) * 2 * nte * 6000 * K
        out[name] = dict(total_s=tot, ridge_s=ridge_s, tflops=fl / ridge_s / 1e12, mfu=fl / ridge_s / 67e12, folds_per_min=5 / (tot / 60))
    return dict(cpu_runs=len(cpu), cpu_wall_h=cpu_wall_h, cpu_core_h=cpu_core_h, cpu_node_h=cpu_core_h / 176,
                cpu_run_min=(min(v[0] for v in cpu.values()) / 60, max(v[0] for v in cpu.values()) / 60), gpu=out)


