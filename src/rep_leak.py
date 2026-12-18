"""Tables and figures for the leakage checks (held-out feature maps, filter simulation, reprocessed raw BOLD, future targets); used by src/report_01.py."""
import glob, importlib, json, os, re, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
r1 = importlib.import_module('rep_chunks')
ROOT, E, WIN, COL, GRAY, ORANGE, panel, legend = r1.ROOT, r1.E, r1.WIN, r1.COL, r1.GRAY, r1.ORANGE, r1.panel, r1.legend
CH = {}  # cached csvs


def tab(tag, long):
    k = (tag, long)
    if k not in CH:
        CH[k] = pd.read_csv(f'{ROOT}/results/{"long_gain" if long else "gain_table"}_{tag}.csv')
    return CH[k]


def gv(tag, C, sec, col='gain', subj='all', long=True, W=30):
    """gain (x1) of brain + text over the matched null + text: mismatched brain for QA targets (long), shifted brain for chunks."""
    q = tab(tag, long)
    q = q[(q.metric == 'ident') & (q.subj == subj) & (q.C == C) & (q.sec == sec) & (q.brain == ('brain-mm' if long else 'brain-shift'))]
    if long:
        q = q[q.win_sec == W]
    return float(q[col].iloc[0]) if len(q) else np.nan


def cell(v, p=None, ref=None):
    if v != v:
        return '<td class=note>n/a</td>'
    star = '*' if p is not None and p < 1e-3 and v > 0 else ''
    d = r1.dd(v - ref, 2) if ref is not None and ref == ref else ''
    return f'<td>{v * 100:+.2f}{star}{d}</td>'


def curve(tag, C, long=True, W=30, subj='all'):
    q = tab(tag, long)
    q = q[(q.metric == 'ident') & (q.subj == subj) & (q.C == C) & (q.brain == ('brain-mm' if long else 'brain-shift'))]
    if long:
        q = q[q.win_sec == W]
    return q.sort_values('sec')


def fig(series_spec, title_fn, lims, Cs=(2, 4, 8), long=True):
    """series_spec: list of (tag, name, color, dash). One panel per text window C."""
    out = []
    for C in Cs:
        ser = []
        for tag, name, color, dash in series_spec:
            q = curve(tag, C, long)
            ser.append(dict(name=name, color=color, dash=dash, width=1.6 if dash else 2, pts=[
                (r.sec, r.gain, r.se, f'{name}, {WIN[C]} s of text, {r.sec} s back: {r.gain * 100:+.2f} ± {r.se * 100:.2f} (p = {r.p:.4f})') for r in q.itertuples()]))
        lo, hi, st = lims[C]
        ticks = list(np.round(np.arange(lo, hi + 1e-9, st), 4))
        nd = 1 if st < 0.01 else 0
        out.append(f'<div>{panel(title_fn(C), ser, lo, hi, ticks, lambda y, nd=nd: f"{y * 100:+.{nd}f}" if y else "0", zero=0)}</div>')
    return ''.join(out)


# ---------------------------------------------------------------- tables
def tab_feat():
    rows, SECS = [], [12, 24, 40, 60, 80]
    head = '<tr><th>target, brain</th><th>text</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    for (a, b, long, lab) in [('vox10k', 'feat16', False, '6 s chunk, raw brain'), ('qa', 'qa_feat16', True, 'QA 30 s window, raw brain'),
                              ('qa_resid', 'qa_resid_feat16', True, 'QA 30 s window, residual brain')]:
        rows.append(f'<tr class=sep><td colspan={2 + len(SECS)}>{lab}</td></tr>')
        for C in WIN:
            ra = [gv(a, C, s, long=long) for s in SECS]
            if all(abs(x) < 5e-4 for x in ra):
                continue
            rows.append(f'<tr class=ref><td>per-fold maps (84 stories)</td><td>{WIN[C]} s</td>' + ''.join(cell(x, gv(a, C, s, "p", long=long)) for x, s in zip(ra, SECS)) + '</tr>')
            rows.append(f'<tr><td>held-out maps (68 stories)</td><td>{WIN[C]} s</td>' + ''.join(cell(gv(b, C, s, long=long), gv(b, C, s, "p", long=long), x) for x, s in zip(ra, SECS)) + '</tr>')
    return ('<div class=wide><table id=tab-2><caption><b>Table 2.</b> Gain in identification (x100) of brain + text over the matched null + text (shifted brain for 6 s chunks, '
            'mismatched-story brain for QA targets), pooled over 3 subjects; * p &lt; 0.001. Shaded: feature maps fit per fold on its training stories (reports 01-02); '
            'below: maps fit once on 16 held-out stories that the decoder never uses, with the change in parentheses. Rows where every gain is 0 (target inside the text window) are omitted.</caption>'
            + head + ''.join(rows) + '</table></div>')


def tab_sim_chunk():
    SECS = [6, 12, 20, 30, 40, 60, 80]
    head = '<tr><th>brain</th><th>text</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    rows = []
    for C in (2, 4, 8):
        rows.append(f'<tr class=sep><td colspan={2 + len(SECS)}>{WIN[C]} s of text</td></tr>')
        for tag, lab in [('vox10k', 'real (release)'), ('sim_evoked_sg121', 'evoked, 240 s filter, no noise'), ('sim_evoked_sg121_noise', 'evoked, 240 s filter, + noise'),
                         ('sim_evoked_sg', 'evoked, 120 s filter, no noise'), ('sim_evoked', 'evoked, no filter, no noise')]:
            rows.append(f'<tr{" class=ref" if tag == "vox10k" else ""}><td>{lab}</td><td>{WIN[C]} s</td>' + ''.join(cell(gv(tag, C, s, long=False), gv(tag, C, s, 'p', long=False)) for s in SECS) + '</tr>')
    return ('<div class=wide><table id=tab-3><caption><b>Table 3.</b> Leak simulation for report 01 (6 s chunk targets): gain in identification (x100) of brain + text over shifted brain + text, '
            'pooled over 3 subjects (* p &lt; 0.001). "Evoked" is a brain built from the current text only (encoding model from the text 2 to 8 s before each row), so any gain at delays '
            'past the text window comes from the filter. "+ noise": plus another story\'s real BOLD.</caption>' + head + ''.join(rows) + '</table></div>')


def tab_unf():
    SECS = [12, 24, 40, 60, 80]
    head = '<tr><th>target, brain</th><th>text</th><th>responses</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    rows = []
    for (pre, long, lab) in [('feat16', False, '6 s chunk, raw brain'), ('qa_feat16', True, 'QA 30 s window, raw brain'), ('qa_resid_feat16', True, 'QA 30 s window, residual brain')]:
        rows.append(f'<tr class=sep><td colspan={3 + len(SECS)}>{lab}</td></tr>')
        for C in WIN:
            a = [gv(f'{pre}_sg121', C, s, long=long) for s in SECS]
            if all(abs(x) < 5e-4 for x in a):
                continue
            rows.append(f'<tr class=ref><td></td><td>{WIN[C]} s</td><td>240 s filter (re-created release)</td>' + ''.join(cell(x, gv(f"{pre}_sg121", C, s, "p", long=long)) for x, s in zip(a, SECS)) + '</tr>')
            rows.append(f'<tr><td></td><td>{WIN[C]} s</td><td>linear detrend only</td>' + ''.join(cell(gv(f"{pre}_lin", C, s, long=long), gv(f"{pre}_lin", C, s, "p", long=long), x) for x, s in zip(a, SECS)) + '</tr>')
    return ('<div class=wide><table id=tab-6><caption><b>Table 6.</b> Responses reprocessed from raw BOLD (3 subjects, 65-66 analysis stories each after 16 held-out feature stories and '
            'the stories that failed validation): gain in identification (x100) over the matched null + text (* p &lt; 0.001). Shaded: the 240 s Savitzky-Golay filter that reproduces the release; '
            'below: linear detrend only, which mixes no time points, with the change in parentheses.</caption>' + head + ''.join(rows) + '</table></div>')


def tab_valid():
    rows = []
    for s in ['UTS01', 'UTS02', 'UTS03']:
        f = f'{ROOT}/results/{s}_reprocess_check.json'
        if not os.path.exists(f):
            continue
        c = json.load(open(f)); r = np.array([x['median_r'] for x in c]); ok = r >= 0.7
        rows.append(f'<tr><td>{s}</td><td>{len(c)}</td><td>{ok.sum()}</td><td>{np.median(r[ok]):.3f}</td><td>{np.percentile(r[ok], 5):.3f}</td>'
                    f'<td>{E(", ".join(x["story"] for x, k in zip(c, ok) if not k))}</td></tr>')
    return ('<table id=tab-4><caption><b>Table 4.</b> Validation of the reprocessing: per-voxel correlation over time between the re-created release (240 s filter) and the released '
            '.hf5 responses, median over voxels per story. Stories below 0.7 are left out; treasureisland (UTS01) failed registration.</caption>'
            '<tr><th>subject</th><th>stories</th><th>kept</th><th>median r</th><th>5th percentile</th><th>left out</th></tr>' + ''.join(rows) + '</table>')


def tab_window():
    SECS = [12, 24, 40, 60, 80]
    head = '<tr><th>text</th><th>responses</th>' + ''.join(f'<th>{s} s</th>' for s in SECS) + '</tr>'
    rows = []
    for C in (2, 4):
        ref = [gv('qa_resid_feat16_rel82', C, s, subj='UTS03') for s in SECS]
        rows.append(f'<tr class=ref><td>{WIN[C]} s</td><td>released .hf5</td>' + ''.join(cell(x, gv('qa_resid_feat16_rel82', C, s, 'p', subj='UTS03')) for x, s in zip(ref, SECS)) + '</tr>')
        for tag, lab in [('qa_resid_feat16_sg121', 'reprocessed, 240 s filter'), ('qa_resid_feat16_sg', 'reprocessed, 120 s filter'), ('qa_resid_feat16_lin', 'reprocessed, linear detrend'),
                         ('qa_resid_feat16_diff', 'slow band only: release minus 120 s version')]:
            rows.append(f'<tr><td>{WIN[C]} s</td><td>{lab}</td>' + ''.join(cell(gv(tag, C, s, subj='UTS03'), gv(tag, C, s, 'p', subj='UTS03'), x) for x, s in zip(ref, SECS)) + '</tr>')
    return ('<div class=wide><table id=tab-5><caption><b>Table 5.</b> UTS03 only, the same 82 stories and held-out split for all rows: gain in identification (x100) of residual brain + text over '
            'mismatched brain + text for QA answers averaged over 30 s windows (* p &lt; 0.001). Shaded: the released responses; below: reprocessed responses and the slow band that the 240 s filter keeps but the 120 s filter removes (periods of about 2 to 4 min), with the change from the release in parentheses.</caption>'
            + head + ''.join(rows) + '</table></div>')


def cost():
    t = 0.0; n = 0
    for f in glob.glob(f'{ROOT}/results/logs/*_0[13].log'):
        s = open(f).read(); n += 1
        t += sum(float(x) for x in re.findall(r'fold \d total (\d+)s', s)) + sum(float(x) for x in re.findall(r'load (\d+)s', s))
    rp = []
    for f in glob.glob(f'{ROOT}/results/logs/UTS0?_reprocess.log'):
        rp += [float(x) for x in re.findall(r"\), ([\d.]+)\)$", open(f).read(), re.M)]
    return dict(gpu_h=t / 3600, runs=n, cpu_story_h=sum(rp) / 3600, n_story=len(rp))




# ---------------------------------------------------------------- figures with one message each
BLUE, DARK, LIGHT = '#2370cd', '#0e3d7e', '#6aabf1'


def lin_panel(title, series, xlo, xhi, xticks, xlab, ylo, yhi, yticks, yfmt, xfmt=str, shade=(), vlines=(), W=330, H=250, zero=0):
    """linear-x line panel. series: dict(name, color, dash, segs=[[(x, y, se, tip), ...], ...]) (segments are not joined).
    shade: [(x0, x1, label)]; vlines: [(x, label)]."""
    L, R, T, B = 44, 8, 22, 34
    X = lambda x: L + (x - xlo) / (xhi - xlo) * (W - L - R)
    Y = lambda y: H - B - (min(max(y, ylo), yhi) - ylo) / (yhi - ylo) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(title)}" style="font:10.5px system-ui,sans-serif">',
         f'<text x="{L}" y="13" fill="var(--text-1)" font-weight="600">{E(title)}</text>']
    for a, b, lab in shade:
        o.append(f'<rect x="{X(a):.1f}" y="{T}" width="{X(b) - X(a):.1f}" height="{H - B - T}" fill="var(--track)" opacity=".6"/>'
                 f'<text x="{(X(a) + X(b)) / 2:.1f}" y="{T + 12}" text-anchor="middle" fill="var(--text-3)" font-size="9.5">{E(lab)}</text>')
    for x in xticks:
        o.append(f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{X(x):.1f}" y="{H - B + 13}" text-anchor="middle" fill="var(--text-3)">{xfmt(x)}</text>')
    for y in yticks:
        o.append(f'<line x1="{L}" y1="{Y(y):.1f}" x2="{W - R}" y2="{Y(y):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 4}" y="{Y(y) + 3.5:.1f}" text-anchor="end" fill="var(--text-3)">{yfmt(y)}</text>')
    if zero is not None:
        o.append(f'<line x1="{L}" y1="{Y(zero):.1f}" x2="{W - R}" y2="{Y(zero):.1f}" stroke="var(--text-3)"/>')
    for x, lab in vlines:
        o.append(f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - B}" stroke="var(--text-1)" stroke-dasharray="3 3"/>'
                 f'<text x="{X(x) + 3:.1f}" y="{T + 24}" fill="var(--text-1)" font-size="9.5">{E(lab)}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle" fill="var(--text-2)">{E(xlab)}</text>')
    for sr in series:
        dash = f' stroke-dasharray="{sr["dash"]}"' if sr.get('dash') else ''
        if sr.get('tip'):  # whole line hoverable: title + highlight (css .hl in theme)
            o.append(f'<g class=hl><title>{E(sr["tip"])}</title>')
        for seg in sr['segs']:
            sdash = dash
            if isinstance(seg, dict):  # a segment with its own dash: dict(pts=[...], dash='4 3')
                sdash, seg = f' stroke-dasharray="{seg["dash"]}"', seg['pts']
            d = ' '.join(f'{"M" if i == 0 else "L"}{X(x):.1f},{Y(y):.1f}' for i, (x, y, *_r) in enumerate(seg))
            if sr.get('tip'):
                o.append(f'<path d="{d}" fill="none" stroke="transparent" stroke-width="9"/>')
            o.append(f'<path class=ln d="{d}" fill="none" stroke="{sr["color"]}" stroke-width="{sr.get("width", 2)}"{sdash}/>')
            for x, y, se, tip in seg:
                if se:
                    o.append(f'<line x1="{X(x):.1f}" y1="{Y(y - se):.1f}" x2="{X(x):.1f}" y2="{Y(y + se):.1f}" stroke="{sr["color"]}" stroke-width="1.2"/>')
                o.append(f'<g><title>{E(tip)}</title><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" fill="transparent"/>'
                         f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{sr.get("r", 3.2)}" fill="{sr["color"]}" stroke="var(--surface-1)" stroke-width="1.5"/></g>')
        if sr.get('tip'):
            o.append('</g>')
    o.append('</svg>')
    return ''.join(o)


def _ticks(m):
    step = next(st for st in [0.005, 0.01, 0.02, 0.05, 0.1] if m / st <= 5)
    hi = max(2 * step, np.ceil(m / step) * step)
    nd = 1 if step < 0.01 else 0
    return -step, hi, list(np.round(np.arange(-step, hi + 1e-9, step), 4)), (lambda y: f'{y * 100:+.{nd}f}' if y else '0')


def fig_pastfuture():
    """gain against the end of the 30 s target window, past (left) and future (right): 240 s filter vs linear detrend."""
    out = []
    spec = [('sg121', '240 s filter (re-created release)', r1.ORANGE), ('lin', 'linear detrend only', DARK)]
    data, mx = {}, 0
    for C in WIN:
        for r, *_ in spec:
            a = curve(f'qa_resid_feat16_{r}', C); f = curve(f'qa_resid_feat16_{r}_future', C)
            data[C, r] = (a, f); mx = max(mx, a.gain.max(), f.gain.max())
    lo, hi, yt, yf = _ticks(mx)
    for C in WIN:
        ser = []
        for r, name, col in spec:
            a, f = data[C, r]
            seg = lambda q, fut: [(-s, g, se, f'{name}, {WIN[C]} s of text, 30 s window ending {abs(s)} s {"ahead" if fut else "ago"}: {g * 100:+.2f} ± {se * 100:.2f} (p = {p:.4f})')
                                  for s, g, se, p in zip(q.sec, q.gain, q.se, q.p)]
            ser.append(dict(name=name, color=col, segs=[seg(a, False), seg(f, True)]))
        out.append(f'<div>{lin_panel(f"{WIN[C]} s of text", ser, -132, 132, [-120, -60, 0, 60, 120], "end of the target window (s from now)", lo, hi, yt, yf, xfmt=lambda x: f"{x:+d}" if x else "now", shade=[(0, 40, "not tested")], vlines=[(0, "")])}</div>')
    return ''.join(out), legend([(n, c, None) for _, n, c in spec])


def fig_feat():
    """per-fold vs held-out feature maps."""
    spec = [('vox10k', 'feat16', False, 2, '6 s chunk, raw brain, 12 s text'), ('qa', 'qa_feat16', True, 2, 'QA 30 s window, raw brain, 12 s text'),
            ('qa_resid', 'qa_resid_feat16', True, 4, 'QA 30 s window, residual brain, 24 s text')]
    out = []
    for a, b, long, C, title in spec:
        ser = []
        for t, name, col, dash in [(a, 'maps fit per fold (84 stories)', GRAY, '4 3'), (b, 'maps fit on 16 held-out stories', BLUE, None)]:
            q = curve(t, C, long)
            ser.append(dict(name=name, color=col, dash=dash, width=1.6 if dash else 2, pts=[(r.sec, r.gain, r.se, f'{name}: {r.sec} s back, {r.gain * 100:+.2f} ± {r.se * 100:.2f}') for r in q.itertuples()]))
        m = max(curve(a, C, long).gain.max(), curve(b, C, long).gain.max())
        lo, hi, yt, yf = _ticks(m)
        out.append(f'<div>{panel(title, ser, lo, hi, yt, yf, zero=0)}</div>')
    return ''.join(out), legend([('maps fit per fold on the training stories (84 stories)', GRAY, '4 3'), ('maps fit once on 16 held-out stories (decoders use the other 68)', BLUE, None)])


def fig_window():
    """match to the release against the filter window."""
    subs = [s for s in ['UTS01', 'UTS02', 'UTS03'] if os.path.exists(f'{ROOT}/results/{s}_window_scan.json')]
    J = {s: json.load(open(f'{ROOT}/results/{s}_window_scan.json')) for s in subs}
    ws = sorted(int(k) for k in J[subs[0]]['median_r'] if k != 'linear')
    cols = {'UTS01': LIGHT, 'UTS02': BLUE, 'UTS03': DARK}
    ser = [dict(name=s, color=cols[s], segs=[[((w - 1) * 2, J[s]['median_r'][str(w)], None, f'{s}: {(w - 1) * 2} s window ({w} TRs), median r {J[s]["median_r"][str(w)]:.3f}') for w in ws]]) for s in subs]
    lin = np.mean([J[s]['median_r']['linear'] for s in subs])
    allr = [J[s]['median_r'][str(w)] for s in subs for w in ws] + [lin]
    lo = np.floor(min(allr) * 50) / 50
    ser.append(dict(name='linear detrend', color=GRAY, dash='4 3', width=1.4, segs=[[(80, lin, None, f'linear detrend only, mean over subjects: r {lin:.3f}'), (480, lin, None, '')]]))
    best = {s: max(ws, key=lambda w: J[s]['median_r'][str(w)]) for s in subs}
    h = lin_panel('match of reprocessed to released responses', ser, 60, 500, [80, 120, 240, 360, 480], 'Savitzky-Golay window (s)', lo, 1.0,
                  list(np.round(np.arange(lo, 1.0001, 0.02), 3)), lambda y: f'{y:.2f}', vlines=[(120, 'paper: 120 s'), (240, 'best: 240 s')], W=520, H=260, zero=None)
    return h, legend([(s, cols[s], None) for s in subs] + [('linear detrend (no filter)', GRAY, '4 3')]), best, {s: J[s]['median_r'] for s in subs}


# ---------------------------------------------------------------- iteration: preprocessing without the leak
VARIANTS = [('sg121', '240 s filter (release)'), ('sg41', '80 s filter'), ('sg21', '40 s filter'),
            ('poly3', 'cubic trend per run'), ('lin', 'linear trend per run'), ('lingsr', 'linear trend + global signal')]


def _cell(tag, C, sec):
    q = tab(tag, True)
    q = q[(q.metric == 'ident') & (q.subj == 'all') & (q.brain == 'brain-mm') & (q.win_sec == 30) & (q.C == C) & (q.sec == sec)]
    return (float(q.gain.iloc[0]), float(q.se.iloc[0]), float(q.p.iloc[0])) if len(q) else (np.nan, np.nan, np.nan)


def iter_available():
    return [(v, n) for v, n in VARIANTS if os.path.exists(f'{ROOT}/results/long_gain_qa_resid_feat16_{v}.csv') and os.path.exists(f'{ROOT}/results/long_gain_qa_resid_feat16_{v}_future.csv')]


def fig_iter(Cs=(2, 4)):
    """dot plot: per preprocessing variant, gain for a past window ending 24 s ago, 50 s ago, and a future window ending 60 s ahead."""
    V = iter_available()
    marks = [('past, ending 12 s ago', 12, '', DARK, 'circle'), ('past, ending 40 s ago', 40, '', LIGHT, 'circle'),
             ('future, ending 40 s ahead', -40, '_future', r1.ORANGE, 'diamond'), ('future, ending 60 s ahead', -60, '_future', r1.ORANGE, 'open')]
    vals = {(v, C, k): _cell(f'qa_resid_feat16_{v}{suf}', C, sec) for v, _ in V for C in Cs for k, (_, sec, suf, *_r) in enumerate(marks)}
    mx = np.nanmax([g + se for g, se, _ in vals.values()]); mn = min(0, np.nanmin([g - se for g, se, _ in vals.values()]))
    step = next(st for st in [0.005, 0.01, 0.02, 0.05] if (mx - mn) / st <= 6)
    lo, hi = np.floor(mn / step) * step, np.ceil(mx / step) * step
    out = []
    for C in Cs:
        Wd, L, R, T, rowh = 470, 170, 12, 26, 40
        H = T + rowh * len(V) + 34
        X = lambda x: L + (x - lo) / (hi - lo) * (Wd - L - R)
        o = [f'<svg viewBox="0 0 {Wd} {H}" width="100%" role="img" aria-label="{WIN[C]} s of text" style="font:10.5px system-ui,sans-serif">',
             f'<text x="{L}" y="14" fill="var(--text-1)" font-weight="600">{WIN[C]} s of text</text>']
        for x in np.round(np.arange(lo, hi + 1e-9, step), 4):
            o.append(f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - 30}" stroke="{"var(--text-3)" if x == 0 else "var(--track)"}"/>'
                     f'<text x="{X(x):.1f}" y="{H - 17}" text-anchor="middle" fill="var(--text-3)">{x * 100:+.1f}</text>' if x else
                     f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - 30}" stroke="var(--text-3)"/><text x="{X(x):.1f}" y="{H - 17}" text-anchor="middle" fill="var(--text-3)">0</text>')
        o.append(f'<text x="{(L + Wd - R) / 2}" y="{H - 3}" text-anchor="middle" fill="var(--text-2)">gain in identification (x100) over mismatched brain + text</text>')
        for i, (v, name) in enumerate(V):
            y = T + rowh * i + rowh / 2
            if i % 2 == 0:
                o.append(f'<rect x="0" y="{y - rowh / 2:.1f}" width="{Wd}" height="{rowh}" fill="var(--track)" opacity=".35"/>')
            o.append(f'<text x="{L - 8}" y="{y + 3.5:.1f}" text-anchor="end" fill="var(--text-1)">{E(name)}</text>')
            for k, (lab, sec, suf, col, shape) in enumerate(marks):
                g, se, p = vals[v, C, k]
                if g != g:
                    continue
                yy = y + (k - 1.5) * 8
                tip = f'{name}, {WIN[C]} s of text, {lab}: {g * 100:+.2f} ± {se * 100:.2f} (p = {p:.4f})'
                mk = (f'<circle cx="{X(g):.1f}" cy="{yy:.1f}" r="4" fill="{col}" stroke="var(--surface-1)" stroke-width="1.2"/>' if shape == 'circle' else
                      f'<path d="M{X(g):.1f},{yy - 5:.1f} L{X(g) + 5:.1f},{yy:.1f} L{X(g):.1f},{yy + 5:.1f} L{X(g) - 5:.1f},{yy:.1f} Z" '
                      + (f'fill="{col}" stroke="var(--surface-1)" stroke-width="1.2"/>' if shape == 'diamond' else f'fill="var(--surface-1)" stroke="{col}" stroke-width="1.6"/>'))
                o.append(f'<line x1="{X(g - se):.1f}" y1="{yy:.1f}" x2="{X(g + se):.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.4"/>'
                         f'<g><title>{E(tip)}</title><circle cx="{X(g):.1f}" cy="{yy:.1f}" r="8" fill="transparent"/>{mk}</g>')
        o.append('</svg>')
        out.append(f'<div>{"".join(o)}</div>')
    leg = ('<div class=legend>' + ' '.join(
        f'<span><svg width="14" height="12">' + (f'<circle cx="7" cy="6" r="4" fill="{c}"/>' if sh == 'circle' else f'<path d="M7,1 L12,6 L7,11 L2,6 Z" fill="{c}"/>' if sh == 'diamond'
                                                 else f'<path d="M7,1.5 L11.5,6 L7,10.5 L2.5,6 Z" fill="none" stroke="{c}" stroke-width="1.5"/>') + f'</svg>{E(l)}</span>'
        for l, _, _, c, sh in marks) + '</div>')
    return ''.join(out), leg, vals


def tab_iter(key):
    V = iter_available()
    past, fut = [12, 24, 40, 60, 80], [-40, -60, -90]
    head = '<tr><th>text</th><th>responses</th>' + ''.join(f'<th>{s} s ago</th>' for s in past) + ''.join(f'<th>{-s} s ahead</th>' for s in fut) + '</tr>'
    rows = []
    for C in WIN:
        ref = {s: _cell('qa_resid_feat16_lin', C, s)[0] for s in past + fut}
        for v, name in V:
            cl = ' class=ref' if v == 'lin' else ''
            cells = ''.join(cell(*_cell(f'qa_resid_feat16_{v}', C, s)[::2], ref=None if v == 'lin' else ref[s]) for s in past)
            cells += ''.join(cell(*_cell(f'qa_resid_feat16_{v}_future', C, s)[::2], ref=None if v == 'lin' else ref[s]) for s in fut)
            rows.append(f'<tr{cl}><td>{WIN[C]} s</td><td>{E(name)}</td>{cells}</tr>')
        rows.append(f'<tr class=sep><td colspan={2 + len(past) + len(fut)}></td></tr>')
    return (f'<div class=wide><table id=tab-@T:{key}@><caption><b>Table @T:{key}@.</b> Gain in identification (x100) of residual brain + text over mismatched brain + text for QA answers averaged over 30 s windows ending in the past or the future, '
            f'for each drift removal applied to the same reprocessed runs (3 subjects, held-out feature maps; * p &lt; 0.001). Shaded: linear trend per run; in parentheses: the change from it.</caption>{head}{"".join(rows[:-1])}</table></div>')


def fig_multi(r='lin', Cs=(2, 4, 8)):
    """past and future gains of the 3-subject decoder against single subjects on the same stories and split."""
    spec = [(f'qa_resid_feat16_{r}_ms', 'ALL3', 'three subjects together', DARK), (f'qa_resid_feat16_{r}_ms1', 'all', 'one subject (3 decoders pooled)', LIGHT)]
    data, mx = {}, 0
    for C in Cs:
        for tag, subj, *_ in spec:
            a, f = curve(tag, C, subj=subj), curve(f'{tag}_future', C, subj=subj)
            data[C, tag] = (a, f); mx = max(mx, a.gain.max(), f.gain.max())
    lo, hi, yt, yf = _ticks(mx)
    out = []
    for C in Cs:
        ser = []
        for tag, subj, name, col in spec:
            a, f = data[C, tag]
            seg = lambda q, fut: [(-s, g, se, f'{name}, {WIN[C]} s of text, window ending {abs(s)} s {"ahead" if fut else "ago"}: {g * 100:+.2f} ± {se * 100:.2f} (p = {p:.4f})')
                                  for s, g, se, p in zip(q.sec, q.gain, q.se, q.p)]
            ser.append(dict(name=name, color=col, segs=[seg(a, False), seg(f, True)]))
        out.append(f'<div>{lin_panel(f"{WIN[C]} s of text", ser, -132, 132, [-120, -60, 0, 60, 120], "end of the target window (s from now)", lo, hi, yt, yf, xfmt=lambda x: f"{x:+d}" if x else "now", shade=[(0, 40, "not tested")], vlines=[(0, "")])}</div>')
    return ''.join(out), legend([(n, c, None) for _, _, n, c in spec])
