"""Tables and figures for the per-question analysis and the focused decoder on leak-free responses (report Sec. 3.5); used by src/report_01.py.

Inputs: results/UTS0?_qa_resid_feat16_lin_pq{,_future}_long.json.gz (03_long_decode.py --perq, all 40 QA targets),
results/perq_*.csv and perq_confirm_*.json (06_perq.py), results/long_gain_qa_resid_feat16_lin_q4q28*.csv (04_analyze_long.py).
"""
import glob, gzip, importlib, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
r1 = importlib.import_module('rep_chunks')
rk = importlib.import_module('rep_leak')
ROOT, E = r1.ROOT, r1.E
QUESTIONS = importlib.import_module('00_prep_qa').QUESTIONS
DARK, LIGHT, ORANGE = rk.DARK, rk.LIGHT, r1.ORANGE
TAG = 'qa_resid_feat16_lin_pq'
FOCUS = 'qa_resid_feat16_lin_q4q28'
SHORT = lambda q: q.replace('Does the text ', '').rstrip('?')
clip = lambda t, n=44: t if len(t) <= n else t[:n - 2].rsplit(' ', 1)[0].rstrip(',') + '...'


def per_question(C=2, W=30, past=(24, 60)):
    """per question: mean over stories of the per-story gain in r (brain + text minus mismatched brain + text), averaged over
    past windows ending past[0]..past[1] s ago and over all future windows (40-120 s ahead); SE over stories. Cached as csv."""
    fn = f'{ROOT}/results/perq_summary_{TAG}_C{C}_W{W}.csv'
    if os.path.exists(fn):
        return pd.read_csv(fn).rename(columns={'select': 'picked'})
    out = {}
    for kind, tag, sel in [('past', TAG, lambda d: (2 * d >= past[0]) & (2 * d <= past[1])), ('future', TAG + '_future', lambda d: d < 0)]:
        df = pd.concat([pd.DataFrame(json.load(gzip.open(f, 'rt'))) for f in sorted(glob.glob(f'{ROOT}/results/UTS0?_{tag}_long.json.gz'))])
        df = df[df.rq.notna() & (df.win == W // 2) & sel(df.delay)]
        a = df[df.model == f'brain+text{C}'].set_index(['subj', 'story', 'delay']).rq
        b = df[df.model == f'brainmm+text{C}'].set_index(['subj', 'story', 'delay']).rq
        k = a.index.intersection(b.index)
        D = pd.DataFrame(np.nan_to_num(np.stack(a[k].values) - np.stack(b[k].values)), index=k)
        S = D.groupby(level=['subj', 'story']).mean()  # per story, mean over the delays
        out[kind] = (S.mean(0).values, S.std(0).values / np.sqrt(len(S)))
    conf = json.load(open(f'{ROOT}/results/perq_confirm_{TAG}.json'))['select_freq']
    R = pd.DataFrame(dict(q=range(len(QUESTIONS)), question=QUESTIONS, past=out['past'][0], past_se=out['past'][1],
                          future=out['future'][0], future_se=out['future'][1], select=[conf.get(q, 0.0) for q in QUESTIONS]))
    R.to_csv(fn, index=False)
    return R.rename(columns={'select': 'picked'})


def fig_questions():
    """dot plot, one row per question sorted by the past gain: past (circle) and future (diamond) gain in r."""
    R = per_question().sort_values('past', ascending=False).reset_index(drop=True)
    Wd, L, Rr, T, rowh = 640, 290, 14, 30, 15
    H = T + rowh * len(R) + 34
    lo, hi = -0.01, max(0.03, np.ceil((R.past + R.past_se).max() * 200) / 200)
    X = lambda v: L + (min(max(v, lo), hi) - lo) / (hi - lo) * (Wd - L - Rr)
    o = [f'<svg viewBox="0 0 {Wd} {H}" width="100%" role="img" aria-label="per-question gain" style="font:10.5px system-ui,sans-serif">']
    for t in np.round(np.arange(lo, hi + 1e-9, 0.01), 3):
        o.append(f'<line x1="{X(t):.1f}" y1="{T - 6}" x2="{X(t):.1f}" y2="{H - 30}" stroke="{"var(--text-3)" if t == 0 else "var(--track)"}"/>'
                 f'<text x="{X(t):.1f}" y="{H - 17}" text-anchor="middle" fill="var(--text-3)">{t:+.2f}</text>'.replace('+0.00', '0'))
    o.append(f'<text x="{(L + Wd - Rr) / 2}" y="{H - 3}" text-anchor="middle" fill="var(--text-2)">gain in r per story (brain + text minus mismatched brain + text)</text>')
    for i, r in R.iterrows():
        y = T + rowh * i + rowh / 2
        bold = r.picked >= 0.5
        if i % 2 == 0:
            o.append(f'<rect x="0" y="{y - rowh / 2:.1f}" width="{Wd}" height="{rowh}" fill="var(--track)" opacity=".35"/>')
        o.append(f'<text x="{L - 8}" y="{y + 3.5:.1f}" text-anchor="end" fill="var(--text-{1 if bold else 2})"{" font-weight=" + chr(34) + "600" + chr(34) if bold else ""}>{E(clip(SHORT(r.question)))}</text>')
        for v, se, col, kind, dy in [(r.past, r.past_se, DARK, 'past windows ending 24-60 s ago', -2.5), (r.future, r.future_se, ORANGE, 'future windows ending 40-120 s ahead', 2.5)]:
            yy = y + dy
            tip = f'{SHORT(r.question)}: {kind}, {v:+.4f} ± {se:.4f}; selected in {r.picked * 100:.0f}% of split halves'
            o.append(f'<line x1="{X(v - se):.1f}" y1="{yy:.1f}" x2="{X(v + se):.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.2"/>')
            shape = (f'<circle cx="{X(v):.1f}" cy="{yy:.1f}" r="3.4" fill="{col}" stroke="var(--surface-1)" stroke-width="1.2"/>' if kind.startswith('past') else
                     f'<path d="M{X(v):.1f},{yy - 4:.1f} L{X(v) + 4:.1f},{yy:.1f} L{X(v):.1f},{yy + 4:.1f} L{X(v) - 4:.1f},{yy:.1f} Z" fill="{col}" stroke="var(--surface-1)" stroke-width="1"/>')
            o.append(f'<g><title>{E(tip)}</title><rect x="{X(v) - 7:.1f}" y="{yy - 5:.1f}" width="14" height="10" fill="transparent"/>{shape}</g>')
    o.append('</svg>')
    leg = ('<div class=legend><span><svg width="14" height="12"><circle cx="7" cy="6" r="4" fill="' + DARK + '"/></svg>past: 30 s windows ending 24-60 s ago (mean)</span>'
           '<span><svg width="14" height="12"><path d="M7,1 L12,6 L7,11 L2,6 Z" fill="' + ORANGE + '"/></svg>future: 30 s windows ending 40-120 s ahead (mean)</span>'
           '<span><b>bold</b>: picked in at least half of the split-half discoveries</span></div>')
    return ''.join(o), leg, R


def focus_curve(tag, q, C, W=30):
    P = pd.read_csv(f'{ROOT}/results/perq_{tag}.csv')
    return P[(P.q == q) & (P.C == C) & (P.win_sec == W)].sort_values('sec')


def fig_focus():
    """focused decoder (targets: questions 4 and 28 only): gain in r against the end of the 30 s window, past and future."""
    names = {0: 'physical action or movement', 1: 'something visual'}
    spec = [(2, '12 s of text', DARK), (4, '24 s of text', LIGHT)]
    data = {(q, C): (focus_curve(FOCUS, q, C), focus_curve(FOCUS + '_future', q, C)) for q in names for C, *_ in spec}
    mx = max(max(a.gain_r.max(), f.gain_r.max()) for a, f in data.values())
    mn = min(min((focus_curve(FOCUS + '_far', q, C).gain_r - focus_curve(FOCUS + '_far', q, C).se).min() for q in names for C, *_ in spec), 0)
    step = 0.02; hi = np.ceil(mx / step) * step; lo = min(-step, np.floor(mn / step) * step); yt = list(np.round(np.arange(lo, hi + 1e-9, step), 3))
    out = []
    for q, qn in names.items():
        ser = []
        for C, cn, col in spec:
            a, f = data[q, C]
            seg = lambda d, fut: [(-r.sec, r.gain_r, r.se, f'{qn}, {cn}: 30 s window ending {abs(r.sec)} s {"ahead" if fut else "ago"}, gain in r {r.gain_r:+.3f} ± {r.se:.3f} (FDR q = {r.q_fdr:.3f})')
                                  for r in d.itertuples()]
            far = focus_curve(FOCUS + '_far', q, C); far = far[far.sec >= 120]
            ser.append(dict(name=cn, color=col, segs=[seg(a, False), seg(f, True), dict(dash='4 3', pts=seg(far, False))]))
        out.append(f'<div>{rk.lin_panel(qn, ser, -252, 132, [-240, -180, -120, -60, 0, 60, 120], "end of the target window (s from now)", lo, hi, yt, lambda y: f"{y:+.2f}" if y else "0", xfmt=lambda x: f"{x:+d}" if x else "now", shade=[(0, 40, "not tested")], vlines=[(0, "")], W=440, H=260)}</div>')
    return ''.join(out), r1.legend([(cn, col, None) for _, cn, col in spec])


def tab_confirm(key):
    J = json.load(open(f'{ROOT}/results/perq_confirm_{TAG}.json'))
    S = pd.DataFrame(J['splits'])
    rows = ''.join(f'<tr><td>{int(r.split)}</td><td class=note>{E(", ".join(SHORT(QUESTIONS[q]) for q in r.selected)) or "none"}</td>'
                   f'<td>{"" if r.gain_heldout != r.gain_heldout else f"{r.gain_heldout:+.4f}"}</td><td>{"" if r.p_heldout != r.p_heldout else f"{r.p_heldout:.5f}"}</td></tr>'
                   for r in S.itertuples())
    return (f'<table id=tab-@T:{key}@ class=text><caption><b>Table @T:{key}@.</b> Split-half check of the question discovery on the 40-question decoder '
            f'(linear trend, 12-48 s of text, 30 s windows ending 24-120 s ago): in each of {len(S)} random halves of the 252 subject-stories, questions and delays '
            f'are picked at FDR &lt; 0.05 on one half and their mean gain in r is tested on the other half (one-sided sign flip).</caption>'
            f'<tr><th>split</th><th>questions picked on half A</th><th>gain in r on half B</th><th>p on half B</th></tr>{rows}</table>')


def tab_focus(key):
    rows = []
    for tag, lab in [(FOCUS, 'past, fold shuffle 0'), (FOCUS + '_seed1', 'past, fold shuffle 1'), (FOCUS + '_future', 'future (control)')]:
        G = pd.read_csv(f'{ROOT}/results/long_gain_{tag}.csv')
        G = G[(G.metric == 'ident') & (G.subj == 'all') & (G.brain == 'brain-mm')]
        for (W, C), g in G.groupby(['win_sec', 'C']):
            g = g.sort_values('sec', key=lambda s: s.abs())
            rows.append((lab, W, C, g))
    secs = sorted({abs(s) for *_, g in rows for s in g.sec})
    h = '<tr><th>targets</th><th>window</th><th>text</th>' + ''.join(f'<th>{s} s</th>' for s in secs) + '</tr>'
    for lab, W, C, g in rows:
        m = {abs(s): (v, p) for s, v, p in zip(g.sec, g.gain, g.p)}
        h += f'<tr><td class=note>{lab}</td><td>{W} s</td><td>{r1.WIN[C]} s</td>' + ''.join(rk.cell(*m[s]) if s in m else '<td></td>' for s in secs) + '</tr>'
    return (f'<table id=tab-@T:{key}@><caption><b>Table @T:{key}@.</b> Focused decoder (targets: the answers to "physical action or movement" and '
            f'"something visual" only), gain in identification (x100) of residual brain + text over mismatched brain + text, by the end of the target window '
            f'(s ago, or s ahead for the future rows); 3 subjects pooled; * p &lt; 0.001.</caption>{h}</table>')


def top_questions(n=6, C=2, past=(24, 60)):
    """the n questions with the largest past gain in r over 30 s windows ending past[0]..past[1] s ago (12 s of text, linear trend)."""
    return list(per_question(C=C, past=past).sort_values('past', ascending=False).q[:n])


def fig_pf_questions(n=6):
    """per-question curves for Fig. pf (linear trend only): gain in r against the end of the 30 s window, past and future,
    for the n questions with the largest gain over windows ending 24-60 s ago; mean over all 40 questions as reference."""
    P = pd.read_csv(f'{ROOT}/results/perq_{TAG}.csv'); F = pd.read_csv(f'{ROOT}/results/perq_{TAG}_future.csv')
    FAR = pd.read_csv(f'{ROOT}/results/perq_{TAG}_far.csv')  # windows ending 120-240 s ago, "now" from row 130 (dashed)
    P, F, FAR = P[P.win_sec == 30], F[F.win_sec == 30], FAR[(FAR.win_sec == 30) & (FAR.sec >= 120)]
    tops = top_questions(n)
    cols = ['#257de0', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2'][:n]  # dataviz palette slots 1, 3-7 (orange, slot 2, marks the 240 s filter in this figure)
    hi = np.ceil(max(P[P.q.isin(tops)].gain_r.max(), F[F.q.isin(tops)].gain_r.max()) / 0.01) * 0.01
    yt = list(np.round(np.arange(-0.01, hi + 1e-9, 0.01), 3))
    out = []
    for C in r1.WIN:
        ser = []
        mp, mf, mfar = (D[D.C == C].groupby('sec').gain_r.mean() for D in (P, F, FAR))
        ser.append(dict(name='mean of all 40', color=r1.GRAY, dash='4 3', width=1.4, r=2.2, tip='mean of all 40 questions',
                        segs=[[(-s, v, None, f'mean of all 40 questions, {r1.WIN[C]} s of text, window ending {abs(s)} s {"ahead" if f else "ago"}: {v:+.3f}') for s, v in m.items()]
                              for m, f in ((mp, False), (mf, True))] + [dict(dash='2 3', pts=[(-s, v, None, f'mean of all 40 questions, {r1.WIN[C]} s of text, window ending {s} s ago (later start): {v:+.3f}') for s, v in mfar.items()])]))
        for q, col in zip(tops, cols):
            qn = SHORT(QUESTIONS[q])
            seg = lambda D, fut: [(-r.sec, r.gain_r, None, f'{qn} | {r1.WIN[C]} s of text, window ending {abs(r.sec)} s {"ahead" if fut else "ago"}: {r.gain_r:+.3f} \u00b1 {r.se:.3f} (FDR q = {r.q_fdr:.3f})')
                                  for r in D[(D.C == C) & (D.q == q)].sort_values('sec').itertuples()]
            ser.append(dict(name=qn, color=col, width=1.6, r=2.6, tip=f'Does the text {qn}?', segs=[seg(P, False), seg(F, True), dict(dash='4 3', pts=seg(FAR, False))]))
        out.append(f'<div>{rk.lin_panel(f"per question, {r1.WIN[C]} s of text", ser, -252, 132, [-240, -180, -120, -60, 0, 60, 120], "end of the target window (s from now)", -0.01, hi, yt, lambda y: f"{y:+.2f}" if y else "0", xfmt=lambda x: f"{x:+d}" if x else "now", shade=[(0, 40, "not tested")], vlines=[(0, "")])}</div>')
    leg = r1.legend([(clip(SHORT(QUESTIONS[q]), 34), c, None) for q, c in zip(tops, cols)] + [('mean of all 40 questions', r1.GRAY, '4 3')])
    return ''.join(out), leg, tops


def tab_pf_questions(key, tops):
    """table view of the bottom row of Fig. pf: gain in r per question, 12/24/48 s of text, past and future 30 s windows."""
    P = pd.read_csv(f'{ROOT}/results/perq_{TAG}.csv'); F = pd.read_csv(f'{ROOT}/results/perq_{TAG}_future.csv')
    FAR = pd.read_csv(f'{ROOT}/results/perq_{TAG}_far.csv'); FAR = FAR[FAR.sec > 120]
    D = pd.concat([P, F, FAR]); D = D[(D.win_sec == 30) & D.q.isin(tops)]
    secs = sorted(D.sec.unique(), key=lambda s: (s < 0, abs(s)))
    h = '<tr><th>question</th><th>text</th>' + ''.join(f'<th>{abs(s)} s {"ahead" if s < 0 else "ago"}</th>' for s in secs) + '</tr>'
    for q in tops:
        for C in r1.WIN:
            m = {r.sec: (r.gain_r, r.q_fdr) for r in D[(D.q == q) & (D.C == C)].itertuples()}
            h += (f'<tr><td class=note>{E(SHORT(QUESTIONS[q]))}</td><td>{r1.WIN[C]} s</td>'
                  + ''.join(f'<td>{m[s][0]:+.3f}{"*" if m[s][1] < 0.05 else ""}</td>' if s in m else '<td></td>' for s in secs) + '</tr>')
    return (f'<table id=tab-@T:{key}@><caption><b>Table @T:{key}@.</b> Values of the per-question curves: gain in r of residual brain + text over '
            f'mismatched brain + text for each question\'s answers averaged over a 30 s window ending the given time before or after now; linear trend per run, '
            f'3 subjects pooled; * FDR q &lt; 0.05 over questions and delays (per run). Windows ending 150-240 s ago come from a separate run whose "now" starts at row 130 '
            f'instead of 90 (<code>src/run_far.sh</code>).</caption>{h}</table>')
