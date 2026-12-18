"""Render the single project report reports/01_delayed_decoding.html, then rebuild reports/index.html.

One Results subsection per change to the experiment: 6 s chunk targets (src/01_delay_decode.py), long-window QA / embedding
targets (src/03_long_decode.py), residual brain features, story-randomization checks, feature maps fit on held-out stories,
a simulated memoryless brain through the release's drift filter, raw BOLD reprocessed with and without that filter
(src/05_reprocess_raw.py), and decoding of future content. Tables and figures come from src/rep_chunks.py, src/rep_long.py
and src/rep_leak.py and are numbered here in order of appearance.
  .venv/bin/python -I src/report_01.py
"""
import json
import importlib, os, re, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
rc = importlib.import_module('rep_chunks')
rl = importlib.import_module('rep_long')
rk = importlib.import_module('rep_leak')
rm = importlib.import_module('rep_methods')
ROOT, E, WIN, COL, GRAY, ORANGE, panel, legend = rc.ROOT, rc.E, rc.WIN, rc.COL, rc.GRAY, rc.ORANGE, rc.panel, rc.legend
OUT = f'{ROOT}/reports/01_delayed_decoding.html'
BL = '#0e3d7e'


def relabel(h, old, key, caption=None):
    """give a helper's table (id=tab-<old>) the placeholder number @T:key@; optionally insert a caption."""
    h = h.replace(f'id=tab-{old}>', f'id=tab-@T:{key}@>').replace(f'<b>Table {old}.</b>', f'<b>Table @T:{key}@.</b>')
    if caption:
        h = h.replace(f'id=tab-@T:{key}@>', f'id=tab-@T:{key}@><caption><b>Table @T:{key}@.</b> {caption}</caption>', 1)
    return h


def renumber(h):
    """replace @T:key@ / @F:key@ by numbers in order of first appearance as an element id."""
    for kind, pre in [('T', 'tab'), ('F', 'fig')]:
        order = []
        for k in re.findall(rf'id={pre}-@{kind}:(\w+)@', h):
            if k not in order:
                order.append(k)
        for i, k in enumerate(order, 1):
            h = h.replace(f'@{kind}:{k}@', str(i))
        left = re.findall(rf'@{kind}:\w+@', h)
        assert not left, f'unresolved references {set(left)}'
    return h


def T(key, text=None):
    return f'<a href="#tab-@T:{key}@">{text or "Table @T:" + key + "@"}</a>'


def F(key):
    return f'<a href="#fig-@F:{key}@">Fig. @F:{key}@</a>'


def S(n):
    return f'<a href="#sec-{n.replace(".", "-")}">Sec. {n}</a>'


def nice_lims(m):
    step = next(st for st in [0.005, 0.01, 0.02, 0.05, 0.1] if m / st <= 5)
    return -step, max(2 * step, np.ceil(m / step) * step), step


def leak_fig(spec, lim_fn=nice_lims):
    lims = {C: lim_fn(max(rk.curve(t, C).gain.max() for t, *_ in spec)) for C in WIN}
    return rk.fig(spec, lambda C: f'{WIN[C]} s of text', lims), legend([(n, c, d) for _, n, c, d in spec])


def future_table(key):
    fq = {}
    for r in ['sg121', 'lin']:
        q = rk.tab(f'qa_resid_feat16_{r}_future', True)
        fq[r] = q[(q.metric == 'ident') & (q.subj == 'all') & (q.brain == 'brain-mm')]
    secs = sorted(fq['lin'].sec.unique(), reverse=True)  # negative = window ends in the future
    cellf = lambda r, C, s: rk.cell(*[float(fq[r][(fq[r].C == C) & (fq[r].sec == s)][c].iloc[0]) for c in ('gain', 'p')])
    rows = ''.join(f'<tr><td>{WIN[C]} s</td>' + ''.join(cellf(r, C, s) for r in ['sg121', 'lin'] for s in secs) + '</tr>' for C in WIN)
    hd = ''.join(f'<th>{-s} s ahead</th>' for s in secs)
    h = (f'<div class=wide><table id=tab-@T:{key}@><caption><b>Table @T:{key}@.</b> Gain in identification (x100) of residual brain + text over mismatched brain + text for QA answers averaged over 30 s windows '
         f'ending 40 to 120 s <i>after</i> now (held-out feature maps, reprocessed responses, 3 subjects; * p &lt; 0.001). Nothing heard so far predicts these windows beyond the text, so a gain means later BOLD is mixed into the current features.</caption>'
         f'<tr><th rowspan=2>text</th><th colspan={len(secs)}>240 s filter (re-created release)</th><th colspan={len(secs)}>linear detrend only</th></tr><tr>{hd}{hd}</tr>{rows}</table></div>')
    stat = {r: dict(max=float(fq[r].gain.max()), nsig=int(((fq[r].p < 1e-3) & (fq[r].gain > 0)).sum()), n=len(fq[r])) for r in fq}
    return h, stat


def render():
    tz = subprocess.run(['date', '+%Y-%m-%d %H:%M'], capture_output=True, text=True, env={**os.environ, 'TZ': 'America/New_York'}).stdout.strip()
    # ------------------------------------------------ 6 s chunk targets (released responses)
    res, gt = rc.load()
    vC = lambda t, C, s, col='gain': rc.G(gt, t, C, s, col)
    bo = res['vox10k'][res['vox10k'].model == 'brain'].groupby('sec').ident.mean()
    t2 = res['vox10k'][res['vox10k'].model == 'text2'].groupby('sec').ident.mean()
    nst = res['vox10k'].groupby('subj').story.nunique().sum()
    figs_abs = ''.join(f'<div>{rc.fig_abs(res, t)}</div>' for t in ['vox10k', 'textwin', 'gist'])
    figs_gain = ''.join(f'<div>{rc.fig_gain(gt, t, lo, hi, st)}</div>' for t, lo, hi, st in
                        [('vox10k', -0.01, 0.026, 0.005), ('textwin', -0.01, 0.026, 0.005), ('gist', -0.01, 0.031, 0.005)])
    leg_abs = legend([(f'text only, {WIN[C]} s window', COL[C], '4 3') for C in WIN] + [(f'brain + text, {WIN[C]} s', COL[C], None) for C in WIN] + [('brain only', ORANGE, None)])
    leg_gain = legend([(f'gain over {WIN[C]} s text', COL[C], None) for C in WIN] + [('control: time-shifted brain, 48 s text', GRAY, '3 2')])
    tab_chunk = relabel(rc.tab_main(gt), 2, 'chunk', 'Identification (x100, chance 50) of text only, with the gain of brain + text over it in parentheses (blue up, red down; * p &lt; 0.001, one-sided sign-flip over 252 stories). Shaded rows: brain only. "in window": the target overlaps the text window, where text is near 100. Released responses.')
    tab_chunksubj = relabel(rc.tab_subj(gt), 3, 'chunksubj', f'Gain in identification (x100) of brain + text over text, per subject (84 stories each) and pooled; * p &lt; 0.001. Experiments as in {T("chunk")}.')
    tab_v1 = relabel(rc.tab_v1(gt), 4, 'v1', 'Gain in identification (x100) of brain + text over text for two brain feature sets (6 s target, chunk-text baseline, 252 stories). Shaded: the features used everywhere else.')
    bo_v1 = res['v1'][res['v1'].model == 'brain'].groupby('sec').ident.mean()[0]
    # ------------------------------------------------ long-window targets
    G = rl.load()
    vL = lambda t, W, C, s, col='gain': rl.g(G, t, W, C, s, col)
    best = lambda t, W: G[t][(G[t].metric == 'ident') & (G[t].subj == 'all') & (G[t].brain == 'brain-mm') & (G[t].win_sec == W)].sort_values('gain').iloc[-1]
    bq30, bq60 = best('qa', 30), best('qa', 60)
    be = max(best('emb', 30), best('emb', 60), key=lambda r: r.gain)
    nul = G['qa'][(G['qa'].subj == 'all') & (G['qa'].brain == 'brainmm')]
    ni, nr = nul[nul.metric == 'ident'], nul[nul.metric == 'r2']
    nnall = pd.concat([G[t][(G[t].subj == 'all') & (G[t].brain == 'brainshift-mm') & (G[t].metric == 'ident')] for t in ['qa', 'qa_resid', 'emb', 'emb_resid']])
    nnfrac = [float((G[t][(G[t].subj == 'all') & (G[t].brain == 'brainshift-mm') & (G[t].metric == 'ident')].p < 0.05).mean()) for t in ['qa', 'qa_resid', 'emb', 'emb_resid']]
    figs_qa = ''.join(f'<div>{rl.fig_gain(G, "qa", W, -0.01, 0.041, 0.01)}</div>' for W in [6, 30, 60])
    figs_qar = ''.join(f'<div>{rl.fig_gain(G, "qa_resid", W, -0.01, 0.041, 0.01, Cs=(4, 8))}</div>' for W in [6, 30, 60])
    leg_qa = legend([(f'brain + text over mismatched brain + text, {WIN[C]} s of text', COL[C], None) for C in WIN] + [('null: mismatched brain + 24 s text over text alone', GRAY, '3 2')])
    leg_qar = legend([(f'brain + text over mismatched brain + text, {WIN[C]} s of text', COL[C], None) for C in (4, 8)] + [('null: mismatched brain + 24 s text over text alone', GRAY, '3 2')])

    def rd(t):  # mean change from residualizing, 24 and 48 s text windows, targets outside the window
        a, b = [G[x][(G[x].metric == 'ident') & (G[x].subj == 'all') & (G[x].brain == 'brain-mm') & (G[x].C >= 4)].reset_index(drop=True) for x in (t, f'{t}_resid')]
        m = (a.both < 0.97) & (a.sec >= 18)
        return float((b.gain - a.gain)[m].mean()), float(((b.gain - a.gain)[m] > 0).mean())
    resid_d = {t: rd(t) for t in ['qa', 'emb']}
    tab_long = relabel(rl.tab_main(G), 2, 'long').replace('(<a href="#sec-2">Sec. 2</a>)', f'({S("3.5.3")})')
    tab_longsubj = relabel(rl.tab_subj(G), 5, 'longsubj')
    tab_calib = relabel(rl.tab_calib(G), 3, 'calib')
    tseed, cors = rl.tab_seed(G)
    tab_seed = relabel(tseed, 4, 'seed')
    tab_iter1 = relabel(rl.tab_iter1(), 6, 'iter1').replace('Report 01 rechecked', 'The 6 s chunk decoders rechecked')
    # ------------------------------------------------ leakage checks
    gv = rk.gv
    tab_feat = relabel(rk.tab_feat(), 2, 'feat').replace('(reports 01-02)', f'({S("3.5.1")}-{S("3.5.3")})')
    tab_sim = relabel(rk.tab_sim_chunk(), 3, 'sim')
    tab_valid = relabel(rk.tab_valid(), 4, 'valid')
    tab_window = relabel(rk.tab_window(), 5, 'window')
    tab_unf = relabel(rk.tab_unf(), 6, 'unf')
    tab_fut, fs = future_table('future')
    fig_feat, leg_feat = rk.fig_feat()
    fig_pf, leg_pf = rk.fig_pastfuture()
    fig_win, leg_win, win_best, win_r = rk.fig_window()
    fig_it, leg_it, itv = rk.fig_iter()
    tab_it = rk.tab_iter('iter')
    fig_ms, leg_ms = rk.fig_multi()
    rmem = importlib.import_module('rep_memory')
    fig_pfq, leg_pfq, pf_tops = rmem.fig_pf_questions()
    tab_pfq = rmem.tab_pf_questions('pfq', pf_tops)
    _P = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq.csv'); _F = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq_future.csv')
    _P, _F = _P[(_P.win_sec == 30) & _P.q.isin(pf_tops)], _F[(_F.win_sec == 30) & _F.q.isin(pf_tops)]
    pfq_top2 = _P[(_P.C == 2) & (_P.sec == 40) & _P.q.isin(pf_tops[:2])].gain_r
    pfq_mean40 = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq.csv').query('win_sec == 30 and C == 2 and sec == 40').gain_r.mean()
    pfq_fut, pfq_futsig = _F.gain_r.max(), int((_F.q_fdr < 0.05).sum())
    _FAR = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq_far.csv')
    far_sig = _FAR[_FAR.q_fdr < 0.05]; far_top = _FAR[_FAR.q.isin(pf_tops[:2]) & (_FAR.sec >= 150)]
    _FF = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_q4q28_far.csv'); ffar = _FF[_FF.sec >= 120]
    fig_q, leg_q, perq = rmem.fig_questions()
    fig_fo, leg_fo = rmem.fig_focus()
    tab_cf, tab_fo = rmem.tab_confirm('confirm'), rmem.tab_focus('focus')
    cj = pd.DataFrame(json.load(open(f'{ROOT}/results/perq_confirm_qa_resid_feat16_lin_pq.json'))['splits'])
    cf_n, cf_ok, cf_maxp = int(cj.gain_heldout.notna().sum()), int((cj.p_heldout < 1e-3).sum()), cj.p_heldout.max()
    pq = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq.csv'); pqf = pd.read_csv(f'{ROOT}/results/perq_qa_resid_feat16_lin_pq_future.csv')
    fa = rmem.focus_curve(rmem.FOCUS, 0, 2); fv = rmem.focus_curve(rmem.FOCUS, 1, 2)
    fa40, fv40 = fa[fa.sec == 40].iloc[0], fv[fv.sec == 40].iloc[0]
    ffut = pd.read_csv(f'{ROOT}/results/perq_{rmem.FOCUS}_future.csv')
    fid = lambda t, C, sec, col='gain', W=30: rk.gv(t, C, sec, col, W=W)
    ce = lambda t, C, sec, subj='all': rk._cell(t, C, sec) if subj == 'all' else (rk.gv(t, C, sec, subj=subj), rk.gv(t, C, sec, 'se', subj=subj), rk.gv(t, C, sec, 'p', subj=subj))
    spec_sim = [('qa', 'real brain (released responses)', ORANGE, None), ('qa_sim_evoked_sg121', 'evoked, 240 s filter, no noise', BL, None),
                ('qa_sim_evoked_sg121_noise', 'evoked, 240 s filter, + noise', '#6aabf1', None)]
    fig_sim, leg_sim = leak_fig(spec_sim)
    cells = [(2, 12), (2, 24), (2, 40), (4, 24), (4, 40)]
    ratio = float(np.mean([gv('qa_resid_feat16_lin', C, s) for C, s in cells]) / np.mean([gv('qa_resid_feat16_sg121', C, s) for C, s in cells]))
    lin = rk.tab('qa_resid_feat16_lin', True)
    lin = lin[(lin.metric == 'ident') & (lin.subj == 'all') & (lin.brain == 'brain-mm') & (lin.win_sec == 30)]
    lin_last = int(lin[(lin.p < 1e-3) & (lin.gain > 0)].sec.max())
    linc = rk.tab('feat16_lin', False); linc = linc[(linc.metric == 'ident') & (linc.subj == 'all') & (linc.brain == 'brain-shift')]
    # ------------------------------------------------ cost
    c1, c2, c3 = rc.cost(res), rl.cost(), rk.cost()
    g1 = c1['gpu'].get('UTS01_textwin', {})
    return renumber(f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>01. Delayed brain decoding</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note{{color:var(--text-3);font-size:.72rem}} .legend{{font-size:.75rem;color:var(--text-2);display:flex;flex-wrap:wrap;gap:.2rem 1rem;margin:.2rem 0 .3rem}}
.legend span{{display:inline-flex;align-items:center;gap:.3rem}} td .dd:only-child{{font-size:.8rem}} table.text td,table.text th{{text-align:left}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01. Decoding past story content from the current fMRI response, against a text-only baseline</h1>
<p class=box><b>Summary.</b> On the Huth/LeBel story-listening fMRI data (3 subjects, 84 stories each), we decode content heard 0 to 120 s ago from the brain response now plus the current text,
and test the gain over the same model given a time-shifted or another story's brain. On the released responses the brain seems to add past content for 1 to 1.5 min:
+{vC('vox10k', 4, 60) * 100:.2f} identification points (chance 50) for a 6 s chunk heard 60 s ago over 24 s of text, up to +{bq60.gain * 100:.1f} for 40 LLM yes/no answers averaged over a 60 s window,
and about twice as much after regressing the text-evoked response out of the brain. Leakage checks show that most of this comes from preprocessing, not memory. The released responses were high-passed with a
two-sided Savitzky-Golay filter spanning 240 s (reconstructed here from raw BOLD, median voxel r 0.95 with the release), which mixes BOLD evoked by past and future text into every time point.
On the same raw data with a linear detrend instead, the gains fall to about {ratio:.0%} of their size and none is significant beyond {lin_last} s, and the filtered data even "decode" content 40 to 120 s in the future
(up to +{fs['sg121']['max'] * 100:.2f} points, {fs['sg121']['nsig']} of {fs['sg121']['n']} tests at p &lt; 0.001; linear detrend: +{fs['lin']['max'] * 100:.2f}, {fs['lin']['nsig']} of {fs['lin']['n']}).
PCA and voxel selection do not leak: fitting them on 16 held-out stories keeps the gains. What survives is about 1 point for 30 s windows ending 12 to 24 s ago, beyond 12 s of text. A next iteration on preprocessing without the leak (shorter filters, a cubic trend, global-signal removal, three subjects at once) did not raise it: every change that raised the past gains also raised the future gains. Scoring each question separately did find a clean signal: two questions (physical action, visual description) carry most of it, and a decoder trained on them alone adds content from up to 60 s ago over 12 s of text (+{fa40.gain_r:.3f} and +{fv40.gain_r:.3f} in r for windows ending 40 s ago), with no gain for future content and a selection that replicates on held-out halves of the stories (every split that picked questions, {cf_ok} of {len(cj)}, gave p &lt; 0.001 on the other half). Generated {tz} ET.</p>
<ul class=lead>
<li><b>Goal</b>: test whether the current brain response holds information about earlier story content that the current text does not already predict (stories are autocorrelated, so a text-only baseline is required).</li>
<li><b>Data</b>: <a href="https://openneuro.org/datasets/ds003020">OpenNeuro ds003020</a> (<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10447563/">LeBel et al. 2023</a>), UTS01-03, 84 stories each, TR 2 s: released responses, and raw BOLD reprocessed here.</li>
<li><b>Setup</b>: ridge decoders from text only and brain + text, 5-fold cross-validation over stories; targets are <a href="https://huggingface.co/sentence-transformers/all-mpnet-base-v2">all-mpnet-base-v2</a> embeddings of past chunks or windows, or window means of 40 yes/no answers from <a href="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct">Qwen2.5-3B-Instruct</a> (<a href="https://arxiv.org/abs/2405.16714">QA-Emb</a> style).</li>
<li><b>Evaluation</b>: identification (percentile rank of the true target among the story's other targets, x100, chance 50); per-story paired gain of brain + text over a null brain + text (time-shifted or another story's brain), sign-flip test over stories.</li>
<li><b>Layout</b>: raw BOLD reprocessing and the release's filter ({S("3.1")}); linear detrend with past and future targets ({S("3.2")}); preprocessing without the leak ({S("3.3")}); per-question scoring and a decoder for the two questions that carry the signal ({S("3.4")}); all results on the released responses, one subsection per change (6 s chunks, long windows, residual brain, randomization nulls, held-out maps, filter simulation), collapsed at the end ({S("3.5")}). Most tables are collapsed under the figures.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>Decoders of fMRI during story listening (e.g. <a href="https://www.biorxiv.org/content/10.1101/2022.09.29.509744v1.full.pdf">Tang et al.</a>) recover what a listener hears now.
We ask whether the response now also carries what was heard tens of seconds to minutes earlier. Because stories are autocorrelated, the current text alone already predicts
earlier text, so the brain has to add information beyond a text baseline. A literature search (<code>notes/00_prior_session.md</code>) found no published test of this. The closest work decodes the previous 1 to 2 images in NSD
(<a href="https://arxiv.org/html/2409.20428v1">Xia et al. 2024</a>) without a stimulus-only baseline; MEG/EEG work shows past items stay decodable for hundreds of ms (<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC8387111">King &amp; Wyart 2021</a>,
<a href="https://www.nature.com/articles/s41467-022-34326-1.pdf">Gwilliams et al. 2022</a>); the same confound run forward in time explains much of the apparent pre-onset prediction signal
(<a href="https://arxiv.org/html/2412.19622v2">Reassessing prediction in the brain</a>); and higher-order cortex integrates context over minutes (<a href="https://www.nature.com/articles/s41467-025-56162-9">Tikochinski et al. 2025</a>).
<a href="https://arxiv.org/abs/2405.16714">QA-Emb</a> (Benara et al. 2024) builds interpretable features by asking an LLM yes/no questions about the text; averaged over past windows they serve here as slow decoding targets.
The released responses were detrended with a Savitzky-Golay filter and z-scored per story (<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10447563/">LeBel et al. 2023</a>, Methods); a filter that fits a local polynomial to the BOLD
around each time point puts BOLD from the whole window into the current sample, which is the main concern of {S("3.1")}, {S("3.2")} and {S("3.5.6")}.</p>

<h2 id=sec-2>2. Experiment design</h2>
<p>Response row i of a story corresponds to audio [2i+10, 2i+12) s (the <a href="https://github.com/HuthLab/deep-fMRI-dataset">HuthLab/deep-fMRI-dataset</a> convention). Each row r gets E(r), the mpnet embedding of the words in rows [r-2, r]
(a 6 s chunk), reduced to 256 PCs, and Q(r), the 40 QA answers for that chunk. "Now" is row t; all delays of one experiment use the same rows t. How the responses were preprocessed, and why, is explained in <a href="00_preprocessing_basics.html">report 00</a>.</p>
<figure id=fig-@F:methods@><div class=sub>Schematic, drawn to scale in time for panel B (1 row = 2 s); the example uses 24 s of text, a 6 s chunk target 60 s back and a 30 s window target ending 24 s back.</div>
{rm.methods_svg()}
<figcaption><b>Fig. @F:methods@.</b> Methods at a glance. (A) Each story is a separate fMRI run within one of 15 to 16 scanning sessions; all preprocessing is per run, and every input, target and "past" comes from inside one story ("now" is at least 120 to 180 s into it; 40 s for the future targets). (B) For each "now" row t the decoders get the text of the last C chunks and the BOLD 2 to 8 s later, and predict the content of a past (or future) chunk or window; the orange span is the part of the run that the released drift filter mixes into each brain row. (C) Pipeline from responses to the metric; the brain + text model is always compared with the same model given a null brain.</figcaption></figure>
<ul>
<li><b>Metric</b>: identification ranks the true target among all targets of the same story at that delay by correlation with the prediction, excluding candidates that overlap it (&plusmn;2 rows for chunks, W + 2 rows for windows); percentile x100, chance 50, averaged per story.</li>
<li><b>Statistics</b>: per-story gain of brain + text over text alone ({S("3.5.1")}) or over a null brain + text (from {S("3.5.2")} on); mean &plusmn; SE over stories; one-sided sign-flip test (20,000 flips); * marks p &lt; 0.001.</li>
</ul>
<details class="more"><summary>{T("design", "Table @T:design@")}: every decoder part and where each change enters</summary>
<table id=tab-@T:design@ class=text><caption><b>Table @T:design@.</b> Decoder parts and where each change enters. Delays: 0 to 120 s.</caption>
<tr><th>part</th><th>definition</th><th>section</th></tr>
<tr class=sep><td colspan=3>base decoder (<code>src/01_delay_decode.py</code>)</td></tr>
<tr><td>text baseline</td><td>E of the C most recent chunks ending at row t+3, rows [t-3C+4, t+3]: 12, 24 or 48 s for C = 2, 4, 8; "stronger text" adds one embedding of the whole window as a single string</td><td>{S("3.5.1")}</td></tr>
<tr><td>brain</td><td>BOLD rows t+1 to t+4 (2 to 8 s lags); top 10,000 voxels by text-encoding correlation on held-out training stories, then PCA to 1,024 per lag, all fit per fold on training stories</td><td>{S("3.5.1")}</td></tr>
<tr><td>targets</td><td>E(t-d) (6 s chunk) or the mean of E over 5 chunks (30 s gist); t &ge; 60 rows</td><td>{S("3.5.1")}</td></tr>
<tr><td>ridge</td><td>text only, brain only, brain + text; blocks z-scored and scaled to unit variance, brain block weight in 1/16 to 4, 22 &alpha; values, chosen per delay on 20% of the training stories</td><td>all</td></tr>
<tr class=sep><td colspan=3>changes</td></tr>
<tr><td>long-window targets</td><td>mean of Q or E over rows [t-d-W+1, t-d], W = 6, 30, 60 s; text baseline = E and Q of the current chunks; t &ge; 90 rows (<code>src/03_long_decode.py</code>)</td><td>{S("3.5.2")}</td></tr>
<tr><td>residual brain</td><td>before PCA, subtract the response predicted from the text 2 to 8 s before each BOLD row (ridge fit on training stories); it uses text from rows t-5 to t+3, so it is reported for the 24 and 48 s windows only (and for 12 s in {S("3.2")}, where it is a within-experiment comparison)</td><td>{S("3.5.3")}</td></tr>
<tr><td>nulls</td><td><i>shifted</i>: brain rolled by half the story; <i>mismatched</i>: another story's brain from the same split; fold reshuffles with new seeds</td><td>{S("3.5.4")}</td></tr>
<tr><td>held-out feature maps</td><td>16 stories fit text PCA, QA scaling, voxel selection, residual model and brain PCA once; the decoders use the other 68 (<code>--featsplit 16</code>)</td><td>{S("3.5.5")}</td></tr>
<tr><td>simulated brain</td><td>brain replaced by the response evoked by the current text only (encoding model from the text 2 to 8 s before each row, no memory), passed through the release's filter, with or without another story's BOLD as noise (<code>--sim</code>)</td><td>{S("3.5.6")}</td></tr>
<tr><td>reprocessed responses</td><td>raw BOLD motion-corrected and registered to the pycortex reference with <a href="https://github.com/ANTsX/ANTsPy">ANTsPy</a>, then a 240 s Savitzky-Golay filter (re-created release) or a linear detrend; trim and z-score as in the release (<code>src/05_reprocess_raw.py</code>, <code>--resp</code>)</td><td>{S("3.1")}, {S("3.2")}</td></tr>
<tr><td>future targets</td><td>QA answers averaged over 30 s windows ending 40 to 120 s after now</td><td>{S("3.2")}</td></tr>
<tr><td>drift removal variants</td><td>80 or 40 s Savitzky-Golay filter, cubic trend per run, linear trend + global signal removal (<code>--resp sg41 / sg21 / poly3 / lingsr</code>, <code>src/run_iter.sh</code>)</td><td>{S("3.3")}</td></tr>
<tr><td>per-question scoring</td><td>per story, correlation of predicted and true answers for each of the 40 QA questions; FDR over questions and delays; split-half check (<code>--perq</code>, <code>src/run_memory.sh</code>, <code>src/06_perq.py</code>)</td><td>{S("3.4")}</td></tr>
<tr><td>focused decoder</td><td>targets: answers to "physical action" and "something visual" only (<code>--qtarget 4,28</code>, <code>src/run_focus.sh</code>)</td><td>{S("3.4")}</td></tr>
<tr><td>three subjects</td><td>brain block from all three subjects at the same time point, per-subject maps and a joint PCA; 81 shared stories (<code>--subjs</code>, <code>src/run_multi.sh</code>)</td><td>{S("3.3")}</td></tr>
</table></details>

<h2 id=sec-3>3. Results</h2>
<p>{S("3.1")} shows that the released responses carry a two-sided drift filter spanning 240 s, and {S("3.2")} that this filter creates most of the apparent long-delay gains ({F("pf")} is the summary); {S("3.3")} and {S("3.4")} look for the best decoding without it. All results measured on the released (filtered) responses are collapsed at the end, in {S("3.5")}. Tables are collapsed under each figure.</p>

<h3 id=sec-3-1>3.1 Change: responses reprocessed from raw BOLD; the release's filter spans 240 s</h3>
<p>The released responses were high-pass filtered against scanner drift before release. To find out which filter was used and what it does to decoding, the raw runs were motion-corrected and registered again ({T("design")}) and then filtered with Savitzky-Golay windows of different lengths.</p>
<figure id=fig-@F:win@><div class=sub>Median over voxels and stories (every 8th story, 5,000 random voxels) of the correlation over time between reprocessed responses filtered with a 2nd-order Savitzky-Golay window of the given length and the released responses. Gray dashed: linear detrend only.</div>
{leg_win}<div style="max-width:560px">{fig_win}</div>
<figcaption><b>Fig. @F:win@. The release's drift filter spans 240 s, twice the 120 s that the paper describes.</b> The match peaks at {', '.join(f'{(w - 1) * 2} s' for w in sorted(set(win_best.values())))} for every subject (median r {np.mean([win_r[s][str(win_best[s])] for s in win_r]):.3f}, against {np.mean([win_r[s]['61'] for s in win_r]):.3f} at 120 s). The 240 s filter reproduces the release's decoding gains; the 120 s filter removes them beyond 40 s, and the band between them (periods of 2 to 4 min) on its own decodes best (+{gv('qa_resid_feat16_diff', 4, 40, subj='UTS03') * 100:.1f} points at 40 s on UTS03, {T("window")}).</figcaption></figure>
<details class="more"><summary>Validation per subject ({T("valid", "Table @T:valid@")}) and decoding with each filter on identical stories ({T("window", "Table @T:window@")})</summary>{tab_valid}{tab_window}</details>

<h3 id=sec-3-2>3.2 Change: linear detrend instead of the filter, tested on past and future content</h3>
<p>The same reprocessed data were detrended with a single straight line per voxel and run, which mixes no time points. Targets were QA windows in the past (as in {S("3.5.2")}) and in the future: no memory can hold content that has not been heard yet, so a gain there can only come from later BOLD mixed into the features.</p>
<figure id=fig-@F:pf@><div class=sub>Gain in identification (x100) of residual brain + text over mismatched brain + text for QA answers averaged over a 30 s window, plotted at the time the window ends relative to now (left: past, right: future), &plusmn;1 SE. Same raw data of 3 subjects (65 to 66 analysis stories each), held-out feature maps. Orange: 240 s filter (re-created release); blue: linear detrend only. Windows ending 0 to 40 s ahead were not tested. Bottom row: linear detrend only, gain in correlation (r) per QA question for the {len(pf_tops)} questions with the largest gain over windows ending 24 to 60 s ago (12 s of text), and the mean over all 40 questions (gray dashed); Dashed: windows ending 150 to 240 s ago (and 120 s again), from a run whose "now" starts 40 s later in each story so the far windows fit. Hover a line to see its question and to highlight it, hover a point for its value.</div>
{leg_pf}<div class=three>{fig_pf}</div>
{leg_pfq}<div class=three>{fig_pfq}</div>
<figcaption><b>Fig. @F:pf@. The filter makes the brain "decode" the future as well as the past; without it, both mostly disappear.</b> With the filter, windows ending 40 to 90 s ahead gain up to +{fs['sg121']['max'] * 100:.2f} points ({fs['sg121']['nsig']} of {fs['sg121']['n']} tests at p &lt; 0.001), as much as past windows; with a linear detrend the future gains are 0 ({fs['lin']['nsig']} of {fs['lin']['n']}) and the past gains fall to about {ratio:.0%} of their size, none significant beyond {lin_last} s. Per question (bottom row) the leak-free gain is concentrated: the two best questions (physical action, visual description) gain +{pfq_top2.min():.3f} to +{pfq_top2.max():.3f} in r for the window ending 40 s ago with 12 s of text, against +{pfq_mean40:.3f} for the mean of all 40, and none of the {len(pf_tops)} questions gains on future windows (largest +{pfq_fut:.3f}, {pfq_futsig} tests at FDR &lt; 0.05; {S("3.4")}). Extended 2 more minutes back (dashed), the two best questions fall to near 0 ({far_top.gain_r.min():+.3f} to {far_top.gain_r.max():+.3f} for windows ending 150 to 240 s ago, each within about 2 SE of 0), and the only tests of that run passing FDR &lt; 0.05 are its {len(far_sig)} windows ending 40 s ago; so the near gains do not look like noise that would show up at any delay.</figcaption></figure>
<details class="more"><summary>All past values with raw and residual brain ({T("unf", "Table @T:unf@")}) and the future values ({T("future", "Table @T:future@")})</summary>{tab_unf}{tab_fut}</details>
<details class="more"><summary>Values of the per-question curves ({T("pfq", "Table @T:pfq@")})</summary>{tab_pfq}</details>

<h3 id=sec-3-3>3.3 Iteration: decoding without the leak</h3>
<p>The aim was to raise the gains on responses whose preprocessing cannot carry other time points into the brain features. Four changes were tried on the same reprocessed runs, residual brain, held-out maps and QA targets over 30 s windows:
(1) shorter Savitzky-Golay filters of 80 and 40 s, which remove more drift and can only leak within &plusmn;40 or &plusmn;20 s; (2) a cubic instead of a linear trend per run; (3) a linear trend plus removal of each row's mean over voxels (global signal; a spatial step);
(4) all three subjects' brains read at the same moment (each subject's own maps, joint PCA; 81 shared stories, compared with each subject alone on the same stories and split). Every variant is scored on past and on future windows: a past gain counts only where the future gains are 0.</p>
<figure id=fig-@F:iter@><div class=sub>Gain in identification (x100) of residual brain + text over mismatched brain + text for QA answers averaged over a 30 s window, for each drift removal of the same raw runs (3 subjects, held-out maps), &plusmn;1 SE. Circles: windows ending 12 and 40 s in the past; diamonds: windows ending 40 and 60 s in the future, which no memory can explain. Hover for values.</div>
{leg_it}<div class=two>{fig_it}</div>
<figcaption><b>Fig. @F:iter@. No drift removal beats a linear trend once the future control is taken into account.</b> Shorter filters give large past gains only within about 20 s (+{ce('qa_resid_feat16_sg41', 2, 6)[0] * 100:.1f} 6 s back with the 80 s filter), matched by future gains (+{ce('qa_resid_feat16_sg41_future', 2, -40)[0] * 100:.1f} for the window ending 40 s ahead), and they remove everything beyond 30 s. A cubic trend raises the past gains (+{ce('qa_resid_feat16_poly3', 2, 18)[0] * 100:.2f} against +{ce('qa_resid_feat16_lin', 2, 18)[0] * 100:.2f} 18 s back with 12 s of text) but also gives future gains (+{ce('qa_resid_feat16_poly3_future', 4, -60)[0] * 100:.2f} 60 s ahead with 24 s of text, p = {ce('qa_resid_feat16_poly3_future', 4, -60)[2]:.4f}), so part of that increase is leakage spread over the whole run. Removing the global signal changes nothing.</figcaption></figure>
<details class="more"><summary>All values per variant and text window ({T("iter", "Table @T:iter@")})</summary>{tab_it}</details>
<figure id=fig-@F:multi@><div class=sub>As {F("pf")} on linear-trend responses: the decoder given all three subjects' brains at once (dark) against each subject alone on the same 81 stories and split, pooled (light).</div>
{leg_ms}<div class=three>{fig_ms}</div>
<figcaption><b>Fig. @F:multi@. Reading three brains at once does not help; it does worse than one.</b> 6 s back with 12 s of text: +{ce('qa_resid_feat16_lin_ms', 2, 6, 'ALL3')[0] * 100:.2f} for three subjects against +{ce('qa_resid_feat16_lin_ms1', 2, 6)[0] * 100:.2f} for one. Reducing 3 x 1,024 subject components to 1,024 joint components keeps what the subjects share, mostly the stimulus-driven response that the text already explains, and drops subject-specific detail; future gains are 0 for both.</figcaption></figure>

<h3 id=sec-3-4>3.4 Iteration: which QA questions carry past content</h3>
<p>Identification scores all 40 answers at once, so a signal in a few questions can be lost among the rest. The decoder of {S("3.2")} (linear trend per run, residual brain, held-out maps, 30 s windows) was rerun storing, per story, the correlation over time between the predicted and the true answer for each question. A question's gain is that correlation for brain + text minus the same for mismatched brain + text, tested over the 252 subject-stories with sign flips and a false discovery rate (FDR) over questions and delays. A second change, choosing voxels by how well past content predicts their residual instead of by the current-text encoding model, lowered the gains (+{fid('qa_resid_feat16_lin_vsp', 2, 6) * 100:.2f} against +{fid('qa_resid_feat16_lin_pq', 2, 6) * 100:.2f} 6 s back; <code>--voxsel past</code>) and is not shown further.</p>
<figure id=fig-@F:perq@><div class=sub>Per question, the gain in correlation of brain + text over mismatched brain + text with 12 s of text, averaged over 30 s windows ending 24 to 60 s ago (circles) and over future windows ending 40 to 120 s ahead (diamonds), &plusmn;1 SE over 252 subject-stories; linear trend per run. Sorted by the past gain. Hover for values.</div>
{leg_q}<div>{fig_q}</div>
<figcaption><b>Fig. @F:perq@. Two questions carry most of the past signal: physical action and visual description.</b> Their gains (+{perq.past.iloc[0]:.3f} and +{perq.past.iloc[1]:.3f} in r) are {perq.past.iloc[0] / perq.past.iloc[2]:.1f} times that of the next question; future gains are near 0 for every question (largest +{perq.future.max():.3f}). Over all delays and text windows, {int((pq.q_fdr < 0.05).sum())} of {len(pq)} past tests pass FDR &lt; 0.05 against {int((pqf.q_fdr < 0.05).sum())} of {len(pqf)} future tests. Picking questions on half of the stories and testing on the other half confirms the selection: {len(cj) - cf_n} of {len(cj)} splits picked no question at FDR &lt; 0.05, and all {cf_ok} that did gave p &lt; 0.001 on the held-out half ({T("confirm", "Table @T:confirm@")}); physical action was picked in {perq.picked[perq.q == 4].iloc[0] * 100:.0f}% of splits and visual description in {perq.picked[perq.q == 28].iloc[0] * 100:.0f}%.</figcaption></figure>
<details class="more"><summary>Split-half check of the question selection ({T("confirm", "Table @T:confirm@")})</summary>{tab_cf}</details>
<p>A decoder was then trained on these two questions only (the text baseline keeps all 40 answers; <code>--qtarget 4,28</code>), with two different assignments of stories to folds and the future control.</p>
<figure id=fig-@F:focus@><div class=sub>Focused decoder: gain in correlation of residual brain + text over mismatched brain + text for each question's answers averaged over a 30 s window, plotted at the time the window ends (left: past, right: future), &plusmn;1 SE over 252 subject-stories; linear trend per run, held-out maps. Dashed: windows ending 120 to 240 s ago from a run whose "now" starts 40 s later in each story. Hover for FDR q-values.</div>
{leg_fo}<div class=two>{fig_fo}</div>
<figcaption><b>Fig. @F:focus@. Trained on these two questions alone, the brain adds content heard up to 60 s ago, with no future signal.</b> With 12 s of text the gain peaks for the window ending 40 s ago (physical action +{fa40.gain_r:.3f}, visual +{fv40.gain_r:.3f} in r, both FDR q &lt; 0.01), 3 to 4 times the gain of the 40-question decoder for the same questions; it is significant from 0 to 60 s ago, and no future window is (smallest FDR q {ffut.q_fdr.min():.2f}, a bump of +{ffut[ffut.q == 1].gain_r.max():.3f} for visual 90 s ahead). In identification the gain reaches +{fid(rmem.FOCUS, 2, 40) * 100:.2f} points (p &lt; 0.001) 40 s back, against +{fid('qa_resid_feat16_lin', 2, 40) * 100:.2f} for all 40 questions, and a second fold assignment gives the same curve ({T("focus", "Table @T:focus@")}). Two to four minutes back the gains fall to {ffar.gain_r.min():+.3f} to {ffar.gain_r.max():+.3f} with no test at FDR &lt; 0.05 (dashed). Caveat: the two questions were picked on these same stories; the split-half check above is the unbiased test, so the sizes here are upper bounds.</figcaption></figure>
<details class="more"><summary>Focused decoder in identification, both fold assignments and the future control ({T("focus", "Table @T:focus@")})</summary>{tab_fo}</details>

<h3 id=sec-3-5>3.5 Results on the released responses (with the 240 s drift filter)</h3>
<p>On the released responses the brain seems to add past content beyond the text for 1 to 1.5 min: +{vC('vox10k', 4, 60) * 100:.2f} identification points for a 6 s chunk heard 60 s ago over 24 s of text, up to +{bq60.gain * 100:.1f} for QA answers averaged over 60 s windows, and about twice as much with residual brain features. These gains survive story-randomization nulls and feature maps fit on held-out stories, but a memoryless simulated brain passed through the release's filter produces them too, and {S("3.2")} shows they are mostly filter leakage. Open for the details.</p>
<details class="more" id=released><summary>All results with the filter present: 6 s chunks, long-window targets, residual brain, story-randomization nulls, held-out feature maps, filter simulation ({F("gain")} to {F("sim")})</summary>
<h4 id=sec-3-5-1>3.5.1 6 s chunk targets</h4>
<figure id=fig-@F:gain@><div class=sub>Mean per-story gain in identification (x100) of brain + text over text, &plusmn;1 SE over {nst} stories (symlog axis). Gray dashed: the time-shifted control with the 48 s window. Hover for p-values.</div>
{leg_gain}<div class=three>{figs_gain}</div>
<figcaption><b>Fig. @F:gain@. On the released responses, the brain adds information about a past 6 s chunk beyond the text for 1 to 1.5 min.</b> Each curve rises once the target leaves its text window (6, 18 and 42 s) and decays to 0 by about 80 to 120 s; the time-shifted brain gives 0. 30 s gist targets gain more (+{vC('gist', 8, 50) * 100:.2f} at 50 s over 48 s of text). The dip at 40 s for the 48 s window is a hyperparameter artifact where the target overlaps the window by one TR.</figcaption></figure>
<details class="more"><summary>Absolute identification ({F("abs")}), all values ({T("chunk", "Table @T:chunk@")}), per subject ({T("chunksubj", "Table @T:chunksubj@")}) and a superseded brain feature set ({T("v1", "Table @T:v1@")})</summary>
<figure id=fig-@F:abs@><div class=sub>Mean identification (x100) over {nst} held-out stories against delay (symlog axis); dashed: text only, solid: brain + text, orange: brain only.</div>
{leg_abs}<div class=three>{figs_abs}</div>
<figcaption><b>Fig. @F:abs@. The gains are small next to what the text alone achieves.</b> Text alone is near 100 while the target lies inside its window and then falls; brain alone ({bo[0] * 100:.1f} at 0 s, {bo[40] * 100:.1f} at 40 s) is below the 12 s text window at every delay ({t2[12] * 100:.1f} at 12 s).</figcaption></figure>
{tab_chunk}
{tab_chunksubj}
<p>The first run reduced all ~90k voxels to 1,024 PCs; selecting the 10,000 voxels with the best text-encoding correlation first raised brain-only identification at 0 s from {bo_v1 * 100:.1f} to {bo[0] * 100:.1f} and roughly doubled the gains.</p>
{tab_v1}</details>

<h4 id=sec-3-5-2>3.5.2 Change: long-window targets (QA answers and embeddings)</h4>
<figure id=fig-@F:qa@><div class=sub>Mean per-story gain in identification (x100) of brain + text over mismatched brain + text, &plusmn;1 SE over 252 stories, for QA targets averaged over 6, 30 and 60 s windows ending d s ago (symlog axis). Gray dashed: the mismatched null against text alone.</div>
{leg_qa}<div class=three>{figs_qa}</div>
<figcaption><b>Fig. @F:qa@. Averaging the target over 30 to 60 s makes past content easier to decode beyond the text.</b> The largest gain rises from 2.4 (6 s chunks) to {bq30.gain * 100:.1f} (30 s window) and {bq60.gain * 100:.1f} points (60 s window) for QA targets ({be.gain * 100:.1f} for embeddings); with 24 s of text the gain stays significant until the window ends 80 s ago and is 0 at 100 s. Released responses, raw brain.</figcaption></figure>
<details class="more"><summary>All values with the residual-brain change ({T("long", "Table @T:long@")}) and per subject ({T("longsubj", "Table @T:longsubj@")})</summary>{tab_long}{tab_longsubj}</details>

<h4 id=sec-3-5-3>3.5.3 Change: brain features residualized on the current text</h4>
<figure id=fig-@F:qar@><div class=sub>As {F("qa")} with brain features residualized on the current text, for the 24 and 48 s text windows.</div>
{leg_qar}<div class=three>{figs_qar}</div>
<figcaption><b>Fig. @F:qar@. Removing the text-evoked response before PCA about doubles the gains</b> ({resid_d['qa'][0] * 100:+.2f} points on average for QA targets, higher in {resid_d['qa'][1]:.0%} of window-delay cells; {resid_d['emb'][0] * 100:+.2f} for embeddings). PCA of raw responses spends its components on stimulus-driven variance; on residuals they describe what the current stimulus does not drive, which {S("3.2")} shows is largely the filter's mixture of other time points.</figcaption></figure>

<h4 id=sec-3-5-4>3.5.4 Check: story randomization</h4>
<p>Pairing one story's text with another story's brain removes any real relation while keeping the rest of the pipeline. The joint model beats text alone slightly even then (up to +{ni.gain.max() * 100:.2f} identification points; null p &lt; 0.05 in {(nr.p < 0.05).mean():.0%} of R&sup2; tests), because it has more hyperparameter choices, so all long-window results are measured against mismatched brain + text.
Null against null, differences stay below {nnall.gain.max() * 100:.2f} points; reshuffling stories into folds changes little (r &ge; {cors['ident'].min():.3f}); the chunk results hold against the shifted brain. <b>These nulls all break the time alignment between brain and text, so they cannot detect a leak that keeps it</b>, which is what {S("3.5.5")}-{S("3.2")} test.</p>
<details class="more"><summary>Null calibration ({T("calib", "Table @T:calib@")}), fold reshuffles ({T("seed", "Table @T:seed@")}) and the chunk decoders against the shifted brain ({T("iter1", "Table @T:iter1@")})</summary>{tab_calib}{tab_seed}{tab_iter1}</details>

<h4 id=sec-3-5-5>3.5.5 Change: feature maps fit on held-out stories</h4>
<p>The brain PCA projects each BOLD row on its own, so it mixes voxels, not time, and it was fit per fold on training stories. To remove any doubt, the text PCA, voxel selection, residual model and brain PCA were refit once on 16 stories that the decoders never use.</p>
<figure id=fig-@F:feat@><div class=sub>Gain in identification (x100) of brain + text over the matched null + text (shifted brain for 6 s chunks, mismatched brain for QA windows), pooled over 3 subjects, &plusmn;1 SE (symlog axis). Gray dashed: maps fit per fold; blue: maps fit on 16 held-out stories.</div>
{leg_feat}<div class=three>{fig_feat}</div>
<figcaption><b>Fig. @F:feat@. The PCA does not leak: with feature maps fit on stories the decoders never see, the gains keep their shape and remain significant.</b> They are somewhat smaller, as expected with 68 instead of 84 stories for the decoders.</figcaption></figure>
<details class="more"><summary>All values ({T("feat", "Table @T:feat@")})</summary>{tab_feat}</details>

<h4 id=sec-3-5-6>3.5.6 Check: a memoryless brain passed through the drift filter</h4>
<figure id=fig-@F:sim@><div class=sub>Gain in identification (x100) over mismatched brain + text for QA targets averaged over 30 s windows, pooled over 3 subjects, &plusmn;1 SE (symlog axis). Orange: the real brain (released responses). Blue: a simulated brain made only of the response evoked by the current text, passed through the release's 240 s filter, without (dark) or with (light) another story's real BOLD as noise.</div>
{leg_sim}<div class=three>{fig_sim}</div>
<figcaption><b>Fig. @F:sim@. A brain with no memory at all, once passed through the release's filter, "remembers" past windows for up to about 60 s.</b> Noise-free, it matches or exceeds the real brain; with real BOLD noise added the effect vanishes. The filter can therefore create the gains, and how much of the real gains it creates depends on the strength of the evoked signal, measured directly in {S("3.2")}.</figcaption></figure>
<details class="more"><summary>The same check for 6 s chunk targets and the 120 s filter ({T("sim", "Table @T:sim@")})</summary>{tab_sim}</details>

</details>

<h2 id=sec-4>4. Analysis</h2>
<ol>
<li><b>Most of the apparent long-delay memory is the release's drift filter.</b> It is a two-sided 240 s smoother, so each sample carries the BOLD of the surrounding 4 minutes and with it responses to text outside the text window. A memoryless simulated brain reproduces the effect ({F("sim")}), and on the same raw data a linear detrend removes most of it in the past and all of it in the future ({F("pf")}). The gains at 40 to 100 s in {S("3.5.1")}-{S("3.5.3")}, and much of the improvement from residualizing, are filter leakage.</li>
<li><b>What survives without the filter</b> is small: about +{gv('qa_resid_feat16_lin', 2, 12) * 100:.1f} identification points for 30 s windows ending 12 to 24 s ago with 12 s of text (residual brain), about +{gv('qa_feat16_lin', 2, 12) * 100:.1f} with raw brain features, and for 6 s chunks +{float(linc[(linc.C == 2) & (linc.sec == 20)].gain.iloc[0]) * 100:.2f} at 20 s over 12 s of text. These delays are within 30 s of the text window, where slow hemodynamics can still carry evoked responses, so they are not yet evidence of memory.</li>
<li><b>The PCA and voxel selection do not leak</b> ({F("feat")}): they are per-row spatial maps fit on training or held-out stories.</li>
<li><b>Story-randomization nulls were necessary but not sufficient.</b> They corrected a small bias from the joint model's extra hyperparameters, but because they break the time alignment they could not detect a leak that preserves it; a memoryless simulation, raw data and future targets could.</li>
<li><b>The leak-free past signal sits in two questions</b> ({F("perq")}, {F("focus")}): whether the text describes physical action and whether it describes something visual. A decoder for these alone gains up to +{fa40.gain_r:.2f} in r over the text baseline for windows ending 40 s ago, with no future gain; the selection holds on held-out halves of the stories. Both are concrete, imageable content, which fits a slowly fading situation model (who is doing what, and what the scene looks like) more than a memory of the words.</li>
<li><b>Better preprocessing did not recover a leak-free signal</b> ({F("iter")}, {F("multi")}): every change that raised the past gains (shorter filters, a cubic trend) also raised the future gains, and spatial changes (global signal, three subjects) did not raise them. The linear trend per run stays the reference.</li>
<li><b>Longer target windows helped mostly through the filter</b>: on the released responses 30 to 60 s windows were 2 to 3 times easier to decode than 6 s chunks, but on linear-trend responses 60 s windows gain no more than 30 s windows ({T("unf")}).</li>
<li><b>Caveats.</b> The linear detrend leaves scanner drift in the data, which adds noise, so the surviving gains are a lower bound for a pipeline that mixes no time points; the reprocessing uses ANTsPy instead of FSL and one run of the repeated story; the text baseline is linear.</li>
</ol>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li>Drift regressors measured outside cortex (white matter, CSF signals and motion parameters from the raw runs), which remove drift without fitting the cortical time course itself; a linear or cubic trend per run is the only option tested so far ({S("3.3")}).</li>
<li>Use the future-content decoder as a standing control for every preprocessing choice: a valid pipeline should give 0 there.</li>
<li>Test delays beyond the hemodynamic range with a model of the evoked response (e.g. a memoryless simulation fit to each voxel's real evoked variance) to bound what slow hemodynamics alone can produce.</li>
<li>A nonlinear text baseline (an LLM given only the current window predicts the past window's QA answers) and per-question decoding.</li>
</ul>

<details><summary>Computational cost</summary>
<ul>
<li><b>6 s chunk decoders, first runs</b> (<code>src/01_delay_decode_cpu.py</code>): {c1['cpu_runs']} CPU runs, {c1['cpu_core_h']:.0f} core-hours = {c1['cpu_node_h']:.1f} node-hours of a 176-core node.
GPU version (<code>src/01_delay_decode.py</code>): {g1.get('total_s', 0) / 60:.1f} min per subject and experiment, ridge stage at about {g1.get('tflops', 0):.1f} FP64 TFLOP/s ({g1.get('mfu', 0):.0%} MFU against the H100 FP64 tensor peak, 67 TFLOP/s) on a GPU shared with another user's job; about 12 to 14 times faster than the CPU path. FP64 ridge on GPU, response and voxel-selection caches, block Grams computed once, &alpha; sweep batched over delays.</li>
<li><b>QA features</b>: {c2['qa_tok'] / 1e6:.0f}M prompt tokens through Qwen2.5-3B-Instruct in bf16 on 8 shared H100s, {c2['qa_gpu_h']:.2f} GPU-hours; about {c2['qa_tflops']:.0f} TFLOP/s per GPU ({c2['qa_tflops'] / 989:.0%} MFU against the dense bf16 peak).</li>
<li><b>Long-window decoders</b> ({S("3.5.2")}-{S("3.5.4")}): {c2['n_runs']} runs, {c2['gpu_h']:.1f} GPU-hours = {c2['gpu_h'] / 8:.2f} H100 node-hours (median {c2['fold_min']:.1f} min per fold), targets kept on the CPU and streamed since about 11 GB was free per GPU.</li>
<li><b>Leakage checks</b> ({S("3.1")}, {S("3.2")}, {S("3.5.5")}, {S("3.5.6")}): {c3['runs']} decoding runs, {c3['gpu_h']:.1f} GPU-hours = {c3['gpu_h'] / 8:.2f} H100 node-hours, retried after out-of-memory errors caused by other users' jobs. Reprocessing: {c3['n_story']} story runs with rigid registration of every volume, {c3['cpu_story_h']:.0f} process-hours at 2 to 3 threads (about {c3['cpu_story_h'] * 2.5 / 176:.1f} node-hours), 20 to 40 in parallel; 3 x 22 GB of raw BOLD from OpenNeuro.</li>
</ul></details>

<details><summary>Reproducibility</summary>
<pre>
cd /data/chandan.singh/misc/delayed-brain-decoding     # data/, .venv, .hf are symlinks into /data20/chandan.singh/delayed-brain-decoding
for s in UTS01 UTS02 UTS03; do
  aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/preprocessed_data/$s data/preprocessed_data/$s
  aws s3 sync --no-sign-request --exclude '*' --include '*_bold.nii.gz' s3://openneuro.org/ds003020/sub-$s/ /data20/chandan.singh/delayed-brain-decoding/raw/sub-$s/
  aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/pycortex-db/$s/transforms/${{s}}_auto/ /data20/chandan.singh/delayed-brain-decoding/raw/pycortex/${{s}}_auto/
done
aws s3 sync --no-sign-request s3://openneuro.org/ds003020/derivatives/TextGrids data/TextGrids
aws s3 cp --no-sign-request s3://openneuro.org/ds003020/derivatives/respdict.json data/
git clone https://github.com/HuthLab/deep-fMRI-dataset third_party/huth_repo
bash src/run_all.sh     # text and QA features, all decoders, reprocessing, leakage checks, statistics, this report
</pre>
<p>Prompt for a coding agent: "In /data/chandan.singh/misc/delayed-brain-decoding, test whether current fMRI during story listening (OpenNeuro ds003020, UTS01-03; response row i = audio [2i+10, 2i+12) s)
decodes content heard 0 to 120 s ago better than the current text alone. (1) Ridge-decode the all-mpnet-base-v2 embedding of the 6 s chunk at t-d from the text of the last 12/24/48 s and BOLD rows t+1..t+4
(top 10k voxels by text-encoding r, PCA 1024), 5-fold CV over stories, identification metric, per-story sign-flip test against text alone and a time-shifted brain (src/01_delay_decode.py, src/02_analyze.py).
(2) Decode 30/60 s window means of 40 Qwen2.5-3B-Instruct yes/no answers (src/00_prep_qa.py) or embeddings, raw or text-residualized brain, against another story's brain (src/03_long_decode.py, src/04_analyze_long.py),
with fold reshuffles. (3) Test for leakage: feature maps fit on 16 held-out stories (--featsplit 16); a memoryless evoked brain through a 2nd-order Savitzky-Golay detrend of 61 or 121 TRs (--sim); raw BOLD reprocessed with ANTsPy
(rigid motion correction, registration to the pycortex reference, mask_thick voxels in (z, y, x) order; src/05_reprocess_raw.py) with the 121-TR filter that reproduces the release vs a linear detrend (--resp sg121 / lin);
and QA windows 40-120 s in the future (src/run_future.sh). (4) Try leak-free preprocessing: 80 / 40 s filters, cubic trend, linear trend + global signal (src/run_iter.sh) and a three-subject decoder (--subjs, src/run_multi.sh), each scored on past and future windows. (5) Score each QA question separately (--perq; src/run_memory.sh, which also tries --voxsel past), test with sign flips and FDR and a split-half check (src/06_perq.py, --confirm), then train a decoder on the two selected questions only (--qtarget 4,28; src/run_focus.sh) with the future control. (6) Extend both decoders to windows ending 150-240 s ago with "now" from row 130 (src/run_far.sh). Render reports/01_delayed_decoding.html with src/report_01.py."</p>
</details>
<script>
function openTarget(){{const el=document.getElementById(location.hash.slice(1));if(!el)return;let d=el.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}el.scrollIntoView();}}
window.addEventListener('hashchange',openTarget);openTarget();
</script>
</body></html>
""")


def main():
    open(OUT, 'w').write(render())
    print('wrote', OUT)
    for f in ['02_long_window_targets.html', '03_leakage_checks.html']:  # merged into this report
        if os.path.exists(f'{ROOT}/reports/{f}'):
            os.remove(f'{ROOT}/reports/{f}')
    subprocess.run([sys.executable, f'{ROOT}/reports/make_index.py'], check=True)


if __name__ == '__main__':
    main()
