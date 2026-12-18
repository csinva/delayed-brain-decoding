"""Render reports/00_preprocessing_basics.html: how the ds003020 responses are preprocessed, why, and what each step means
for decoding past story content (leakage across time).

Numbers come from the data: the reprocessed raw runs (src/05_reprocess_raw.py, /data20/.../raw/<subj>_unfiltered/<story>.npy),
the released and linear-detrend responses (data/cache/<subj>_resp{,_lin}.npy), the window scans and validation files in
results/, and the future-content decoding tables (results/long_gain_qa_resid_feat16_{sg121,lin}_future.csv).
Only a few blocks of voxels are read (CPU, numpy/scipy); the statistics are cached in data/cache/report00_stats.pkl
(data/ is a symlink into /data20). Does not rebuild reports/index.html.
  .venv/bin/python -I src/report_00.py [--recompute]
"""
import glob, html, importlib, json, os, pickle, re, subprocess, sys, time
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, detrend
from scipy.stats import gamma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
rc = importlib.import_module('rep_chunks')
rk = importlib.import_module('rep_leak')
ROOT, E, COL, ORANGE, GRAY, legend, lin_panel = rc.ROOT, rc.E, rc.COL, rc.ORANGE, rc.GRAY, rc.legend, rk.lin_panel
LIGHT, BLUE, DARK = COL[2], COL[4], COL[8]
RAW = '/data20/chandan.singh/delayed-brain-decoding/raw'
CACHE = f'{ROOT}/data/cache/report00_stats.pkl'
OUT = f'{ROOT}/reports/00_preprocessing_basics.html'
SUBJ = ['UTS01', 'UTS02', 'UTS03']
TR, TRIM, NFFT, MAXLAG = 2.0, 10, 1024, 90
EXAMPLE = ('UTS03', 'adollshouse')
BAD = ('wheretheressmoke', 'fromboyhoodtofatherhood')


# ---------------------------------------------------------------- filters as matrices
def sg_matrix(n, w):
    """S such that savgol_filter(x, w, 2) = S @ x (scipy default edge mode 'interp'); the detrend is x - S @ x."""
    return savgol_filter(np.eye(n), w, 2, axis=0)


def hrf(t):
    """SPM canonical double-gamma HRF (peak about 5 s, undershoot about 15 s), for illustration only."""
    return gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6


def gain(w, periods):
    s = sg_matrix(4 * w, w)[2 * w]  # interior row
    k = np.arange(len(s)) - 2 * w
    f = 1 / periods
    return np.abs(1 - (s[None] * np.exp(-2j * np.pi * f[:, None] * k[None] * TR)).sum(1))


def half_power_period(w):
    p = np.linspace(20, 2000, 20000)
    g = gain(w, p) ** 2
    return float(p[np.argmax(g < 0.5)])


# ---------------------------------------------------------------- statistics from the data (cached)
def blocks(nvox, n=4, size=500):
    """n contiguous voxel blocks spread over the mask (contiguous reads are cheap on mmapped row-major files)."""
    return np.concatenate([np.arange(o, o + size) for o in np.linspace(0, nvox - size, n).astype(int)])


def stories(subj):
    return sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{subj}') if s.endswith('.hf5'))


def window_scan(subj, nvox, windows=(41, 61, 81, 101, 121, 141, 161, 181, 241), every=8, nv=5000):
    """same method as scan_window in src/05_reprocess_raw.py, with the subject's own voxel count; used when
    results/<subj>_window_scan.json does not exist."""
    import h5py
    ss = [s for s in stories(subj)[::every] if os.path.exists(f'{RAW}/{subj}_unfiltered/{s}.npy') and s not in BAD]
    vox = np.sort(np.random.default_rng(0).choice(nvox, nv, replace=False))
    corr = lambda a, b: ((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.std(0) * b.std(0) + 1e-9)
    out = {str(w): [] for w in windows}; out['linear'] = []
    for s in ss:
        X = np.load(f'{RAW}/{subj}_unfiltered/{s}.npy')[:, vox].astype(np.float64)
        with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as h:
            ref = np.nan_to_num(h['data'][:])[:, vox]
        for w in windows:
            ww = min(w, X.shape[0] - 1 + X.shape[0] % 2)
            out[str(w)].append(float(np.median(corr((X - savgol_filter(X, ww, 2, axis=0))[TRIM:-TRIM], ref))))
        out['linear'].append(float(np.median(corr(detrend(X, axis=0)[TRIM:-TRIM], ref))))
    return dict(stories=ss, median_r={k: float(np.median(v)) for k, v in out.items()}, source='report_00.py')


def compute():
    t0 = time.time()
    st = dict(subj={})
    for subj in SUBJ:
        t1 = time.time()
        R = np.load(f'{ROOT}/data/cache/{subj}_resp.npy', mmap_mode='r')
        L = np.load(f'{ROOT}/data/cache/{subj}_resp_lin.npy', mmap_mode='r')
        ri = json.load(open(f'{ROOT}/data/cache/{subj}_resp_index.json'))
        li = json.load(open(f'{ROOT}/data/cache/{subj}_resp_lin_index.json'))
        nvox = R.shape[1]; vb = blocks(nvox)
        runs = glob.glob(f'{RAW}/sub-{subj}/ses-*/func/*_bold.nii.gz')
        ses = {}
        for f in runs:
            ses.setdefault(re.search(r'ses-(\d+)', f).group(1), []).append(f)
        d = dict(nvox=nvox, nses=len(ses), nruns=len(runs), runs_per_ses=(min(map(len, ses.values())), max(map(len, ses.values()))),
                 nstory=len(ri), rows=[b - a for a, b in ri.values()], n_lin=len(li))
        # spectra and autocorrelation of released vs linear-detrend responses (same stories)
        P = {'rel': 0, 'lin': 0}; A = {'rel': 0, 'lin': 0}; wsum = 0
        for s, (a, b) in li.items():
            n = b - a
            for k, M, (a2, b2) in [('rel', R, ri[s]), ('lin', L, (a, b))]:
                X = np.asarray(M[a2:b2][:, vb], np.float64)
                X = (X - X.mean(0)) / (X.std(0) + 1e-9)
                F = np.fft.rfft(X, NFFT, axis=0)
                pw = np.abs(F) ** 2 / n
                P[k] = P[k] + pw.mean(1) * n
                ac = np.fft.irfft(np.abs(F) ** 2, NFFT, axis=0)[:MAXLAG + 1] / n
                A[k] = A[k] + np.nanmean(ac / np.where(ac[:1] > 0, ac[:1], np.nan), 1) * n
            wsum += n
        d['spec'] = {k: v / wsum for k, v in P.items()}
        d['acf'] = {k: v / wsum for k, v in A.items()}
        # share of the linear-detrend variance that each Savitzky-Golay filter removes (unfiltered runs, kept rows)
        fr = {61: [], 121: []}; edge = []
        for s in li:
            X = np.load(f'{RAW}/{subj}_unfiltered/{s}.npy', mmap_mode='r')
            X = np.asarray(X[:, vb], np.float64)
            Xl = detrend(X, axis=0)[TRIM:-TRIM]
            for w in fr:
                Y = (X - savgol_filter(X, min(w, X.shape[0] - 1 + X.shape[0] % 2), 2, axis=0))[TRIM:-TRIM]
                fr[w].append(1 - Y.var(0) / (Xl.var(0) + 1e-12))
            N = X.shape[0]
            kept = np.arange(TRIM, N - TRIM)
            edge.append((((kept < 60) | (kept >= N - 60)).sum(), len(kept)))
        d['frac_removed'] = {w: float(np.median(np.concatenate(v))) for w, v in fr.items()}
        e = np.array(edge); d['edge_frac'] = float(e[:, 0].sum() / e[:, 1].sum())
        f = f'{ROOT}/results/{subj}_window_scan.json'
        d['scan'] = json.load(open(f)) if os.path.exists(f) else window_scan(subj, nvox)
        d['scan_src'] = 'results' if os.path.exists(f) else 'report_00.py'
        d['sec'] = time.time() - t1
        st['subj'][subj] = d
        print(subj, f'{d["sec"]:.0f}s', flush=True)
    # example voxel: a voxel with visible drift that the reprocessing matches well
    import h5py
    subj, s = EXAMPLE
    vb = blocks(st['subj'][subj]['nvox'])
    X = np.asarray(np.load(f'{RAW}/{subj}_unfiltered/{s}.npy', mmap_mode='r')[:, vb], np.float64)
    with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as h:
        ref = np.nan_to_num(h['data'][:, vb[0]:vb[-1] + 1])[:, vb - vb[0]]
    z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
    trend = savgol_filter(X, 121, 2, axis=0)
    y121 = z((X - trend)[TRIM:-TRIM]); ylin = z(detrend(X, axis=0)[TRIM:-TRIM])
    r = (y121 * z(ref)).mean(0)
    frac = 1 - (X - trend)[TRIM:-TRIM].var(0) / (detrend(X, axis=0)[TRIM:-TRIM].var(0) + 1e-12)
    amp = X.std(0) / np.abs(X.mean(0) + 1e-9)
    ok = (r > 0.95) & (X.mean(0) > 0) & (amp < np.median(amp))  # well matched, typical amplitude
    j = int(np.flatnonzero(ok)[np.argsort(frac[ok])[int(0.9 * ok.sum())]])
    m = X[:, j].mean()
    pct = lambda a: (a / m - 1) * 100
    lt = X[:, j] - detrend(X[:, j])
    st['example'] = dict(subj=subj, story=s, vox=int(vb[j]), r=float(r[j]), frac=float(frac[j]), frac_q=0.9,
                         raw=pct(X[:, j]), trend=pct(trend[:, j]), lin=pct(lt), z121=y121[:, j], zlin=ylin[:, j], zrel=z(ref)[:, j])
    st['compute_s'] = time.time() - t0
    pickle.dump(st, open(CACHE, 'wb'))
    return st


# ---------------------------------------------------------------- figures
def lines(title, series, xlo, xhi, xticks, xlab, ylo, yhi, yticks, yfmt, xfmt=str, shade=(), vlines=(), W=330, H=250, zero=0):
    """lin_panel axes with dense lines (no point markers). series: dict(name, color, dash, width, x, y, tip)."""
    svg = lin_panel(title, [], xlo, xhi, xticks, xlab, ylo, yhi, yticks, yfmt, xfmt=xfmt, shade=shade, vlines=vlines, W=W, H=H, zero=zero)
    L, R, T, B = 44, 8, 22, 34
    X = lambda x: L + (x - xlo) / (xhi - xlo) * (W - L - R)
    Y = lambda y: H - B - (min(max(y, ylo), yhi) - ylo) / (yhi - ylo) * (H - T - B)
    o = []
    for sr in series:
        xy = [(x, y) for x, y in zip(sr['x'], sr['y']) if xlo <= x <= xhi]
        d = ' '.join(f'{"M" if i == 0 else "L"}{X(x):.1f},{Y(y):.1f}' for i, (x, y) in enumerate(xy))
        dash = f' stroke-dasharray="{sr["dash"]}"' if sr.get('dash') else ''
        o.append(f'<g><title>{E(sr["tip"])}</title><path d="{d}" fill="none" stroke="transparent" stroke-width="8"/>'
                 f'<path d="{d}" fill="none" stroke="{sr["color"]}" stroke-width="{sr.get("width", 1.6)}"{dash} stroke-linejoin="round"/></g>')
    return svg.replace('</svg>', ''.join(o) + '</svg>')


def fig_example(ex):
    n = len(ex['raw']); t = np.arange(n) * TR / 60
    tk = list(range(0, int(t[-1]) + 1, 2))
    lo, hi = np.floor(min(ex['raw'].min(), ex['trend'].min())), np.ceil(max(ex['raw'].max(), ex['trend'].max()))
    st = next(v for v in (1, 2, 5, 10, 20) if (hi - lo) / v <= 6)
    lo, hi = np.floor(lo / st) * st, np.ceil(hi / st) * st
    yt = list(np.arange(lo, hi + 1e-9, st))
    sh = [(0, TRIM * TR / 60, ''), ((n - TRIM) * TR / 60, t[-1], '')]
    a = lines('before: raw BOLD and the fitted drift', [
        dict(color=GRAY, width=1.1, x=t, y=ex['raw'], tip='raw BOLD after motion correction and registration (% change from the run mean)'),
        dict(color=DARK, dash='5 3', width=1.8, x=t, y=ex['lin'], tip='linear trend (removed by a linear detrend)'),
        dict(color=ORANGE, width=2.2, x=t, y=ex['trend'], tip='Savitzky-Golay fit over 240 s (removed by the release\'s filter)')],
        0, t[-1], tk, 'time in run (min); shaded: trimmed', lo, hi, yt, lambda y: f'{y:+.0f}%' if y else '0', W=470, H=240, shade=sh, zero=None)
    tt = (np.arange(len(ex['z121'])) + TRIM) * TR / 60
    b = lines('after: z-scored responses', [
        dict(color=DARK, width=1.4, x=tt, y=ex['zlin'], tip='reprocessed, linear detrend only'),
        dict(color=ORANGE, width=1.4, x=tt, y=ex['z121'], tip=f'reprocessed, 240 s filter (r = {ex["r"]:.2f} with the release)'),
        dict(color=GRAY, dash='3 2', width=1.2, x=tt, y=ex['zrel'], tip='released .hf5 response')],
        0, t[-1], tk, 'time in run (min)', -3.5, 3.5, [-3, -2, -1, 0, 1, 2, 3], lambda y: f'{y:+.0f}' if y else '0', W=470, H=240, shade=sh)
    return f'<div class=two><div>{a}</div><div>{b}</div></div>', legend([
        ('raw BOLD', GRAY, None), ('linear trend', DARK, '5 3'), ('240 s Savitzky-Golay fit', ORANGE, None),
        ('after linear detrend', DARK, None), ('after 240 s filter', ORANGE, None), ('released', GRAY, '3 2')])


def fig_operator():
    """weights of the smoother that is subtracted, interior and edge rows, and an evoked response through the filter."""
    n = 400
    out = {}
    for w in (61, 121):
        out[w] = sg_matrix(n, w)[n // 2]
    S = sg_matrix(n, 121)
    edge = S[TRIM]
    lag = (np.arange(n) - n // 2) * TR
    lag_e = (np.arange(n) - TRIM) * TR
    vis = np.concatenate([out[61], out[121], edge[lag_e <= 250]]) * 100
    lo_, hi = float(np.floor(vis.min())), float(np.ceil(vis.max())) + 1
    stp = 1 if hi - lo_ <= 7 else 2
    yt = [v for v in range(-20, 21, stp) if lo_ <= v <= hi]
    a = lines('weights of the subtracted fit', [
        dict(color=LIGHT, x=lag, y=out[61] * 100, tip='61 TRs (120 s, as the paper states): weights on BOLD from 60 s before to 60 s after', width=1.8),
        dict(color=DARK, x=lag, y=out[121] * 100, tip='121 TRs (240 s, as the release): interior row', width=2.2),
        dict(color=ORANGE, dash='4 3', x=lag_e, y=edge * 100, tip='121 TRs, first kept row (10 TRs after the run start): fit over the first 121 TRs, mostly later BOLD', width=1.8)],
        -150, 250, [-120, -60, 0, 60, 120, 180, 240], 'input time minus output time (s)', lo_, hi, yt,
        lambda y: f'{y:.0f}%' if y else '0', xfmt=lambda x: f'{x:+d}' if x else '0', vlines=[(0, 'output')])
    # evoked response to a 2 s event at row n/2: what the filter adds to it (minus the fit), in % of the response peak
    t = np.arange(n) * TR
    ev = np.zeros(n); ev[n // 2] = 1
    h = hrf(np.arange(0, 32, TR))
    r = np.convolve(ev, h)[:n]; r /= r.max()
    add = {61: -sg_matrix(n, 61) @ r, 121: -S @ r}
    tl = t - t[n // 2]
    dip = {w: float(v.min()) for w, v in add.items()}
    span = {w: float(tl[np.abs(v) > 1e-9].max()) for w, v in add.items()}
    f121 = r + add[121]
    lo2 = float(np.floor(min(dip.values()) * 100)) - 1
    hi2 = float(np.ceil(max(v.max() for v in add.values()) * 100))
    b = lines('what the filter adds around one event', [
        dict(color=LIGHT, x=tl, y=add[61] * 100, tip=f'120 s filter: down to {dip[61] * 100:.1f}% of the response peak, from {span[61]:.0f} s before to {span[61]:.0f} s after the event', width=1.8),
        dict(color=DARK, x=tl, y=add[121] * 100, tip=f'240 s filter: down to {dip[121] * 100:.1f}% of the response peak, from {span[121]:.0f} s before to {span[121]:.0f} s after the event', width=2.2)],
        -180, 180, [-120, -60, 0, 60, 120], 'time from the event (s)', lo2, hi2, [v for v in range(-20, 21, 2) if lo2 <= v <= hi2], lambda y: f'{y:.0f}%' if y else '0',
        xfmt=lambda x: f'{x:+d}' if x else '0', vlines=[(0, 'event')])
    return f'<div class=two><div>{a}</div><div>{b}</div></div>', legend([
        ('120 s filter (61 TRs)', LIGHT, None), ('240 s filter (121 TRs, release)', DARK, None), ('240 s filter at the first kept row', ORANGE, '4 3')]), dict(w61_ctr=float(out[61][n // 2]), w121_ctr=float(out[121][n // 2]),
                                                               edge_self=float(edge[TRIM]), edge_future=float(np.abs(edge[TRIM + 1:]).sum() / np.abs(edge).sum()), edge_reach=float((np.flatnonzero(np.abs(edge) > 1e-12).max() - TRIM) * TR), dip=dip,
                                                               peak_after=float(f121.max()))


def fig_freq(st):
    per = np.logspace(np.log10(8), np.log10(1000), 300)
    xt = [np.log10(p) for p in (10, 30, 60, 120, 240, 600)]
    xf = lambda x: f'{10 ** x:.0f}'
    hp = {w: half_power_period(w) for w in (61, 121)}
    ser = [dict(color=LIGHT, x=np.log10(per), y=gain(61, per) ** 2, tip=f'120 s filter (61 TRs): half power at a period of {hp[61]:.0f} s', width=1.8),
           dict(color=DARK, x=np.log10(per), y=gain(121, per) ** 2, tip=f'240 s filter (121 TRs, release): half power at a period of {hp[121]:.0f} s', width=2.2),
           dict(color=GRAY, dash='4 3', x=np.log10(per), y=np.ones_like(per), tip='linear detrend: removes only a straight line per run', width=1.4)]
    a = lines('power kept by each detrend', ser, np.log10(8), 3, xt, 'period (s, log scale)', 0, 1.6, [0, 0.5, 1, 1.5], lambda y: f'{y:.1f}',
              xfmt=xf, vlines=[(np.log10(hp[121]), f'{hp[121]:.0f} s')])
    f = np.fft.rfftfreq(NFFT, TR)[1:]
    pp = np.log10(1 / f)
    cols = {'UTS01': LIGHT, 'UTS02': BLUE, 'UTS03': DARK}
    ser = []
    for s in SUBJ:
        d = st['subj'][s]
        ratio = d['spec']['rel'][1:] / d['spec']['lin'][1:]
        ser.append(dict(color=DARK, width=1.4, x=pp[::-1], y=np.log10(ratio)[::-1], tip=f'{s}: released / linear-detrend power, {d["n_lin"]} stories, 2,000 voxels'))
    b = lines('measured: released / linear detrend', ser, np.log10(8), 3, xt, 'period (s, log scale)', -2, 1, [-2, -1, 0, 1],
              lambda y: {-2: '0.01', -1: '0.1', 0: '1', 1: '10'}[int(y)], xfmt=xf)
    lags = np.arange(MAXLAG + 1) * TR
    ser = []
    for k, c, dsh, nm in [('lin', GRAY, '4 3', 'linear detrend'), ('rel', DARK, None, 'released')]:
        y = np.mean([st['subj'][s]['acf'][k] for s in SUBJ], 0)
        ser.append(dict(color=c, dash=dsh, x=lags, y=y, tip=f'{nm}: mean autocorrelation over voxels, stories and subjects; {y[30]:.2f} at 60 s, {y[60]:.2f} at 120 s', width=2))
    c = lines('autocorrelation over time', ser, 2, 180, [2, 30, 60, 90, 120, 150], 'lag (s)', -0.1, 0.35, [-0.1, 0, 0.1, 0.2, 0.3], lambda y: f'{y:.1f}' if y else '0')
    acf = {k: np.mean([st['subj'][s]['acf'][k] for s in SUBJ], 0) for k in ('lin', 'rel')}
    pg = np.linspace(20, 1000, 4000); g2 = gain(121, pg) ** 2
    P = 1 / np.fft.rfftfreq(NFFT, TR)[1:]
    meas = {p_: [float((st['subj'][s]['spec']['rel'][1:] / st['subj'][s]['spec']['lin'][1:])[np.argmin(np.abs(P - p_))]) for s in SUBJ] for p_ in (30, 240, 480)}
    hp = dict(hp, peak=float(pg[np.argmax(g2)]), gmax=float(g2.max()), meas=meas,
              acf_neg=float(np.argmax(acf['rel'] < 0) * TR), acf_lin_neg=float(np.argmax(acf['lin'] < 0) * TR), acf_min=float(acf['rel'].min()), acf_min_lag=float(np.argmin(acf['rel']) * TR))
    return (f'<div class=three><div>{a}</div><div>{b}</div><div>{c}</div></div>',
            legend([('120 s filter', LIGHT, None), ('240 s filter, release (middle: one line per subject)', DARK, None), ('linear detrend', GRAY, '4 3')]), hp, acf)


def fig_scan(st):
    cols = {'UTS01': LIGHT, 'UTS02': BLUE, 'UTS03': DARK}
    J = {s: st['subj'][s]['scan']['median_r'] for s in SUBJ}
    ws = sorted(int(k) for k in J['UTS03'] if k != 'linear')
    ser = [dict(name=s, color=cols[s], segs=[[((w - 1) * TR, J[s][str(w)], None, f'{s}: {(w - 1) * TR:.0f} s window ({w} TRs), median r {J[s][str(w)]:.3f}') for w in ws]]) for s in SUBJ]
    lin = {s: J[s]['linear'] for s in SUBJ}
    ser += [dict(name='linear', color=cols[s], dash='4 3', width=1.2, segs=[[(60, lin[s], None, f'{s}, linear detrend only: r {lin[s]:.3f}'), (500, lin[s], None, f'{s}, linear detrend only: r {lin[s]:.3f}')]]) for s in SUBJ]
    lo = np.floor(min(min(v.values()) for v in J.values()) * 50) / 50
    best = {s: max(ws, key=lambda w: J[s][str(w)]) for s in SUBJ}
    h = lin_panel('match of reprocessed to released responses', ser, 60, 500, [80, 120, 240, 360, 480], 'Savitzky-Golay window (s)', lo, 0.97,
                  list(np.round(np.arange(lo, 0.97001, 0.02), 3)), lambda y: f'{y:.2f}', vlines=[(120, 'paper: 120 s'), (240, '240 s')], W=560, H=250, zero=None)
    return h, legend([(s, cols[s], None) for s in SUBJ] + [('linear detrend (no filter), per subject', GRAY, '4 3')]), best, J


# ---------------------------------------------------------------- tables
def tab_pipeline(st, op):
    nv = ', '.join(f'{s}: {st["subj"][s]["nvox"]:,}' for s in SUBJ)
    rows = [
        ('Motion correction', 'Rigid alignment of every volume to a run template (FLIRT in the release; ANTsPy here).', 'Head motion moves voxels between tissue types and creates large false signals.', 'None: each volume is moved in space only.'),
        ('Registration to the subject reference', 'The run template is aligned to one reference volume per subject; one linear resampling.', 'Voxels must mean the same place in all 15-16 sessions so that one model fits all stories.', 'None.'),
        ('Cortical mask', f'Keep the pycortex mask_thick voxels ({nv}); no spatial smoothing.', 'Language responses are cortical; fewer voxels, less noise.', 'None.'),
        ('Drift removal', 'Subtract a 2nd order Savitzky-Golay fit (the paper says a 120 s window; the release matches 240 s best).', 'Scanner heating and slow physiology add drifts that a model of the current stimulus cannot explain.', '<b>Mixes time</b>: each sample minus a weighted mean of BOLD from 120 s before to 120 s after it; near run edges the fit uses mostly samples on one side.'),
        ('Trim 10 TRs at each end', 'Drop the first and last 20 s of each run.', 'Magnetization is not yet steady at the start; the filter is least reliable at the edges.', 'None (rows only).'),
        ('z-score per voxel per run', 'Subtract the run mean and divide by the run SD.', 'Puts runs from different sessions on one scale.', 'Whole run, one mean and SD per voxel: a weak use of the future, but no mixing of time points.'),
    ]
    body = ''.join(f'<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td></tr>' for a, b, c, d in rows)
    return ('<div class=wide><table id=tab-1 class=text><caption><b>Table 1.</b> Released preprocessing steps (<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10447563/">LeBel et al. 2023</a>, Methods), '
            'in order, with why each is done and how far in time it reaches. Our reprocessing (<code>src/05_reprocess_raw.py</code>) repeats steps 1-3 with ANTsPy and then applies either the 240 s filter or a linear detrend.</caption>'
            '<tr><th>step</th><th>what</th><th>why</th><th>reach in time</th></tr>' + body + '</table></div>')


def tab_data(st):
    rows = ''
    for s in SUBJ:
        d = st['subj'][s]; r = np.array(d['rows'])
        rows += (f'<tr><td>{s}</td><td>{d["nses"]}</td><td>{d["runs_per_ses"][0]}-{d["runs_per_ses"][1]}</td><td>{d["nruns"]}</td><td>{d["nstory"]}</td>'
                 f'<td>{r.min()}-{r.max()}</td><td>{r.min() * TR / 60:.1f}-{r.max() * TR / 60:.1f}</td><td>{d["nvox"]:,}</td></tr>')
    return ('<table id=tab-2><caption><b>Table 2.</b> Scan structure per subject: sessions and raw BOLD runs on OpenNeuro, stories and response rows (TRs) in the release after trimming. '
            'Runs outnumber stories because wheretheressmoke was played in every session (the release averages its repeats) and some stories were repeated.</caption>'
            '<tr><th>subject</th><th>sessions</th><th>runs per session</th><th>runs</th><th>stories</th><th>rows per story</th><th>minutes</th><th>voxels</th></tr>' + rows + '</table>')


def tab_valid():
    rows = []
    for s in SUBJ:
        c = json.load(open(f'{ROOT}/results/{s}_reprocess_check.json'))
        r = np.array([x['median_r'] for x in c]); ok = r >= 0.7
        g = np.array([x['frac_r_gt_0_8'] for x in c])
        left = ', '.join(f'{x["story"]} ({x["median_r"]:.2f})' for x, k in zip(c, ok) if not k)
        rows.append(f'<tr><td>{s}</td><td>{len(c)}</td><td>{ok.sum()}</td><td>{np.median(r[ok]):.3f}</td><td>{np.percentile(r[ok], 5):.3f}</td><td>{np.median(g[ok]):.2f}</td>'
                    f'<td>{E(left)}</td></tr>')
    return ('<table id=tab-3><caption><b>Table 3.</b> Validation of the reprocessing: per-voxel correlation over time between our re-created release (240 s filter) and the released responses, '
            'median over voxels for each story, then summarized over stories. Stories below 0.7 are left out of all reprocessed variants (median r in parentheses).</caption>'
            '<tr><th>subject</th><th>reprocessed stories</th><th>kept</th><th>median r</th><th>5th percentile</th><th>share of voxels with r &gt; 0.8</th><th>left out</th></tr>' + ''.join(rows) + '</table>')


def future():
    out = {}
    for r in ('sg121', 'lin'):
        q = pd.read_csv(f'{ROOT}/results/long_gain_qa_resid_feat16_{r}_future.csv')
        q = q[(q.metric == 'ident') & (q.subj == 'all') & (q.brain == 'brain-mm')]
        out[r] = dict(max=float(q.gain.max()), nsig=int(((q.p < 1e-3) & (q.gain > 0)).sum()), n=len(q), secs=sorted(-q.sec.unique()))
    return out


# ---------------------------------------------------------------- page
def render(st):
    tz = subprocess.run(['date', '+%Y-%m-%d %H:%M'], capture_output=True, text=True, env={**os.environ, 'TZ': 'America/New_York'}).stdout.strip()
    ex = st['example']
    f1, l1 = fig_example(ex)
    f2, l2, op = fig_operator()
    f3, l3, hp, acf = fig_freq(st)
    f4, l4, best, J = fig_scan(st)
    fu = future()
    fr = {w: np.mean([st['subj'][s]['frac_removed'][w] for s in SUBJ]) for w in (61, 121)}
    edge = np.mean([st['subj'][s]['edge_frac'] for s in SUBJ])
    r61 = {s: J[s]['61'] for s in SUBJ}; r121 = {s: J[s]['121'] for s in SUBJ}; rl = {s: J[s]['linear'] for s in SUBJ}
    rng = lambda d: f'{min(d.values()):.3f}-{max(d.values()):.3f}' if f'{min(d.values()):.3f}' != f'{max(d.values()):.3f}' else f'{min(d.values()):.3f}'
    nbest = sum(best[s] == 121 for s in SUBJ)
    scan_note = ', '.join(s for s in SUBJ if st['subj'][s]['scan_src'] != 'results')
    rows = np.concatenate([st['subj'][s]['rows'] for s in SUBJ])
    vc = [check['median_r'] for s in SUBJ for check in json.load(open(f'{ROOT}/results/{s}_reprocess_check.json')) if check['median_r'] >= 0.7]
    S = lambda n: f'<a href="#sec-{n.replace(".", "-")}">Sec. {n}</a>'
    Fg = lambda n: f'<a href="#fig-{n}">Fig. {n}</a>'
    Tb = lambda n: f'<a href="#tab-{n}">Table {n}</a>'
    sec_tot = st['compute_s']
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>00. Preprocessing basics</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note{{color:var(--text-3);font-size:.72rem}} .legend{{font-size:.75rem;color:var(--text-2);display:flex;flex-wrap:wrap;gap:.2rem 1rem;margin:.2rem 0 .3rem}}
.legend span{{display:inline-flex;align-items:center;gap:.3rem}} table.text td,table.text th{{text-align:left}} table.text td:first-child{{width:16%}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>00. How the story fMRI responses are preprocessed, and what that means for decoding past content</h1>
<p class=box><b>Summary.</b> The released responses of OpenNeuro ds003020 (UTS01-03, 84 stories each, TR 2 s) pass through six steps: motion correction, registration to a subject reference,
a cortical mask, a drift filter, trimming of 10 TRs per run end, and a z-score per voxel per run. Only the drift filter mixes time points. It subtracts from every sample a quadratic fit to the BOLD
over the surrounding window; we reprocessed the raw BOLD and found that a 240 s window (121 TRs) matches the release best for {nbest} of 3 subjects (median voxel r {rng(r121)}, against {rng(r61)} for the 120 s the paper states
and {rng(rl)} for a linear detrend). This filter removes {fr[121]:.0%} of the variance left after a linear detrend (median voxel), keeps half the power at a period of {hp[121]:.0f} s,
and turns one brief evoked response into a dip that spans 120 s before and after it. So every "current" sample carries BOLD from 2 min of past and future story; with it, brain features
decode content 40 to 120 s in the future (up to +{fu['sg121']['max'] * 100:.1f} identification points, {fu['sg121']['nsig']} of {fu['sg121']['n']} tests at p &lt; 0.001), and with a linear detrend they do not
({fu['lin']['nsig']} of {fu['lin']['n']}). The spatial steps and the per-run z-score are safe. For memory questions, use a linear (or causal) detrend and a future-content control. Generated {tz} ET.</p>
<ul class=lead>
<li><b>Goal</b>: explain each preprocessing step, why it is there (mostly for encoding models of the current stimulus), and what it does to signals tens of seconds to minutes away.</li>
<li><b>Data</b>: <a href="https://openneuro.org/datasets/ds003020">OpenNeuro ds003020</a> (<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10447563/">LeBel et al. 2023</a>): released responses, and raw BOLD reprocessed here (<code>src/05_reprocess_raw.py</code>).</li>
<li><b>Setup</b>: the filter is analyzed as a matrix (weights, frequency response, edge rows); measured spectra, autocorrelation and match to the release use 2,000 voxels (4 blocks of 500) per subject.</li>
<li><b>Layout</b>: background ({S("1")}), the pipeline ({S("2")}), results ({S("3")}: an example voxel, the filter, spectra, the window that matches the release, validation), consequences for decoding ({S("4")}), next steps ({S("5")}).</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>fMRI measures the BOLD signal, a slow blood oxygen response to neural activity. In this dataset one whole-brain volume is taken every 2 s (one TR). The response to a word peaks about 4 to 6 s later
and lasts about 15 s, so the decoders in report 01 read the BOLD rows 2 to 8 s after "now" (rows t+1 to t+4). Response row i is paired with story audio from 2i+10 to 2i+12 s, following
<a href="https://github.com/HuthLab/deep-fMRI-dataset">HuthLab/deep-fMRI-dataset</a>.</p>
<p>BOLD also drifts slowly: the scanner heats up, the head settles, breathing and heart rate change. Encoding models of the current stimulus ignore anything slower than the stimulus, so labs remove it
with a filter that keeps fast changes (a high-pass). For our question this is not neutral: content heard 1 to 2 min ago is exactly the slow part of the signal, and a filter that looks at both sides
of each sample can move information between past, present and future.</p>
<details class=more><summary>Scan structure ({Tb(2)}): {len(rows)} stories in total, {rows.min()} to {rows.max()} rows ({rows.min() * TR / 60:.0f} to {rows.max() * TR / 60:.0f} min) each</summary>
{tab_data(st)}
<p>Each story is one run, so per-run steps never mix stories. Sessions are days apart, which is why registration to one reference and per-run scaling are needed.</p></details>

<h2 id=sec-2>2. Pipeline</h2>
<p>{Tb(1)} lists the steps. The first three move data in space only. Trimming drops rows. The z-score uses one mean and SD per voxel and run. The drift filter is the only step that combines
values from different time points.</p>
{tab_pipeline(st, op)}

<h2 id=sec-3>3. Results</h2>
<h3 id=sec-3-1>3.1 What the drift filter removes in one voxel</h3>
<figure id=fig-1><div class=sub>{ex['subj']}, story {ex['story']}, voxel {ex['vox']:,} (r = {ex['r']:.2f} between our 240 s version and the release; picked among 2,000 voxels with r &gt; 0.95 and below median signal change, at the 90th percentile of variance removed).
Left: raw BOLD after motion correction and registration, in % change from the run mean, with the linear trend and the 240 s Savitzky-Golay fit. Right: the z-scored results over the kept rows.</div>
{f1}{l1}
<figcaption><b>Fig. 1.</b> The 240 s filter removes slow waves lasting several minutes, not only the linear drift. In this voxel it removes {ex['frac']:.0%} of the variance that is left after a linear detrend;
the median voxel loses {fr[121]:.0%} (120 s filter: {fr[61]:.0%}). Our filtered version tracks the release (dashed).</figcaption></figure>

<h3 id=sec-3-2>3.2 The filter as weights over time</h3>
<figure id=fig-2><div class=sub>Left: weights (in %) that one output sample gives to each input sample in the fit that is subtracted (a row of the Savitzky-Golay matrix, scipy edge mode "interp", which reproduces the release),
in the middle of a run and at the first row kept after trimming. Right: what the filter adds to a canonical evoked response (SPM double gamma) to one 2 s event, in % of the response peak (the fit that is subtracted, with its sign).</div>
{f2}{l2}
<figcaption><b>Fig. 2.</b> Each filtered sample is the sample minus a weighted mean of BOLD from 120 s before to 120 s after it (60 s for the 120 s window). The weights are small
(center weight {op['w121_ctr'] * 100:.1f}% for 240 s), but they add up: the filter spreads a negative copy of one evoked response, up to {-op['dip'][121] * 100:.1f}% of its peak, over every sample from 120 s before to 120 s after the event.
At the first kept row the fit looks ahead: {op['edge_future']:.0%} of the absolute weight falls on later samples, out to {op['edge_reach']:.0f} s ahead.</figcaption></figure>
<p>This is the leakage route. A decoder that reads the brain at time t also reads, with opposite sign, the average response to the story 2 min on either side. Since the target content (or anything
correlated with it) also drives that average response, the decoder can recover past and future content from a sample that should only reflect the present. In runs of these lengths
{edge:.0%} of kept rows lie within 60 TRs of a run edge, where the fit leans on one side (orange in {Fg(2)}); trimming 10 TRs removes only the rows with the most extreme weights.</p>

<h3 id=sec-3-3>3.3 Which periods the filter keeps</h3>
<figure id=fig-3><div class=sub>Left: share of power kept at each period, computed from the filter weights in the middle of a run. Middle: power of the released responses divided by power of the linear-detrend
responses (both z-scored per run, same stories, 2,000 voxels, mean over voxels and stories). Right: autocorrelation against lag, mean over voxels, stories and subjects.</div>
{f3}{l3}
<figcaption><b>Fig. 3.</b> The release keeps periods up to about 2 min and removes most power at periods above 4 min (half power at {hp[121]:.0f} s; {hp[61]:.0f} s for the 120 s filter).
Periods near {hp['peak']:.0f} s are even amplified, up to {hp['gmax']:.2f} times, by the negative side weights of the fit. The measured spectra agree: at a 240 s period the release has {min(hp['meas'][240]):.2f}-{max(hp['meas'][240]):.2f} times
the power of the linear-detrend responses, at 480 s {min(hp['meas'][480]):.2f}-{max(hp['meas'][480]):.2f}, while fast periods gain a little ({min(hp['meas'][30]):.2f}-{max(hp['meas'][30]):.2f} at 30 s) because the z-score rescales what is left.
The released autocorrelation falls below zero at {hp['acf_neg']:.0f} s and reaches {hp['acf_min']:.2f} at {hp['acf_min_lag']:.0f} s; with a linear detrend it stays positive up to {hp['acf_lin_neg']:.0f} s.</figcaption></figure>

<h3 id=sec-3-4>3.4 Which window the release used</h3>
<figure id=fig-4><div class=sub>Median over voxels (5,000 random voxels) and stories (every 8th story) of the correlation over time between our reprocessed responses and the released ones, for 2nd order Savitzky-Golay windows of 40 to 480 s, and for a linear detrend only (dashed).</div>
<div style="max-width:620px">{f4}</div>{l4}
<figcaption><b>Fig. 4.</b> A 240 s window (121 TRs) reproduces the release best for {nbest} of 3 subjects (r {rng(r121)}); the 120 s window that the paper describes gives {rng(r61)}. A "120 s window" was probably
120 samples, about 240 s. The remaining mismatch comes from FLIRT vs ANTsPy motion correction and interpolation.</figcaption></figure>
{f'<p class=note>Window scans for {scan_note} were computed by this script with the same method because results/&lt;subj&gt;_window_scan.json was missing.</p>' if scan_note else ''}

<h3 id=sec-3-5>3.5 Validation of the reprocessing</h3>
<details class=more><summary>Over the kept stories of all subjects the median story correlates with the release at r = {np.median(vc):.3f} ({Tb(3)}); a few stories were left out.</summary>
{tab_valid()}
<p>wheretheressmoke is left out because the release averages its repeats from every session while we use one run. fromboyhoodtofatherhood matches poorly in every subject, so the release probably used another run or other processing for it. UTS01 has one story fewer because treasureisland failed registration.</p></details>

<h2 id=sec-4>4. Analysis</h2>
<ul>
<li><b>Safe steps</b>: motion correction, registration, masking and trimming act on each volume or drop rows. The per-run z-score uses the whole run's mean and SD, which is one number per voxel
and cannot carry content from a specific earlier or later moment.</li>
<li><b>The drift filter mixes time</b>: with a centered 240 s window, BOLD from 2 min of past and future enters every sample ({Fg(2)}). In report 01 this produced decoding of content 40 to 120 s
in the <i>future</i> (up to +{fu['sg121']['max'] * 100:.1f} points, {fu['sg121']['nsig']} of {fu['sg121']['n']} tests significant), and none with a linear detrend ({fu['lin']['nsig']} of {fu['lin']['n']}, max +{fu['lin']['max'] * 100:.2f}).
Most of the apparent long-delay decoding of past content came from this route.</li>
<li><b>Why labs use it</b>: for an encoding model of the current stimulus, the slow band is mostly noise, and removing it raises prediction scores. The cost, mixing over 2 min, does not matter when the
features only describe the last few seconds; it does matter when the question is about the last few minutes.</li>
<li><b>What a linear detrend keeps</b>: slow waves of 1 to 5 min stay in the data ({Fg(1)}, {Fg(3)}). Part of them is drift, which is unrelated to the story and so adds noise; the mismatched-story null and the future-content control check that it adds no false gain.</li>
<li><b>Recommendations</b>: use a detrend that does not look ahead in time: a linear or low order polynomial per run (one global fit, very weak mixing), nuisance regressors such as motion parameters,
or a causal filter that only uses past samples. Keep the future-content control in every analysis: a gain for content that has not been heard yet means the pipeline leaks.</li>
</ul>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li>Add motion parameters and a low order (e.g. cubic) polynomial per run as nuisance regressors on the reprocessed data, and compare with the linear detrend.</li>
<li>Try a causal high-pass (only past samples) to see whether some drift removal helps the decoders without leaking.</li>
<li>Run the future-content control for every new preprocessing choice before reading its gains for past content.</li>
</ul>

<details><summary>Computational cost</summary>
<ul>
<li><b>This report</b>: {sec_tot / 60:.1f} min on CPU in one process (numpy/scipy), reading 2,000 voxels per subject from the cached responses and the reprocessed runs; statistics cached in <code>data/cache/report00_stats.pkl</code>. No GPU.</li>
<li><b>Reprocessing of the raw BOLD</b> (<code>src/05_reprocess_raw.py</code>, done before this report): rigid registration of every volume with ANTsPy at 2 to 3 threads per story, 20 to 40 stories in parallel on a 176-core node; cost listed in report 01.</li>
</ul></details>

<details><summary>Reproducibility</summary>
<pre>
cd /data/chandan.singh/misc/delayed-brain-decoding     # data/ and .venv are symlinks into /data20/chandan.singh/delayed-brain-decoding
for s in UTS01 UTS02 UTS03; do
  .venv/bin/python -I src/05_reprocess_raw.py --subj $s --jobs 40      # raw BOLD -> /data20/.../raw/$s_unfiltered/&lt;story&gt;.npy
  .venv/bin/python -I src/05_reprocess_raw.py --subj $s --assemble     # data/cache/$s_resp_{{sg121,lin,sg}}.npy + results/$s_reprocess_check.json
  .venv/bin/python -I src/05_reprocess_raw.py --subj $s --scan_window  # results/$s_window_scan.json
done
.venv/bin/python -I src/report_00.py --recompute
</pre>
<p>Prompt for a coding agent: "In /data/chandan.singh/misc/delayed-brain-decoding, write an HTML report (reports/00_preprocessing_basics.html, generated by src/report_00.py, theme reports/theme.css, inline SVG figures)
that explains the preprocessing of OpenNeuro ds003020 story fMRI (LeBel et al. 2023: motion correction, registration to the pycortex reference, mask_thick voxels, 2nd order Savitzky-Golay detrend
subtracted, 10 TRs trimmed per run end, z-score per voxel per run) and what each step means for decoding story content heard tens of seconds to minutes ago. Use the released responses
(data/cache/&lt;subj&gt;_resp.npy + _index.json), the linear-detrend reprocessed responses (data/cache/&lt;subj&gt;_resp_lin.npy) and the unfiltered reprocessed runs (/data20/chandan.singh/delayed-brain-decoding/raw/&lt;subj&gt;_unfiltered/&lt;story&gt;.npy,
rows = released rows + 20). Show: one voxel before and after the 240 s filter; the filter's weights as a matrix row (interior and first kept row) and its effect on one evoked response; the power kept
per period and the measured power ratio and autocorrelation of released vs linear-detrend responses on 2,000 voxels per subject; the match to the release against window length (results/&lt;subj&gt;_window_scan.json);
the validation in results/&lt;subj&gt;_reprocess_check.json; and the future-content decoding results (results/long_gain_qa_resid_feat16_{{sg121,lin}}_future.csv). CPU only."</p>
</details>
<script>
function openTarget(){{const el=document.getElementById(location.hash.slice(1));if(!el)return;let d=el.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}el.scrollIntoView();}}
window.addEventListener('hashchange',openTarget);openTarget();
</script>
</body></html>
"""


def main():
    st = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) and '--recompute' not in sys.argv else compute()
    open(OUT, 'w').write(render(st))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
