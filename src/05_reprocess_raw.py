"""Reprocess raw ds003020 BOLD without the 120 s Savitzky-Golay high-pass of the released responses.

Released pipeline (LeBel et al. 2023, Methods): FLIRT motion correction, run templates aligned to a reference, then a
2nd-order Savitzky-Golay filter with a 120 s window subtracted, 10 TRs trimmed at each end, per-voxel z-score.
Here (ANTsPy; FSL is not installed):
  1. motion correction: every volume rigidly aligned to the run's mean volume
  2. run mean rigidly registered to the subject's pycortex reference (derivatives/pycortex-db/<subj>/transforms/<subj>_auto)
  3. both transforms applied in one resampling (linear) into the reference grid, mask_thick voxels (95,556) extracted
  4. variants, each trimmed by 10 TRs per end and z-scored per story:
       sg121  2nd-order Savitzky-Golay over 121 TRs (240 s), subtracted: best re-creates the release (validates steps 1-3)
       sg     the same over 61 TRs (120 s, as the paper describes the filter): a harsher high-pass than the release
       lin    linear detrend only: keeps slow signals and mixes nothing across time beyond a 2-parameter fit per voxel
       poly3  cubic polynomial per voxel over the run (4 parameters; removes curved drift, still a global fit)
       lingsr lin, then per row the mean over voxels subtracted (global signal; a spatial step, no time mixing)
       sg41, sg21  Savitzky-Golay over 41 / 21 TRs (80 / 40 s): short filters whose leak reaches only +-40 / +-20 s
Outputs (float32, rows x voxels, same row convention as the .hf5 files):
  /data20/.../raw/<subj>_unfiltered/<story>.npy and data/cache/<subj>_resp_{sg121,sg,lin}.npy (+ _index.json) for --resp.
  .venv/bin/python -I src/05_reprocess_raw.py --subj UTS03 --jobs 48           # all stories
  .venv/bin/python -I src/05_reprocess_raw.py --subj UTS03 --only adollshouse  # one story, prints timing
  .venv/bin/python -I src/05_reprocess_raw.py --subj UTS03 --assemble          # variants + validation against .hf5
  .venv/bin/python -I src/05_reprocess_raw.py --subj UTS03 --release_minus sg  # slow band: release minus the 61-TR version
"""
import argparse, glob, json, os, re, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = '/data20/chandan.singh/delayed-brain-decoding/raw'


def find_runs(subj):
    """story -> list of raw run files (a story can be repeated across sessions; the first session is used)."""
    runs = {}
    for f in sorted(glob.glob(f'{RAW}/sub-{subj}/ses-*/func/sub-{subj}_ses-*_task-*_bold.nii.gz'),
                    key=lambda f: int(re.search(r'ses-(\d+)', f).group(1))):
        task = re.search(r'task-([^_]+)', f).group(1)
        runs.setdefault(re.sub(r'run-\d+$', '', task), []).append(f)
    return runs


def hf5_order(mask):
    """mask voxels come out of numpy (x, y, z) in C order; the .hf5 files use pycortex's C order over (z, y, x).
    Checked on UTS03 adollshouse: median r with the release 0.94 in this order, 0.02 in the other."""
    ix = np.argwhere(mask)
    return np.argsort(np.ravel_multi_index(ix[:, ::-1].T, mask.shape[::-1]))


def process(args_):
    try:
        return _process(args_)
    except Exception as e:  # a failed registration skips the story (it is then left out of the assembled responses)
        return args_[1], f'FAILED: {e}', 0


def _process(args_):
    subj, story, f = args_
    import ants
    out = f'{RAW}/{subj}_unfiltered/{story}.npy'
    if os.path.exists(out):
        return story, 'exists', 0
    t0 = time.time()
    ref = ants.image_read(f'{RAW}/pycortex/{subj}_auto/reference.nii.gz')
    mask = ants.image_read(f'{RAW}/pycortex/{subj}_auto/mask_thick.nii.gz').numpy() > 0
    order = hf5_order(mask)
    img = ants.image_read(f)
    vols = ants.ndimage_to_list(img)
    tmpl = ants.from_numpy(img.numpy().mean(-1), origin=vols[0].origin, spacing=vols[0].spacing, direction=vols[0].direction)
    reg = ants.registration(fixed=ref, moving=tmpl, type_of_transform='Rigid')  # run template -> reference
    data = np.zeros((len(vols), int(mask.sum())), np.float32)
    for i, v in enumerate(vols):
        mc = ants.registration(fixed=tmpl, moving=v, type_of_transform='Rigid')  # volume -> run template
        w = ants.apply_transforms(fixed=ref, moving=v, transformlist=reg['fwdtransforms'] + mc['fwdtransforms'], interpolator='linear')
        data[i] = w.numpy()[mask]
    data = data[:, order]  # .hf5 voxel order
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out + '.tmp.npy', data); os.replace(out + '.tmp.npy', out)
    return story, data.shape, time.time() - t0


def assemble(subj, variants=('sg121', 'lin', 'sg')):
    """Build response variants from the unfiltered runs. sg121 = 2nd-order Savitzky-Golay over 121 TRs (240 s): the window
    that best reproduces the released .hf5 responses (UTS03, 10 stories: median voxel r 0.951 at 121 TRs, 0.927 at 61 TRs,
    i.e. the paper's "120-second window", 0.943 at 81, 0.948 at 141), so the release appears to use a 120-sample window.
    sg = 61 TRs (120 s, the paper's description; a harsher high-pass than the release); lin = linear detrend only.
    Validation (median per-voxel r with the release over time) uses sg121."""
    from scipy.signal import savgol_filter, detrend
    import h5py
    stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{subj}') if s.endswith('.hf5'))
    def poly(X, deg):  # least-squares polynomial of degree deg per voxel over the whole run, subtracted
        tt = np.linspace(-1, 1, X.shape[0]); V = np.vander(tt, deg + 1)
        return X - V @ np.linalg.lstsq(V, X, rcond=None)[0]

    def sgw(w):  # 2nd-order Savitzky-Golay over w TRs, subtracted
        return lambda X: X - savgol_filter(X, min(w, X.shape[0] - 1 + X.shape[0] % 2), 2, axis=0)
    filt = {'sg121': sgw(121), 'sg': sgw(61), 'sg41': sgw(41), 'sg21': sgw(21), 'lin': lambda X: detrend(X, axis=0),
            'poly3': lambda X: poly(X, 3), 'lingsr': lambda X: detrend(X, axis=0)}
    gsr = {'lingsr'}  # after trim + z-score: subtract each row's mean over voxels (spatial only), z-score again
    out = {k: [] for k in variants}; idx = {}; o = 0; checks = []
    missing = [s for s in stories if not os.path.exists(f'{RAW}/{subj}_unfiltered/{s}.npy')]
    print('no reprocessed run (failed):', missing)
    for s in [s for s in stories if s not in missing]:
        X = np.load(f'{RAW}/{subj}_unfiltered/{s}.npy').astype(np.float64)
        with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as h:
            ref = np.nan_to_num(h['data'][:])
        assert X.shape[0] - 20 == ref.shape[0], (s, X.shape, ref.shape)
        z = lambda a: ((a - a.mean(0)) / (a.std(0) + 1e-6)).astype(np.float32)
        ys = {k: z(filt[k](X)[10:-10]) for k in variants}
        for k in gsr & set(variants):
            y = ys[k].astype(np.float64); ys[k] = z(y - y.mean(1, keepdims=True))
        v = ys['sg121'] if 'sg121' in ys else ys[variants[0]]
        good = ref.std(0) > 0
        r = ((v[:, good] - v[:, good].mean(0)) * (ref[:, good] - ref[:, good].mean(0))).mean(0) / (v[:, good].std(0) * ref[:, good].std(0) + 1e-9)
        checks.append(dict(story=s, median_r=float(np.median(r)), frac_r_gt_0_8=float((r > 0.8).mean())))
        for k in variants:
            out[k].append(ys[k])
        idx[s] = [o, o + v.shape[0]]; o += v.shape[0]
    # stories whose re-created release does not match the .hf5 file (median voxel r < 0.7) are left out of every variant's
    # index: on UTS03 these were wheretheressmoke (the release averages its 10 repeats; one run is used here) and
    # fromboyhoodtofatherhood (one run; most likely a registration failure)
    if 'sg121' in variants:
        bad = [c['story'] for c in checks if c['median_r'] < 0.7]
        print('excluded (no match with the release):', bad)
        idx = {s: v for s, v in idx.items() if s not in bad}
    else:  # same stories as the validated sg121 responses; validation file left as it is
        keep = json.load(open(f'{ROOT}/data/cache/{subj}_resp_sg121_index.json'))
        idx = {s: v for s, v in idx.items() if s in keep}
    for k, v in out.items():
        f = f'{ROOT}/data/cache/{subj}_resp_{k}.npy'
        np.save(f + '.tmp.npy', np.concatenate(v)); os.replace(f + '.tmp.npy', f)
        json.dump(idx, open(f'{ROOT}/data/cache/{subj}_resp_{k}_index.json', 'w'))
    if 'sg121' not in variants:
        return
    json.dump(checks, open(f'{ROOT}/results/{subj}_reprocess_check.json', 'w'), indent=1)
    c = np.array([x['median_r'] for x in checks])
    print(f'validation (sg121 re-created release vs .hf5, per-voxel r over time): median over stories {np.median(c):.3f}, min {c.min():.3f}')


def scan_window(subj, windows=(41, 61, 81, 101, 121, 141, 161, 181, 241), every=8, nvox=5000):
    """results/<subj>_window_scan.json: median per-voxel r between the reprocessed runs detrended with a 2nd-order
    Savitzky-Golay filter of each window length (TRs) and the released .hf5 responses, on every 8th story and 5,000
    random voxels. Finds the window the release used (paper: "120-second window")."""
    from scipy.signal import savgol_filter, detrend
    import h5py
    stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{subj}') if s.endswith('.hf5'))[::every]
    stories = [s for s in stories if os.path.exists(f'{RAW}/{subj}_unfiltered/{s}.npy') and s not in ('wheretheressmoke', 'fromboyhoodtofatherhood')]
    nv = np.load(f'{RAW}/{subj}_unfiltered/{stories[0]}.npy', mmap_mode='r').shape[1]
    vox = np.random.default_rng(0).choice(nv, nvox, replace=False)
    corr = lambda a, b: ((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.std(0) * b.std(0) + 1e-9)
    out = {str(w): [] for w in windows}; out['linear'] = []
    for s in stories:
        X = np.load(f'{RAW}/{subj}_unfiltered/{s}.npy')[:, vox].astype(np.float64)
        with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as h:
            ref = np.nan_to_num(h['data'][:])[:, vox]
        for w in windows:
            ww = min(w, X.shape[0] - 1 + X.shape[0] % 2)
            out[str(w)].append(float(np.median(corr((X - savgol_filter(X, ww, 2, axis=0))[10:-10], ref))))
        out['linear'].append(float(np.median(corr(detrend(X, axis=0)[10:-10], ref))))
    res = dict(stories=stories, tr_s=2, median_r={k: float(np.median(v)) for k, v in out.items()}, per_story=out)
    json.dump(res, open(f'{ROOT}/results/{subj}_window_scan.json', 'w'), indent=1)
    print(res['median_r'])


def release_minus(subj, variant='sg'):
    """data/cache/<subj>_resp_diff.npy: released responses minus the re-created <variant> responses, z-scored per story, on
    <variant>'s stories. With variant sg (61-TR filter) this isolates the slow band (about 120-240 s periods) that the
    release's 121-TR filter keeps and the 61-TR filter removes."""
    idx = json.load(open(f'{ROOT}/data/cache/{subj}_resp_{variant}_index.json'))
    R = np.load(f'{ROOT}/data/cache/{subj}_resp.npy', mmap_mode='r')
    ridx = json.load(open(f'{ROOT}/data/cache/{subj}_resp_index.json'))
    S = np.load(f'{ROOT}/data/cache/{subj}_resp_{variant}.npy', mmap_mode='r')
    out = np.zeros(S.shape, np.float32)
    for s, (a, b) in idx.items():
        ra, rb = ridx[s]
        d = np.asarray(R[ra:rb], np.float64) - S[a:b]
        out[a:b] = (d - d.mean(0)) / (d.std(0) + 1e-6)
    np.save(f'{ROOT}/data/cache/{subj}_resp_diff.npy', out)
    json.dump(idx, open(f'{ROOT}/data/cache/{subj}_resp_diff_index.json', 'w'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', default='UTS03'); ap.add_argument('--jobs', type=int, default=48)
    ap.add_argument('--only', default=''); ap.add_argument('--assemble', action='store_true')
    ap.add_argument('--variants', default='sg121,lin,sg')
    ap.add_argument('--scan_window', action='store_true', help='match to the release vs filter window length')
    ap.add_argument('--release_minus', default='', help='write <subj>_resp_diff = release minus this variant')
    a = ap.parse_args()
    if a.scan_window:
        scan_window(a.subj)
    elif a.release_minus:
        release_minus(a.subj, a.release_minus)
    elif a.assemble:
        assemble(a.subj, a.variants.split(','))
    else:
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', '2')
        stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{a.subj}') if s.endswith('.hf5'))
        runs = find_runs(a.subj)
        missing = [s for s in stories if s not in runs]
        print(f'{len(stories)} stories, {len(missing)} without a raw run: {missing}', flush=True)
        todo = [(a.subj, s, runs[s][0]) for s in stories if s in runs and (not a.only or s == a.only)]
        if a.only:
            print(process(todo[0]), flush=True)
        else:
            from multiprocessing import Pool
            with Pool(a.jobs) as p:
                for r in p.imap_unordered(process, todo):
                    print(r, flush=True)
