"""GPU / cached version of delay_decode.py (same experiment, same folds, same output format).

Speedups vs delay_decode.py:
  * responses cached once per subject as float32 .npy (no per-run float64 hf5 decode from NFS)
  * voxel selection + brain PCA cached per (subject, fold, vox, npc) and shared across experiments
  * all ridge algebra (Gram, eigh, alpha sweep, refit) on GPU in float64 (identical math)
  * validation R2 for all alphas x delays computed in a single batched pass
  * identification metric vectorised over samples and delays (no python loop)
See delay_decode.py for the scientific description of inputs / targets / models.
"""
import argparse, gzip, json, os, pickle, time
import h5py
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = f'{ROOT}/data/cache'
DELAYS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
LAGS = [1, 2, 3, 4]
P_TXT = 256
SCALES = [0.0625, 0.25, 0.5, 1, 2, 4]


def load_brain(subj, stories, resp=''):
    """float32 responses, cached as one contiguous .npy per subject. resp='sg' / 'lin': responses reprocessed from raw
    BOLD by src/05_reprocess_raw.py (re-created release / linear detrend only, no 120 s high-pass)."""
    os.makedirs(CACHE, exist_ok=True)
    sfx = f'_{resp}' if resp else ''
    f_npy, f_idx = f'{CACHE}/{subj}_resp{sfx}.npy', f'{CACHE}/{subj}_resp{sfx}_index.json'
    if resp:
        assert os.path.exists(f_npy), f'run src/05_reprocess_raw.py --subj {subj} --assemble first'
    if not os.path.exists(f_npy):
        ys = []
        for s in stories:
            with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as f:
                ys.append(np.nan_to_num(f['data'][:].astype(np.float32)))
        idx = {s: [int(o), int(o + y.shape[0])] for s, y, o in zip(stories, ys, np.cumsum([0] + [y.shape[0] for y in ys])[:-1])}
        np.save(f_npy + '.tmp.npy', np.concatenate(ys)); os.replace(f_npy + '.tmp.npy', f_npy)
        json.dump(idx, open(f_idx, 'w'))
    idx = json.load(open(f_idx))
    Y = np.load(f_npy)
    return {s: Y[a:b] for s, (a, b) in idx.items() if s in stories}


def simulate_brain(Yb, txt, stories, mode, dev, seed=0):
    """Leak test for the released preprocessing (2nd-order Savitzky-Golay detrend over 120 s, then per-story z-score;
    LeBel et al. 2023). Replaces the brain with a purely stimulus-evoked signal that holds no memory by construction:
    an encoding model (fit on all stories; it only generates data) predicts each voxel from the chunk embeddings 2 to 8 s
    before each row. modes:
      evoked          z-score(evoked)                               control: no detrend
      evoked_sg       z-score(evoked - SG(evoked))                  noise-free detrended evoked signal (upper bound)
      evoked_sg_noise z-score(evoked - SG(evoked) + Y[other story]) same with another story's real BOLD as noise
    SG = 2nd-order Savitzky-Golay over 61 TRs (120 s, the paper's description); the *_sg121_* modes use 121 TRs (240 s),
    the window that best reproduces the released responses (src/05_reprocess_raw.py).
    Any gain of this "brain" over text at delays past the text window comes from the preprocessing, not from memory."""
    from scipy.signal import savgol_filter
    E = np.concatenate([txt[s]['E'] for s in stories]); emu = E.mean(0)
    Wt = np.linalg.svd(E - emu, full_matrices=False)[2][:P_TXT].T

    def encX(s):  # rows -1..nresp-1 (chunk embeddings exist from row -5)
        Ep = (txt[s]['E'] - emu) @ Wt; o = -txt[s]['row0']
        r = np.arange(-1, txt[s]['nresp'])
        return np.concatenate([Ep[r + o - l] for l in LAGS], 1)
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(stories, len(stories) // 5, replace=False))
    fit = [s for s in stories if s not in hold]
    X = {s: encX(s) for s in stories}
    Xf = T(np.concatenate([X[s][1:] for s in fit]), dev); Xh = T(np.concatenate([X[s][1:] for s in hold]), dev)
    L, V = eig_gram(Xf); XfV, XhV = Xf @ V, Xh @ V
    alist = np.logspace(1, 5, 9); V_ = Yb[stories[0]].shape[1]; sc = np.zeros(len(alist))
    Yf = np.concatenate([Yb[s] for s in fit]); Yh = np.concatenate([Yb[s] for s in hold])
    for v0 in range(0, V_, 8192):
        B = XfV.T @ T(Yf[:, v0:v0 + 8192], dev); yh = T(Yh[:, v0:v0 + 8192], dev)
        for ai, a in enumerate(alist):
            P = XhV @ (B / (L + a)[:, None])
            sc[ai] += ((P - P.mean(0)) * (yh - yh.mean(0))).sum(0).div(P.std(0) * yh.std(0) * len(P) + 1e-9).sum().item()
    a = alist[sc.argmax()]
    Xa = T(np.concatenate([X[s][1:] for s in stories]), dev); La, Va = eig_gram(Xa)
    Ya = np.concatenate([Yb[s] for s in stories]); W = np.zeros((Xa.shape[1], V_), np.float32)
    for v0 in range(0, V_, 8192):
        W[:, v0:v0 + 8192] = (Va @ ((Va.T @ (Xa.T @ T(Ya[:, v0:v0 + 8192], dev))) / (La + a)[:, None])).cpu().numpy()
    del Yf, Yh, Ya
    print(f' sim {mode}: generator alpha={a:.0f}, mean held-out voxel r={sc.max() / V_:.3f}', flush=True)
    perm = rng.permutation(len(stories))
    while (perm == np.arange(len(stories))).any():
        perm = rng.permutation(len(stories))
    other = {s: stories[j] for s, j in zip(stories, perm)}
    out = {}
    for s in stories:
        ev = X[s].astype(np.float32) @ W                     # rows -1..nresp-1
        if mode != 'evoked':
            n = txt[s]['nresp']  # raw scan = rows -10..n+9 (10 TRs trimmed each side): pad by edge values, detrend, crop
            full = np.concatenate([np.repeat(ev[:1], 9, 0), ev, np.repeat(ev[-1:], 10, 0)])
            w = 121 if 'sg121' in mode else 61
            ev = (full - savgol_filter(full, min(w, len(full) - 1 + len(full) % 2), 2, axis=0))[10:10 + n]
        else:
            ev = ev[1:]
        if mode.endswith('_noise'):
            ev = ev + np.resize(Yb[other[s]], ev.shape)
        out[s] = ((ev - ev.mean(0)) / (ev.std(0) + 1e-6)).astype(np.float32)
    return out


def T(x, dev):
    return torch.as_tensor(x, dtype=torch.float64, device=dev)


def eig_gram(X):
    L, V = torch.linalg.eigh(X.T @ X)
    return L.clamp(min=0), V


def ident_batch(P, Y, excl=2):
    """P, Y: (n, nd, k) tensors. Returns (nd,) mean percentile rank of the true target among
    same-delay candidates in this story, excluding the +-excl overlapping neighbours."""
    def z(x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    p, c = z(P).transpose(0, 1), z(Y).transpose(0, 1)  # (nd, n, k)
    S = p @ c.transpose(1, 2)  # (nd, n, n)
    n = S.shape[1]
    ii = torch.arange(n, device=S.device)
    mask = ((ii[:, None] - ii[None, :]).abs() > excl).to(S.dtype)  # (n, n)
    diag = S.diagonal(dim1=1, dim2=2)  # (nd, n)
    beats = ((S < diag[..., None]).to(S.dtype) * mask).sum(-1) / mask.sum(-1)
    return beats.mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', default='UTS03')
    ap.add_argument('--npc', type=int, default=1024)
    ap.add_argument('--nfolds', type=int, default=5)
    ap.add_argument('--dmax', type=int, default=60)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--Cs', default='2,4,8')
    ap.add_argument('--tag', default='v1', help='experiment tag: output results/<subj>_<tag>_delay.json.gz')
    ap.add_argument('--textwin', action='store_true')
    ap.add_argument('--tavg', type=int, default=1)
    ap.add_argument('--vox', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--folds', default='', help='comma list of folds to run (default all)')
    ap.add_argument('--featsplit', type=int, default=0, help='hold out this many stories (fixed seed) used only to fit voxel '
                    'selection, brain PCA and text PCA; they never enter decoder training or testing. 0 = fit those per fold on its training stories')
    ap.add_argument('--resp', default='', help="'' released .hf5 responses; 'sg' / 'lin' reprocessed from raw (05_reprocess_raw.py)")
    ap.add_argument('--sim', default='', help='leak test: replace the brain by a simulated evoked signal (see simulate_brain)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    Cs = [int(c) for c in args.Cs.split(',')]
    delays = [d for d in DELAYS if d <= args.dmax]
    nd, k = len(delays), P_TXT
    rng = np.random.default_rng(0)
    timing = {}

    def tick(key, t):
        timing[key] = timing.get(key, 0) + time.time() - t

    txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
    twin = pickle.load(open(f'{ROOT}/data/textwin_feats.pkl', 'rb')) if args.textwin else None
    stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{args.subj}') if s.endswith('.hf5'))
    stories = [s for s in stories if s in txt]
    t0 = time.time()
    Yb = load_brain(args.subj, stories, args.resp)
    stories = [s for s in stories if s in Yb]  # reprocessed responses leave out stories that failed validation
    for s in stories:
        assert Yb[s].shape[0] == txt[s]['nresp']
    if args.sim:
        Yb = simulate_brain(Yb, txt, stories, args.sim, dev)
    tick('load', t0)
    print(f'{args.subj}: {len(stories)} stories, V={Yb[stories[0]].shape[1]}, load {time.time()-t0:.0f}s, device {dev}', flush=True)

    rows = {s: np.arange(max(args.dmax, args.dmax + 3 * (args.tavg - 1) - 5), txt[s]['nresp'] - max(LAGS)) for s in stories}
    feat_st = []
    if args.featsplit:
        feat_st = sorted(np.random.default_rng(1000).choice(stories, args.featsplit, replace=False).tolist())
        stories = [s for s in stories if s not in feat_st]
        print(f' feature stories (held out from the analysis): {feat_st}', flush=True)
    perm = rng.permutation(len(stories))
    folds = [[stories[i] for i in perm[f::args.nfolds]] for f in range(args.nfolds)]
    run_folds = [int(f) for f in args.folds.split(',')] if args.folds else range(args.nfolds)

    results = []
    for fi, test_st in enumerate(folds):
        train_st = [s for s in stories if s not in test_st]
        ip = rng.permutation(len(train_st))  # consume rng identically to delay_decode.py
        if fi not in run_folds:
            continue
        nval = max(2, len(train_st) // 5)
        val_st = [train_st[i] for i in ip[:nval]]
        itr_st = [train_st[i] for i in ip[nval:]]
        # stories used to learn the feature maps (text PCA, voxel selection, brain PCA): the fold's training stories,
        # or with --featsplit a fixed held-out set that the decoder never sees
        fst = feat_st or train_st
        fval = fst[:max(2, len(fst) // 5)] if feat_st else val_st
        fitr = [s for s in fst if s not in fval] if feat_st else itr_st
        tf = time.time()

        Etr = np.concatenate([txt[s]['E'] for s in fst])
        emu = Etr.mean(0)
        _, _, Vt = np.linalg.svd(Etr - emu, full_matrices=False)
        Wt = Vt[:P_TXT].T
        Ep = {s: (txt[s]["E"] - emu) @ Wt for s in stories + feat_st}

        # ---------- voxel selection + PCA (cached, shared across experiments) ----------
        t1 = time.time()
        fcache = (f'{CACHE}/{args.subj}_feat{args.featsplit}' if feat_st else f'{CACHE}/{args.subj}_nf{args.nfolds}_f{fi}') + \
            f'_vox{args.vox}_npc{args.npc}{"_sim" + args.sim if args.sim else ""}{"_resp" + args.resp if args.resp else ""}.npz'
        if os.path.exists(fcache):
            z = np.load(fcache); sel, Vb = z['sel'], z['Vb']
            if sel.size == 0: sel = slice(None)
            print(f' fold {fi}: loaded voxel-sel/PCA cache', flush=True)
        else:
            sel = slice(None)
            if args.vox > 0:
                def encX(s):
                    r = np.arange(txt[s]['nresp']) + 5
                    return np.concatenate([Ep[s][r - l] for l in LAGS], 1)
                Xi = T(np.concatenate([encX(s) for s in fitr]), dev); Xv = T(np.concatenate([encX(s) for s in fval]), dev)
                L, V = eig_gram(Xi)
                XiV, XvV = Xi @ V, Xv @ V
                Yi_all = np.concatenate([Yb[s] for s in fitr]); Yv_all = np.concatenate([Yb[s] for s in fval])
                alist = np.logspace(1, 5, 9)
                corr = np.zeros((len(alist), Yi_all.shape[1]))
                for v0 in range(0, Yi_all.shape[1], 4096):  # voxel chunks keep GPU memory small (shared GPUs)
                    Yi = T(Yi_all[:, v0:v0 + 4096], dev); Yv = T(Yv_all[:, v0:v0 + 4096], dev)
                    B = XiV.T @ Yi
                    Yv = (Yv - Yv.mean(0)) / (Yv.std(0, unbiased=False) + 1e-6)
                    for ai, a in enumerate(alist):
                        P = XvV @ (B / (L + a)[:, None])
                        P = (P - P.mean(0)) / (P.std(0, unbiased=False) + 1e-6)
                        corr[ai, v0:v0 + 4096] = (P * Yv).mean(0).cpu().numpy()
                    del Yi, Yv, B, P
                ai = corr.mean(1).argmax(); bestc = corr[ai]
                sel = np.sort(np.argsort(-bestc)[:args.vox])
                print(f' fold {fi}: voxel sel alpha={alist[ai]:.0f} mean r={bestc.mean():.3f}, top{args.vox} r>={np.sort(bestc)[-args.vox]:.3f} ({time.time()-t1:.0f}s)', flush=True)
                del Yi_all, Yv_all
            Ytr_np = np.concatenate([Yb[s][:, sel] for s in fst])
            pca_dev = dev if Ytr_np.nbytes < 3e9 else torch.device('cpu')  # all-voxel PCA too big for spare GPU memory
            torch.manual_seed(fi)
            Ytr = torch.as_tensor(Ytr_np, device=pca_dev)
            _, S, Vb = torch.svd_lowrank(Ytr, q=args.npc, niter=3)
            Vb = Vb.cpu().numpy(); del Ytr, Ytr_np
            np.savez(fcache, sel=np.array([] if isinstance(sel, slice) else sel), Vb=Vb)
        Zb = {s: Yb[s][:, sel] @ Vb for s in stories}
        tick('voxsel+pca', t1)
        print(f' fold {fi}: brain features ready {time.time()-t1:.0f}s', flush=True)

        # ---------- feature blocks ----------
        t1 = time.time()

        def feats(s, kind, C=None):
            r = rows[s]; o = -txt[s]['row0']
            if kind == 'win':
                return (twin[s][C][r + o] - emu) @ Wt
            if kind == 'text':
                return np.concatenate([Ep[s][r + 3 - 3 * c + o] for c in range(C)], 1)
            Z = Zb[s]
            if kind == 'brainshift':
                Z = np.roll(Z, Z.shape[0] // 2, axis=0)
            return np.concatenate([Z[r + l] for l in LAGS], 1)

        def target(s):
            r = rows[s]; o = -txt[s]['row0']
            return np.concatenate([np.mean([Ep[s][r - d - 3 * j + o] for j in range(args.tavg)], 0) for d in delays], 1)

        Tg = {s: target(s) for s in stories}
        Ytr_t = T(np.concatenate([Tg[s] for s in train_st]), dev)
        Yitr = T(np.concatenate([Tg[s] for s in itr_st]), dev)
        Yval = T(np.concatenate([Tg[s] for s in val_st]), dev)
        mu_tr, mu_itr = Ytr_t.mean(0), Yitr.mean(0)
        sst_val = ((Yval - mu_itr) ** 2).reshape(-1, nd, k).sum((0, 2))  # (nd,)

        blocks = {f'text{C}': ('text', C) for C in Cs}
        if args.textwin:
            blocks.update({f'win{C}': ('win', C) for C in Cs})
        blocks['brain'] = ('brain', None)
        if not args.textwin:
            blocks['brainshift'] = ('brainshift', None)
        cache = {}  # CPU float64, moved to GPU per config
        for name, (kind, C) in blocks.items():
            per = {s: feats(s, kind, C).astype(np.float64) for s in stories}
            for split, sts in [('itr', itr_st), ('train', train_st)]:
                X = np.concatenate([per[s] for s in sts])
                m, sd = X.mean(0), X.std(0) + 1e-6
                cache[(name, split)] = (X - m) / sd / np.sqrt(X.shape[1])
                if split == 'itr':
                    cache[(name, 'val')] = (np.concatenate([per[s] for s in val_st]) - m) / sd / np.sqrt(X.shape[1])
                else:
                    for s in test_st:
                        cache[(name, 'story', s)] = (per[s] - m) / sd / np.sqrt(X.shape[1])
        tick('features', t1)

        models = {}
        tb = lambda C: [(f'text{C}', 1.0)] + ([(f'win{C}', 1.0)] if args.textwin else [])
        for C in Cs:
            models[f'text{C}'] = [tb(C)]
        models['brain'] = [[('brain', 1.0)]]
        for C in Cs:
            models[f'brain+text{C}'] = [tb(C) + [('brain', sc)] for sc in SCALES]
            if not args.textwin:
                models[f'brainshift+text{C}'] = [tb(C) + [('brainshift', sc)] for sc in SCALES]

        alphas = np.logspace(-4, 3, 22)
        # Block-Gram caching: for a config [(b1,s1),(b2,s2),...] the Gram of the scaled concat is
        # [[s_i s_j X_i^T X_j]] and X^T Y = [s_i X_i^T Y], so Grams / cross-products are computed once per fold.
        G = {}; XY = {}
        gval = {name: T(cache[(name, 'val')], dev) for name in blocks}  # small; resident on GPU

        class _GB(dict):  # itr/train blocks are streamed to the GPU only for one-time Gram / X^T Y products
            def __getitem__(self, key):
                name, sp = key
                return gval[name] if sp == 'val' else T(cache[(name, sp)], dev)
        gb = _GB()
        Yc = {'itr': Yitr - mu_itr, 'train': Ytr_t - mu_tr}

        def gram(cfg, sp):
            rows_ = []
            for a, sa in cfg:
                row = []
                for b, sb in cfg:
                    if (sp, a, b) in G:
                        g = G[(sp, a, b)]
                    elif (sp, b, a) in G:
                        g = G[(sp, b, a)].T
                    else:
                        Xa = gb[(a, sp)]
                        g = G[(sp, a, b)] = Xa.T @ (Xa if a == b else gb[(b, sp)])
                        del Xa
                    row.append(g * (sa * sb))
                rows_.append(torch.cat(row, 1))
            return torch.cat(rows_, 0)

        def xty(cfg, sp):
            for a, _ in cfg:
                if (sp, a) not in XY:
                    XY[(sp, a)] = gb[(a, sp)].T @ Yc[sp]
            return torch.cat([XY[(sp, a)] * sa for a, sa in cfg], 0)

        def xV(cfg, V, getter):
            out, o = 0, 0
            for a, sa in cfg:
                Xa = getter(a); d = Xa.shape[1]
                out = out + (Xa * sa) @ V[o:o + d]; o += d
            return out

        for mname, configs in models.items():
            t2 = time.time()
            best_sc = torch.full((nd,), -np.inf, dtype=torch.float64, device=dev)
            best_ci = torch.zeros(nd, dtype=torch.long, device=dev); best_ai = torch.zeros(nd, dtype=torch.long, device=dev)
            Rv = Yval - mu_itr
            for ci, cfg in enumerate(configs):
                Lm, V = torch.linalg.eigh(gram(cfg, 'itr')); Lm = Lm.clamp(min=0)
                B = V.T @ xty(cfg, 'itr'); XvV = xV(cfg, V, lambda a: gb[(a, 'val')])
                for ai, a in enumerate(alphas * Lm.mean().item() * 1e2):
                    P = XvV @ (B / (Lm + a)[:, None])
                    sc_ = 1 - ((Rv - P) ** 2).reshape(-1, nd, k).sum((0, 2)) / sst_val
                    better = sc_ > best_sc
                    best_sc = torch.where(better, sc_, best_sc)
                    best_ci = torch.where(better, torch.full_like(best_ci, ci), best_ci)
                    best_ai = torch.where(better, torch.full_like(best_ai, ai), best_ai)
            best_sc, best_ci, best_ai = best_sc.cpu().numpy(), best_ci.cpu().numpy(), best_ai.cpu().numpy()
            for ci in sorted(set(best_ci.tolist())):
                cfg = configs[ci]
                Lm, V = torch.linalg.eigh(gram(cfg, 'train')); Lm = Lm.clamp(min=0)
                B = V.T @ xty(cfg, 'train')
                dsel = [di for di in range(nd) if best_ci[di] == ci]
                avec = torch.tensor([alphas[best_ai[di]] for di in range(nd)], dtype=torch.float64, device=dev) * Lm.mean() * 1e2
                Wd = V @ (B / (Lm[:, None] + avec.repeat_interleave(k)[None, :]))
                for s in test_st:
                    Xs = T(np.concatenate([cache[(b, 'story', s)] * sc for b, sc in cfg], 1), dev)
                    Ys = T(Tg[s], dev)
                    P = (Xs @ Wd + mu_tr).reshape(-1, nd, k); Yr = Ys.reshape(-1, nd, k)
                    r2s = 1 - ((Yr - P) ** 2).sum((0, 2)) / ((Yr - mu_tr.reshape(nd, k)) ** 2).sum((0, 2))
                    ids = ident_batch(P, Yr)
                    r2s, ids = r2s.cpu().numpy(), ids.cpu().numpy()
                    for di in dsel:
                        results.append(dict(subj=args.subj, fold=fi, story=s, model=mname, delay=delays[di],
                                            r2=float(r2s[di]), ident=float(ids[di]), n=int(P.shape[0]), cfg=int(ci),
                                            alpha_i=int(best_ai[di]), val_r2=float(best_sc[di])))
            torch.cuda.synchronize(dev) if dev.type == 'cuda' else None
            tick('ridge', t2)
            print(f'  {mname}: {time.time()-t2:.1f}s  val r2: ' + ' '.join(f'{delays[i]}:{best_sc[i]:.3f}' for i in range(nd)), flush=True)
        del gb, gval, G, XY, Yc
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        print(f' fold {fi} total {time.time()-tf:.0f}s; cumulative timing ' + json.dumps({a: round(b) for a, b in timing.items()}), flush=True)
        with gzip.open(f'{ROOT}/results/{args.subj}_{args.tag}_delay.json.gz', 'wt') as fz:  # gzip: /data is nearly full
            json.dump(results, fz)
    print('done', round(time.time() - t0), json.dumps({a: round(b) for a, b in timing.items()}))


if __name__ == '__main__':
    main()
