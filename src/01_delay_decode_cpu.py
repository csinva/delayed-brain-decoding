"""Delayed decoding on the Huth/LeBel dataset (ds003020).

Question: does the current brain recording carry information about what was heard d TRs ago,
beyond what the *current* text already predicts about it?

"Now" = response row t.  Inputs available at "now":
  text_C : sentence embeddings of the C most recent non-overlapping 3-TR chunks ending at t+3
           (covers rows [t-3C+1, t+3]; includes the +3 lookahead the brain lags can partially see)
  brain  : PCA-reduced BOLD at rows t+1..t+4 (standard HRF lags)
  brainshift : same, but brain rows circularly shifted by half the story within the same story
               (control: keeps story-level info, destroys time-locking)
Target for delay d: embedding of the 3-TR chunk ending at row t-d  (words in rows [t-d-2, t-d]).
All delays use the same sample rows (t >= DMAX), so curves are comparable across delays.
Ridge, hyperparameters (alpha, block scale) chosen per delay on held-out training stories.
"""
import argparse, gzip, json, os, pickle, time
import h5py
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELAYS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
LAGS = [1, 2, 3, 4]
P_TXT = 256


def load_brain(subj, stories):
    Y = {}
    for s in stories:
        with h5py.File(f'{ROOT}/data/preprocessed_data/{subj}/{s}.hf5') as f:
            y = f['data'][:].astype(np.float32)
        y = np.nan_to_num(y)
        Y[s] = y
    return Y


def ridge_eig(X):
    XtX = torch.from_numpy(X.T @ X).double()
    L, V = torch.linalg.eigh(XtX)
    return L.clamp(min=0).numpy(), V.numpy()


def ridge_predict(L, V, X, Ytr, Xte, alphas):
    """Return list of predictions for Xte for each alpha. W = V diag(1/(L+a)) V^T X^T Y."""
    XtY = V.T @ (X.T @ Ytr)  # (d, k)
    XteV = Xte @ V
    return [XteV @ (XtY / (L + a)[:, None]) for a in alphas]


def r2(pred, Y, mu):
    return 1 - ((Y - pred) ** 2).sum() / ((Y - mu) ** 2).sum()


def ident(pred, Ycand, true_idx, excl=2):
    """percentile rank of the true target among candidates (excluding overlapping neighbours)."""
    p = pred - pred.mean(1, keepdims=True); p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-9
    c = Ycand - Ycand.mean(1, keepdims=True); c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    S = p @ c.T  # (n, ncand)
    out = []
    for i, ti in enumerate(true_idx):
        idx = np.arange(len(c))
        mask = (np.abs(idx - ti) > excl)
        out.append((S[i, mask] < S[i, ti]).mean())
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', default='UTS03')
    ap.add_argument('--npc', type=int, default=1024)
    ap.add_argument('--nfolds', type=int, default=5)
    ap.add_argument('--dmax', type=int, default=60)
    ap.add_argument('--threads', type=int, default=40)
    ap.add_argument('--Cs', default='2,4,8')
    ap.add_argument('--tag', default='v1', help='experiment tag: output results/<subj>_<tag>_delay.json.gz')
    ap.add_argument('--textwin', action='store_true', help='text baseline also gets whole-window contextual embedding')
    ap.add_argument('--tavg', type=int, default=1, help='target = mean of this many 3-TR chunk embeddings (gist)')
    ap.add_argument('--vox', type=int, default=0, help='if >0, keep top-N voxels by text encoding perf before PCA')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    Cs = [int(c) for c in args.Cs.split(',')]
    delays = [d for d in DELAYS if d <= args.dmax]
    rng = np.random.default_rng(0)

    txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
    twin = pickle.load(open(f'{ROOT}/data/textwin_feats.pkl', 'rb')) if args.textwin else None
    stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{args.subj}') if s.endswith('.hf5'))
    stories = [s for s in stories if s in txt]
    t0 = time.time()
    Yb = load_brain(args.subj, stories)
    for s in stories:
        assert Yb[s].shape[0] == txt[s]['nresp'], (s, Yb[s].shape, txt[s]['nresp'])
    print(f'{args.subj}: {len(stories)} stories, V={Yb[stories[0]].shape[1]}, load {time.time()-t0:.0f}s', flush=True)

    # sample rows per story
    rows = {}
    for s in stories:
        n = txt[s]['nresp']
        rows[s] = np.arange(max(args.dmax, args.dmax + 3 * (args.tavg - 1) - 5), n - max(LAGS))
    perm = rng.permutation(len(stories))
    folds = [[stories[i] for i in perm[f::args.nfolds]] for f in range(args.nfolds)]

    results = []  # per (fold, story, model, delay) metrics
    for fi, test_st in enumerate(folds):
        train_st = [s for s in stories if s not in test_st]
        # inner validation split (20% of training stories)
        ip = rng.permutation(len(train_st))
        nval = max(2, len(train_st) // 5)
        val_st = [train_st[i] for i in ip[:nval]]
        itr_st = [train_st[i] for i in ip[nval:]]

        # --- text PCA (fit on train stories) ---
        Etr = np.concatenate([txt[s]['E'] for s in train_st])
        emu = Etr.mean(0)
        _, _, Vt = np.linalg.svd(Etr - emu, full_matrices=False)
        Wt = Vt[:P_TXT].T
        Ep = {s: (txt[s]['E'] - emu) @ Wt for s in stories}  # rows indexed from row0=-5

        # --- optional voxel selection by encoding performance (inner-train -> val, train stories only) ---
        t1 = time.time()
        sel = slice(None)
        if args.vox > 0:
            def encX(s):
                r = np.arange(txt[s]['nresp']) + 5
                return np.concatenate([Ep[s][r - l] for l in LAGS], 1)
            Xi = np.concatenate([encX(s) for s in itr_st]); Xv = np.concatenate([encX(s) for s in val_st])
            Yi = np.concatenate([Yb[s] for s in itr_st]); Yv = np.concatenate([Yb[s] for s in val_st])
            L, V = ridge_eig(Xi)
            XtYV = V.T @ (Xi.T @ Yi)
            XvV = Xv @ V
            Yv_c = (Yv - Yv.mean(0)) / (Yv.std(0) + 1e-6)
            bestc, besta = None, None
            for a in np.logspace(1, 5, 9):
                P = XvV @ (XtYV / (L + a)[:, None])
                P = (P - P.mean(0)) / (P.std(0) + 1e-6)
                c = (P * Yv_c).mean(0)
                if bestc is None or c.mean() > bestc.mean():
                    bestc, besta = c, a
            sel = np.argsort(-bestc)[:args.vox]
            print(f' fold {fi}: voxel sel alpha={besta:.0f} mean r={bestc.mean():.3f}, top{args.vox} r>={bestc[sel].min():.3f} ({time.time()-t1:.0f}s)', flush=True)
            del Yi, Yv, Yv_c, P
        # --- brain PCA (fit on train stories) ---
        Ytr = torch.from_numpy(np.concatenate([Yb[s][:, sel] for s in train_st]))
        U, S, Vb = torch.svd_lowrank(Ytr, q=args.npc, niter=3)
        Vb = Vb.numpy()
        del Ytr, U
        Zb = {s: Yb[s][:, sel] @ Vb for s in stories}
        print(f' fold {fi}: brain PCA {time.time()-t1:.0f}s, var top10 {S[:10].numpy().round(0)}', flush=True)

        def feats(s, kind, C=None):
            r = rows[s]
            o = -txt[s]['row0']
            if kind == 'win':
                return (twin[s][C][r + o] - emu) @ Wt
            if kind == 'text':
                ends = [3 - 3 * c for c in range(C)]
                return np.concatenate([Ep[s][r + e + o] for e in ends], 1)
            Z = Zb[s]
            n = Z.shape[0]
            if kind == 'brainshift':
                Z = np.roll(Z, n // 2, axis=0)
            return np.concatenate([Z[r + l] for l in LAGS], 1)

        def target(s):
            r = rows[s]; o = -txt[s]['row0']
            # target = mean embedding of tavg consecutive non-overlapping 3-TR chunks ending at row t-d
            return np.concatenate([np.mean([Ep[s][r - d - 3 * j + o] for j in range(args.tavg)], 0)
                                   for d in delays], 1)  # (n, nd*P_TXT)

        def build(sts, kind, C=None):
            return np.concatenate([feats(s, kind, C) for s in sts]).astype(np.float64)

        Tg = {s: target(s) for s in stories}
        Ytr_t = np.concatenate([Tg[s] for s in train_st]); Yitr = np.concatenate([Tg[s] for s in itr_st])
        Yval = np.concatenate([Tg[s] for s in val_st])
        mu_tr = Ytr_t.mean(0); mu_itr = Yitr.mean(0)

        # feature blocks: standardize with train stats, scale each block to unit total variance
        blocks = {}
        for C in Cs:
            blocks[f'text{C}'] = ('text', C)
            if args.textwin:
                blocks[f'win{C}'] = ('win', C)
        blocks['brain'] = ('brain', None)
        if not args.textwin:
            blocks['brainshift'] = ('brainshift', None)
        stats = {}
        cache = {}
        for name, (kind, C) in blocks.items():
            for split, sts in [('itr', itr_st), ('train', train_st)]:
                X = build(sts, kind, C)
                if split == 'itr':
                    m, sd = X.mean(0), X.std(0) + 1e-6
                    stats[(name, 'itr')] = (m, sd)
                else:
                    m, sd = X.mean(0), X.std(0) + 1e-6
                    stats[(name, 'train')] = (m, sd)
                cache[(name, split)] = (X - m) / sd / np.sqrt(X.shape[1])
            for split, sts, ref in [('val', val_st, 'itr'), ('test', test_st, 'train')]:
                m, sd = stats[(name, ref)]
                X = build(sts, kind, C)
                cache[(name, split)] = (X - m) / sd / np.sqrt(X.shape[1])
            # per-story test blocks
            m, sd = stats[(name, 'train')]
            for s in test_st:
                X = feats(s, kind, C).astype(np.float64)
                cache[(name, 'story', s)] = (X - m) / sd / np.sqrt(X.shape[1])

        models = {}
        for C in Cs:
            models[f'text{C}'] = [(f'text{C}', 1.0)] + ([(f'win{C}', 1.0)] if args.textwin else [])
        models['brain'] = [('brain', 1.0)]
        for C in Cs:
            for sc in [0.0625, 0.25, 0.5, 1, 2, 4]:
                tb = [(f'text{C}', 1.0)] + ([(f'win{C}', 1.0)] if args.textwin else [])
                models.setdefault(f'brain+text{C}', []).append(tb + [('brain', sc)])
                if not args.textwin:
                    models.setdefault(f'brainshift+text{C}', []).append(tb + [('brainshift', sc)])
        # normalize single-block entries into list-of-configs
        for k in list(models):
            if isinstance(models[k][0], tuple):
                models[k] = [models[k]]

        alphas = np.logspace(-4, 3, 22)
        nd, k = len(delays), P_TXT
        for mname, configs in models.items():
            t2 = time.time()
            best = [(-np.inf, None, None)] * nd  # per delay: (score, config idx, alpha)
            for ci, cfg in enumerate(configs):
                Xi = np.concatenate([cache[(b, 'itr')] * sc for b, sc in cfg], 1)
                Xv = np.concatenate([cache[(b, 'val')] * sc for b, sc in cfg], 1)
                L, V = ridge_eig(Xi)
                preds = ridge_predict(L, V, Xi, Yitr - mu_itr, Xv, alphas * L.mean() * 1e2)
                for ai, P in enumerate(preds):
                    P = P + mu_itr
                    for di in range(nd):
                        sl = slice(di * k, (di + 1) * k)
                        sc_ = r2(P[:, sl], Yval[:, sl], mu_itr[sl])
                        if sc_ > best[di][0]:
                            best[di] = (sc_, ci, ai)
            # refit on full train for each chosen config
            for ci in sorted(set(b[1] for b in best)):
                cfg = configs[ci]
                Xt = np.concatenate([cache[(b, 'train')] * sc for b, sc in cfg], 1)
                L, V = ridge_eig(Xt)
                dsel = [di for di in range(nd) if best[di][1] == ci]
                XtYV = V.T @ (Xt.T @ (Ytr_t - mu_tr))
                W = {}
                for di in dsel:
                    sl = slice(di * k, (di + 1) * k)
                    a = alphas[best[di][2]] * L.mean() * 1e2
                    W[di] = V @ (XtYV[:, sl] / (L + a)[:, None])
                for s in test_st:
                    Xs = np.concatenate([cache[(b, 'story', s)] * sc for b, sc in cfg], 1)
                    Ys = Tg[s]
                    for di in dsel:
                        sl = slice(di * k, (di + 1) * k)
                        P = Xs @ W[di] + mu_tr[sl]
                        d = delays[di]
                        # candidates: all target chunks of this story at this delay (same rows)
                        results.append(dict(subj=args.subj, fold=fi, story=s, model=mname, delay=d,
                                            r2=float(r2(P, Ys[:, sl], mu_tr[sl])),
                                            ident=ident(P, Ys[:, sl], np.arange(len(P))),
                                            n=len(P), cfg=ci, alpha_i=int(best[di][2]), val_r2=float(best[di][0])))
            print(f'  {mname}: {time.time()-t2:.0f}s  val r2 by delay: ' +
                  ' '.join(f'{delays[i]}:{best[i][0]:.3f}' for i in range(nd)), flush=True)
        with gzip.open(f'{ROOT}/results/{args.subj}_{args.tag}_delay.json.gz', 'wt') as fz:  # gzip: /data is nearly full
            json.dump(results, fz)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
