"""Decode long-window averages of past story content from the current brain response, against a text baseline.

Iteration 2 of 01_delay_decode.py (same GPU / block-Gram ridge, same CV over stories). Differences:
  * targets: the mean over a past window of W rows ending at row t-d of a per-chunk feature F, for W in --wins and d in --delays.
    F = 'emb' (all-mpnet-base-v2 chunk embedding, 256 PCs) or 'qa' (40 QA-Emb-style yes/no answers, data/qa_feats.pkl,
    z-scored on training stories). Averaging over long windows targets slow content that the brain may hold.
  * text baseline: the C most recent chunks (rows [t-3C+4, t+3]) as mpnet PCs plus their QA answers.
  * --brain resid: before voxel selection's PCA, regress the response predicted from the current text (lagged
    mpnet encoding model fit on training stories) out of each selected voxel, so brain PCs describe the non-stimulus state.
  * nulls that use the random assignment of stories: 'brainmm' pairs each story's text and targets with the brain of a
    different story from the same split (a derangement; rows tiled to length), so any gain over text is overfitting or
    selection bias; 'brainshift' rolls the brain by half the story as before. --seed reshuffles stories into folds.
  * identification excludes candidates whose target window overlaps the true one (|dt| <= W + 2 rows).
Output: results/<subj>_<tag>_long.json.gz (one row per story, model, window, delay).
  .venv/bin/python -I src/03_long_decode.py --subj UTS03 --target qa --tag qa --device cuda:0
"""
import argparse, gzip, importlib, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
dd = importlib.import_module('01_delay_decode')
load_brain, T, eig_gram = dd.load_brain, dd.T, dd.eig_gram
ROOT, CACHE = dd.ROOT, dd.CACHE
LAGS, P_TXT, SCALES = dd.LAGS, dd.P_TXT, dd.SCALES


def ident_excl(P, Y, excl):
    def z(x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    p, c = z(P).transpose(0, 1), z(Y).transpose(0, 1)
    S = p @ c.transpose(1, 2)
    ii = torch.arange(S.shape[1], device=S.device)
    mask = ((ii[:, None] - ii[None, :]).abs() > excl).to(S.dtype)
    ok = mask.sum(-1) > 0
    beats = ((S < S.diagonal(dim1=1, dim2=2)[..., None]).to(S.dtype) * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return (beats * ok).sum(1) / ok.sum().clamp(min=1)


def derange(sts, rng):
    while True:
        p = rng.permutation(len(sts))
        if (p != np.arange(len(sts))).all():
            return {s: sts[j] for s, j in zip(sts, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', default='UTS03')
    ap.add_argument('--target', default='emb', choices=['emb', 'qa'])
    ap.add_argument('--wins', default='3,15,30', help='target window lengths in rows (TR = 2 s)')
    ap.add_argument('--delays', default='0,3,6,9,12,15,20,25,30,40,50,60', help='rows from t back to the window end; negative = '
                    'future windows (pass as --delays=-45,-30)')
    ap.add_argument('--t0', type=int, default=90, help='first row used as "now" (same samples for every target)')
    ap.add_argument('--Cs', default='2,4,8')
    ap.add_argument('--brain', default='raw', choices=['raw', 'resid'])
    ap.add_argument('--vox', type=int, default=10000)
    ap.add_argument('--npc', type=int, default=1024)
    ap.add_argument('--nfolds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0, help='story-to-fold shuffle (0 = folds of 01_delay_decode.py)')
    ap.add_argument('--tag', default='long')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--folds', default='')
    ap.add_argument('--featsplit', type=int, default=0, help='hold out this many stories (fixed seed) used only to fit text PCA, QA '
                    'scaling, voxel selection, residual encoding model and brain PCA; never used by the decoder (see 01_delay_decode.py)')
    ap.add_argument('--resp', default='', help="'' released responses; 'sg' / 'lin' reprocessed from raw (05_reprocess_raw.py)")
    ap.add_argument('--sim', default='', help='leak test: simulated evoked brain (01_delay_decode.simulate_brain)')
    ap.add_argument('--qtarget', default='', help='QA targets: only these question indices (comma list); the text baseline keeps all 40')
    ap.add_argument('--perq', action='store_true', help='also store per-story Pearson r of every target dimension (e.g. each QA question)')
    ap.add_argument('--voxsel', default='enc', choices=['enc', 'past'], help="voxel selection: 'enc' = best predicted by the current text "
                    "(2-8 s before); 'past' = residual (after the current-text encoding model) best predicted by QA answers averaged over 30 s windows "
                    "ending 12, 40 and 60 s before; both fit on the feature stories only")
    ap.add_argument('--subjs', default='', help='multi-subject decoder, e.g. UTS01,UTS02,UTS03: every subject heard the same stories, so the brain '
                    'block concatenates each subject\'s PCs (own voxel selection, residual model and PCA) and reduces them by a joint PCA fit on the '
                    'feature stories (spatial only; no time mixing). Results are labelled ALL3 (or UTS0Xm for one subject on the same split). Needs --featsplit.')
    args = ap.parse_args()
    dev = torch.device(args.device)
    Cs = [int(c) for c in args.Cs.split(',')]
    wins = [int(w) for w in args.wins.split(',')]; delays = [int(d) for d in args.delays.split(',')]
    tcfg = [(w, d) for w in wins for d in delays]
    nd = len(tcfg)
    assert args.t0 >= max(delays) + max(wins) - 1 - 5
    rng = np.random.default_rng(args.seed)
    timing = {}

    def tick(key, t):
        timing[key] = timing.get(key, 0) + time.time() - t

    txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
    qa = pickle.load(open(f'{ROOT}/data/qa_feats.pkl', 'rb'))['A']
    stories = sorted(s[:-4] for s in os.listdir(f'{ROOT}/data/preprocessed_data/{(args.subjs or args.subj).split(",")[0]}') if s.endswith('.hf5'))
    stories = [s for s in stories if s in txt]
    t0 = time.time()
    subjs = args.subjs.split(',') if args.subjs else [args.subj]
    if args.subjs:
        assert args.featsplit and not args.sim
        args.subj = 'ALL3' if len(subjs) == 3 else '_'.join(subjs) + 'm'  # one subject: same stories and split as ALL3 (matched control)
    Ybs = {u: load_brain(u, stories, args.resp) for u in subjs}
    stories = [s for s in stories if all(s in Ybs[u] for u in subjs)]  # reprocessed responses leave out stories that failed validation
    if args.sim:
        Ybs[subjs[0]] = dd.simulate_brain(Ybs[subjs[0]], txt, stories, args.sim, dev)
    tick('load', t0)
    print(f'{args.subj}: {len(stories)} stories, target {args.target}, brain {args.brain}, seed {args.seed}, {nd} target configs, device {dev}', flush=True)
    fut = max(0, -min(delays))  # negative delays = target windows in the future (a check for filters that mix in later BOLD)
    rows = {s: np.arange(args.t0, txt[s]['nresp'] - max(LAGS) - fut) for s in stories}
    feat_st = []
    if args.featsplit:  # same held-out feature stories as 01_delay_decode.py --featsplit
        feat_st = sorted(np.random.default_rng(1000).choice(stories, args.featsplit, replace=False).tolist())
        stories = [s for s in stories if s not in feat_st]
        print(f' feature stories (held out from the analysis): {feat_st}', flush=True)
    perm = rng.permutation(len(stories))
    folds = [[stories[i] for i in perm[f::args.nfolds]] for f in range(args.nfolds)]
    run_folds = [int(f) for f in args.folds.split(',')] if args.folds else range(args.nfolds)
    results = []
    for fi, test_st in enumerate(folds):
        train_st = [s for s in stories if s not in test_st]
        ip = rng.permutation(len(train_st))
        mm = {**derange(train_st, rng), **derange(test_st, rng)}  # null pairing, never across train / test
        fpart = f'{ROOT}/results/partial/{args.subj}_{args.tag}_f{fi}.json'  # per-fold results: reruns resume
        if fi not in run_folds:
            continue
        if os.path.exists(fpart):
            results += json.load(open(fpart)); print(f' fold {fi}: done earlier', flush=True); continue
        nfold0 = len(results)
        nval = max(2, len(train_st) // 5)
        val_st = [train_st[i] for i in ip[:nval]]; itr_st = [train_st[i] for i in ip[nval:]]
        fst = feat_st or train_st  # stories that fit the feature maps
        fval = fst[:max(2, len(fst) // 5)] if feat_st else val_st
        fitr = [s for s in fst if s not in fval] if feat_st else itr_st
        tf = time.time()
        Etr = np.concatenate([txt[s]['E'] for s in fst]); emu = Etr.mean(0)
        Wt = np.linalg.svd(Etr - emu, full_matrices=False)[2][:P_TXT].T
        Ep = {s: (txt[s]['E'] - emu) @ Wt for s in stories + feat_st}
        Qtr = np.concatenate([qa[s] for s in fst]); qmu, qsd = Qtr.mean(0), Qtr.std(0) + 1e-6
        Qz = {s: (qa[s] - qmu) / qsd for s in stories + feat_st}

        # ---------- brain: voxel selection (shared cache with 01) [+ residualisation] + PCA ----------
        t1 = time.time()
        def encX(s):
            r = np.arange(txt[s]['nresp']) + 5
            return np.concatenate([Ep[s][r - l] for l in LAGS], 1)
        def pastX(s):  # per BOLD row r: QA answers averaged over 30 s windows ending 12, 40, 60 s before "now" (= row r - 2); clamped at the start
            n = txt[s]['nresp']; o = -txt[s]['row0']; cs = np.concatenate([np.zeros((1, Qz[s].shape[1])), np.cumsum(Qz[s], 0)])
            out = []
            for d in (6, 20, 30):
                e = np.clip(np.arange(n) - 2 - d + o + 1, 1, len(cs) - 1); b0 = np.clip(e - 15, 0, None)
                out.append((cs[e] - cs[b0]) / np.maximum(e - b0, 1)[:, None])
            return np.concatenate(out, 1)

        def past_scores(Yi_all, Yv_all, XiV, XvV, L, alist, a_enc):
            Pi = T(np.concatenate([pastX(s) for s in fitr]), dev); Pv = T(np.concatenate([pastX(s) for s in fval]), dev)
            Lp, Vp = eig_gram(Pi); PiV, PvV = Pi @ Vp, Pv @ Vp
            sc = np.zeros((len(alist), Yi_all.shape[1]))
            for v0 in range(0, Yi_all.shape[1], 4096):
                Yi = T(Yi_all[:, v0:v0 + 4096], dev); Yv = T(Yv_all[:, v0:v0 + 4096], dev)
                Be = XiV.T @ Yi; Ri = Yi - XiV @ (Be / (L + a_enc)[:, None]); Rv = Yv - XvV @ (Be / (L + a_enc)[:, None])
                Rv = (Rv - Rv.mean(0)) / (Rv.std(0, unbiased=False) + 1e-6); Bp = PiV.T @ Ri
                for ai, a in enumerate(alist):
                    P = PvV @ (Bp / (Lp + a * Lp.mean() / 1e3)[:, None]); P = (P - P.mean(0)) / (P.std(0, unbiased=False) + 1e-6)
                    sc[ai, v0:v0 + 4096] = (P * Rv).mean(0).cpu().numpy()
            print(f' fold {fi}: past-content voxel scores, best mean r {sc.mean(1).max():.4f}', flush=True)
            return sc[sc.mean(1).argmax()]

        def brain_maps(u, Yb):  # voxel selection (shared cache with 01) [+ residualisation] + PCA, fit on the feature stories
            sfx = ('' if args.seed == 0 else f'_seed{args.seed}') + (f'_sim{args.sim}' if args.sim else '') + (f'_resp{args.resp}' if args.resp else '')
            fsel = (f'{CACHE}/{u}_feat{args.featsplit}_vox{args.vox}_npc{args.npc}' + (f'_sim{args.sim}' if args.sim else '') + (f'_resp{args.resp}' if args.resp else '') + ('_multi' if args.subjs else '') + ('' if args.voxsel == 'enc' else f'_vs{args.voxsel}') + '.npz'
                    if feat_st else f'{CACHE}/{u}_nf{args.nfolds}_f{fi}_vox{args.vox}_npc{args.npc}{sfx}.npz')  # feature-story maps: same for all folds
            fcache = fsel if args.brain == 'raw' else fsel.replace('.npz', '_resid.npz')

            if os.path.exists(fcache):
                z = np.load(fcache); sel, Vb = z['sel'], z['Vb']
                Wenc = z['Wenc'] if 'Wenc' in z else None
                print(f' fold {fi}: loaded brain cache {os.path.basename(fcache)}', flush=True)
            else:
                Xi = T(np.concatenate([encX(s) for s in fitr]), dev); Xv = T(np.concatenate([encX(s) for s in fval]), dev)
                L, V = eig_gram(Xi); XiV, XvV = Xi @ V, Xv @ V
                Yi_all = np.concatenate([Yb[s] for s in fitr]); Yv_all = np.concatenate([Yb[s] for s in fval])
                alist = np.logspace(1, 5, 9)
                if os.path.exists(fsel):
                    sel = np.load(fsel)['sel']
                else:
                    corr = np.zeros((len(alist), Yi_all.shape[1]))
                    for v0 in range(0, Yi_all.shape[1], 4096):  # chunks keep GPU memory small (GPUs are shared)
                        Yi = T(Yi_all[:, v0:v0 + 4096], dev); Yv = T(Yv_all[:, v0:v0 + 4096], dev)
                        B = XiV.T @ Yi; Yv = (Yv - Yv.mean(0)) / (Yv.std(0, unbiased=False) + 1e-6)
                        for ai, a in enumerate(alist):
                            P = XvV @ (B / (L + a)[:, None]); P = (P - P.mean(0)) / (P.std(0, unbiased=False) + 1e-6)
                            corr[ai, v0:v0 + 4096] = (P * Yv).mean(0).cpu().numpy()
                    bestc = corr[corr.mean(1).argmax()]
                    if args.voxsel == 'past':  # residual after the current-text model (fit on fitr), predicted from past QA windows
                        bestc = past_scores(Yi_all, Yv_all, XiV, XvV, L, alist, alist[corr.mean(1).argmax()])
                    sel = np.sort(np.argsort(-bestc)[:args.vox])
                Wenc = None
                if args.brain == 'resid':  # encoding model on the selected voxels: alpha on itr/val, refit on all training stories
                    Yi = T(Yi_all[:, sel], dev); Yv = T(Yv_all[:, sel], dev); B = XiV.T @ Yi
                    err = [((Yv - XvV @ (B / (L + a)[:, None])) ** 2).sum().item() for a in alist]
                    a = alist[int(np.argmin(err))]
                    Xt = T(np.concatenate([encX(s) for s in fst]), dev)
                    Yt = T(np.concatenate([Yb[s][:, sel] for s in fst]), dev)
                    Lt, Vt_ = eig_gram(Xt)
                    Wenc = (Vt_ @ ((Vt_.T @ (Xt.T @ Yt)) / (Lt + a)[:, None])).cpu().numpy()
                    print(f' fold {fi}: residual encoding alpha={a:.0f}, val R2 of evoked part {1 - min(err) / (Yv ** 2).sum().item():.3f}', flush=True)
                    del Yi, Yv, B, Xt, Yt
                del Yi_all, Yv_all, Xi, Xv
                Ytr = np.concatenate([Yb[s][:, sel] - (encX(s) @ Wenc if Wenc is not None else 0) for s in fst]).astype(np.float32)
                torch.manual_seed(fi)
                _, _, Vb = torch.svd_lowrank(torch.as_tensor(Ytr, device=dev), q=args.npc, niter=3)
                Vb = Vb.cpu().numpy(); del Ytr
                np.savez(fcache, sel=sel, Vb=Vb, **({'Wenc': Wenc} if Wenc is not None else {}))
            return {s: (Yb[s][:, sel] - (encX(s) @ Wenc if Wenc is not None else 0)) @ Vb for s in sorted(set(stories) | set(fst))}
        Zbs = [brain_maps(u, Ybs[u]) for u in subjs]
        if len(Zbs) == 1:
            Zb = Zbs[0]
        else:  # joint PCA of the concatenated subject PCs, fit on the feature stories
            Zc = {s: np.concatenate([Z[s] for Z in Zbs], 1).astype(np.float32) for s in Zbs[0]}
            torch.manual_seed(fi)
            _, _, Vj = torch.svd_lowrank(torch.as_tensor(np.concatenate([Zc[s] for s in fst]), device=dev), q=args.npc, niter=3)
            Vj = Vj.cpu().numpy(); Zb = {s: Zc[s] @ Vj for s in Zc}; del Zc
        tick('brain', t1)

        # ---------- features and targets ----------
        t1 = time.time()
        F = Ep if args.target == 'emb' else Qz
        if args.qtarget:
            qi_ = [int(x) for x in args.qtarget.split(',')]; F = {s: Qz[s][:, qi_] for s in Qz}
        k = F[stories[0]].shape[1]

        def feats(s, kind, C=None):
            r = rows[s]; o = -txt[s]['row0']
            if kind == 'text':
                return np.concatenate([Ep[s][r + 3 - 3 * c + o] for c in range(C)] + [Qz[s][r + 3 - 3 * c + o] for c in range(C)], 1)
            Z = Zb[s]
            if kind == 'brainshift':
                Z = np.roll(Z, Z.shape[0] // 2, axis=0)
            if kind == 'brainmm':
                Z = np.resize(Zb[mm[s]], Z.shape)
            return np.concatenate([Z[r + l] for l in LAGS], 1)

        def target(s):
            r = rows[s]; o = -txt[s]['row0']; cs = np.concatenate([np.zeros((1, k)), np.cumsum(F[s], 0)])
            return np.concatenate([(cs[r - d + o + 1] - cs[r - d - w + o + 1]) / w for w, d in tcfg], 1)

        Tg = {s: target(s) for s in stories}
        Ytr_np = np.concatenate([Tg[s] for s in train_st]); Yitr_np = np.concatenate([Tg[s] for s in itr_st])  # CPU; streamed
        Yval = T(np.concatenate([Tg[s] for s in val_st]), dev)
        mu_tr, mu_itr = T(Ytr_np.mean(0), dev), T(Yitr_np.mean(0), dev)
        sst_val = ((Yval - mu_itr) ** 2).reshape(-1, nd, k).sum((0, 2))
        blocks = {f'text{C}': ('text', C) for C in Cs}
        blocks.update({b: (b, None) for b in ['brain', 'brainshift', 'brainmm']})
        cache = {}
        for name, (kind, C) in blocks.items():
            per = {s: feats(s, kind, C).astype(np.float64) for s in stories}
            for split, sts in [('itr', itr_st), ('train', train_st)]:
                X = np.concatenate([per[s] for s in sts]); m, sd = X.mean(0), X.std(0) + 1e-6
                cache[(name, split)] = (X - m) / sd / np.sqrt(X.shape[1])
                if split == 'itr':
                    cache[(name, 'val')] = (np.concatenate([per[s] for s in val_st]) - m) / sd / np.sqrt(X.shape[1])
                else:
                    for s in test_st:
                        cache[(name, 'story', s)] = (per[s] - m) / sd / np.sqrt(X.shape[1])
        tick('features', t1)

        models = {f'text{C}': [[(f'text{C}', 1.0)]] for C in Cs}
        models['brain'] = [[('brain', 1.0)]]
        for b in ['brain', 'brainshift', 'brainmm']:
            for C in Cs:
                models[f'{b}+text{C}'] = [[(f'text{C}', 1.0), (b, sc)] for sc in SCALES]
        alphas = np.logspace(-4, 3, 22)
        G, XY = {}, {}
        gval = {name: T(cache[(name, 'val')], dev) for name in blocks}
        get = lambda name, sp: gval[name] if sp == 'val' else T(cache[(name, sp)], dev)
        Yc = {'itr': Yitr_np - Yitr_np.mean(0), 'train': Ytr_np - Ytr_np.mean(0)}

        def gram(cfg, sp):
            out = []
            for a, sa in cfg:
                row = []
                for b, sb in cfg:
                    if (sp, b, a) in G and (sp, a, b) not in G:
                        g = G[(sp, b, a)].T
                    else:
                        if (sp, a, b) not in G:
                            Xa = get(a, sp); G[(sp, a, b)] = Xa.T @ (Xa if a == b else get(b, sp))
                        g = G[(sp, a, b)]
                    row.append(g * (sa * sb))
                out.append(torch.cat(row, 1))
            return torch.cat(out, 0)

        def xty(cfg, sp):
            for a, _ in cfg:
                if (sp, a) not in XY:
                    Xa = get(a, sp)  # X^T Y kept on CPU, computed in column chunks of Y
                    XY[(sp, a)] = torch.cat([(Xa.T @ T(Yc[sp][:, c0:c0 + 2048], dev)).cpu() for c0 in range(0, Yc[sp].shape[1], 2048)], 1)
                    del Xa
            return torch.cat([XY[(sp, a)].to(dev) * sa for a, sa in cfg], 0)

        excl = torch.tensor([w + 2 for w, d in tcfg], device=dev)
        for mname, configs in models.items():
            t2 = time.time()
            best_sc = torch.full((nd,), -np.inf, dtype=torch.float64, device=dev)
            best_ci = torch.zeros(nd, dtype=torch.long, device=dev); best_ai = torch.zeros(nd, dtype=torch.long, device=dev)
            Rv = Yval - mu_itr
            for ci, cfg in enumerate(configs):
                Lm, V = torch.linalg.eigh(gram(cfg, 'itr')); Lm = Lm.clamp(min=0)
                B = V.T @ xty(cfg, 'itr')
                XvV = sum((gval[a] * sa) @ V[o:o + gval[a].shape[1]] for (a, sa), o in
                          zip(cfg, np.cumsum([0] + [gval[a].shape[1] for a, _ in cfg])[:-1]))
                for ai, a in enumerate(alphas * Lm.mean().item() * 1e2):
                    sc_ = 1 - ((Rv - XvV @ (B / (Lm + a)[:, None])) ** 2).reshape(-1, nd, k).sum((0, 2)) / sst_val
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
                    P = (Xs @ Wd + mu_tr).reshape(-1, nd, k); Yr = T(Tg[s], dev).reshape(-1, nd, k)
                    r2s = (1 - ((Yr - P) ** 2).sum((0, 2)) / ((Yr - mu_tr.reshape(nd, k)) ** 2).sum((0, 2))).cpu().numpy()
                    ids = torch.stack([ident_excl(P[:, [di]], Yr[:, [di]], int(excl[di]))[0] for di in dsel]).cpu().numpy()
                    if args.perq and 'brainshift' not in mname:
                        Pc, Yc_ = P - P.mean(0), Yr - Yr.mean(0)
                        rq = ((Pc * Yc_).sum(0) / ((Pc ** 2).sum(0).sqrt() * (Yc_ ** 2).sum(0).sqrt() + 1e-9)).cpu().numpy()  # (nd, k)
                    for j, di in enumerate(dsel):
                        results.append(dict(subj=args.subj, fold=fi, story=s, model=mname, win=tcfg[di][0], delay=tcfg[di][1],
                                            r2=float(r2s[di]), ident=float(ids[j]), n=int(P.shape[0]), cfg=int(ci),
                                            alpha_i=int(best_ai[di]), val_r2=float(best_sc[di]),
                                            **({'rq': np.round(rq[di], 4).tolist()} if args.perq and 'brainshift' not in mname else {})))
            torch.cuda.synchronize(dev)
            tick('ridge', t2)
        print(f' fold {fi} total {time.time()-tf:.0f}s; timing ' + json.dumps({a: round(b) for a, b in timing.items()}), flush=True)
        del gval, G, XY, Yc
        torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(fpart), exist_ok=True)
        json.dump(results[nfold0:], open(fpart, 'w'))
    with gzip.open(f'{ROOT}/results/{args.subj}_{args.tag}_long.json.gz', 'wt') as f:  # gzip: /data is nearly full
        json.dump(results, f)
    for fi in range(5):  # merged: drop the per-fold resume files
        fp = f'{ROOT}/results/partial/{args.subj}_{args.tag}_f{fi}.json'
        if os.path.exists(fp):
            os.remove(fp)
    print('done', round(time.time() - t0), json.dumps({a: round(b) for a, b in timing.items()}))


if __name__ == '__main__':
    main()
