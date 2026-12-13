"""Train one descriptor/classifier on one database, threshold at its dev EER, score every test set.

  train_eval.py svm  <train_ds> <desc> <input>            -> results/svm/<train>_<input>_<desc>.npz
  train_eval.py mlp  <train_ds> <desc> <input> <seed>     -> results/mlp/<train>_<input>_<desc>_s<seed>.npz
  train_eval.py oulu_protocols <desc> <input> <clf> [<seed>]   -> results/protocols/...
  train_eval.py loo  <held_out_ds> <desc> <input>         -> results/loo/<held>_<input>_<desc>.npz
     multi-source leave-one-database-out: train on the other four databases (3,000 stratified
     training images and <=2,000 development images from each), threshold at the pooled dev EER,
     test on the held-out database's test split.

The SVM (RBF, standardized features) is the common classifier for all descriptors. C and gamma
are chosen by the development-split EER on a <=4,000-image training subset, then the model is
refit on the (<=12,000-image) training set. Score = SVM decision value (higher = bona fide).
"""
import csv, json, os, sys, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, FEATURES, RESULTS, DATASETS, SEED
from metrics import eer_threshold, summary

TRAIN_CAP, SEARCH_CAP = 12000, 4000
C_GRID, G_GRID = (0.3, 1, 3, 10), (0.5, 1, 2)


def rows(ds, manifest=None):
    return list(csv.DictReader(open(f'{MANIFESTS}/{manifest or ds}.csv')))


_feat = {}


def feats(ds, desc, inp):
    k = (ds, desc, inp)
    if k not in _feat:
        keys = np.load(f'{FEATURES}/{ds}_keys.npy')
        X = np.load(f'{FEATURES}/{ds}_{inp}_{desc}.npy', mmap_mode='r')     # rows are copied on demand
        _feat[k] = ({kk: i for i, kk in enumerate(keys)}, X)
    return _feat[k]


def subset(ds, desc, inp, rs):
    idx, X = feats(ds, desc, inp)
    sel = [r for r in rs if r['key'] in idx]
    missing = len(rs) - len(sel)
    if missing:
        print(f'  warning: {missing} {ds} rows without features', flush=True)
    rows_ = np.array([idx[r['key']] for r in sel])
    order = np.argsort(rows_)
    Xs = np.empty((len(rows_), X.shape[1]), np.float32)
    Xs[order] = X[rows_[order]]
    return (Xs, np.array([int(r['label']) for r in sel]),
            np.array([r['key'] for r in sel]), sel)


def cap(y, n, seed):
    """Stratified random subset of at most n indices (keeps the class ratio)."""
    idx = np.arange(len(y))
    if len(y) <= n:
        return idx
    rng = np.random.default_rng(seed)
    out = [rng.choice(idx[y == c], int(round(n * np.mean(y == c))), replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(out))


def fit_svm(Xtr, ytr, Xdv, ydv):
    sc = StandardScaler().fit(Xtr)
    Xt, Xd = sc.transform(Xtr), sc.transform(Xdv)
    D = Xt.shape[1]
    s = cap(ytr, SEARCH_CAP, SEED)
    grid = []
    for C in C_GRID:
        for g in G_GRID:
            m = SVC(C=C, kernel='rbf', gamma=g / D, cache_size=2000).fit(Xt[s], ytr[s])
            grid.append((eer_threshold(m.decision_function(Xd), ydv)[1], C, g))
    best = min(grid, key=lambda r: (r[0], r[1]))
    t0 = time.time()
    m = SVC(C=best[1], kernel='rbf', gamma=best[2] / D, cache_size=2000).fit(Xt, ytr)
    fit_s = time.time() - t0
    f = lambda X: m.decision_function(sc.transform(X))
    f.model = (sc, m)
    return f, dict(C=best[1], gamma_factor=best[2], grid=grid, n_sv=int(m.n_support_.sum()), fit_seconds=fit_s)


def fit_mlp(Xtr, ytr, Xdv, ydv, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
    sc = StandardScaler().fit(Xtr)
    Xt = torch.tensor(sc.transform(Xtr), dtype=torch.float32); yt = torch.tensor(ytr)
    Xd = torch.tensor(sc.transform(Xdv), dtype=torch.float32)
    D = Xt.shape[1]
    layers, d = [], D
    for h in (512, 256, 128):
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.5)]; d = h
    net = nn.Sequential(*layers, nn.Linear(d, 2))
    w = torch.tensor([len(ytr) / (2 * np.sum(ytr == c)) for c in (0, 1)], dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5, min_lr=1e-6)
    best, best_state, wait, g = 1e9, None, 0, torch.Generator().manual_seed(seed)

    def score(X):
        net.eval()
        with torch.no_grad():
            z = net(X)
        return (z[:, 1] - z[:, 0]).numpy()
    for ep in range(60):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            opt.zero_grad(); loss = lossf(net(Xt[b]), yt[b]); loss.backward(); opt.step()
        e = eer_threshold(score(Xd), ydv)[1]
        sched.step(e)
        if e < best - 1e-6:
            best, wait = e, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    net.load_state_dict(best_state)
    return (lambda X: score(torch.tensor(sc.transform(X), dtype=torch.float32))), dict(epochs=ep + 1, dev_eer=best)


def run(clf, train, desc, inp, seed=0):
    t0 = time.time()
    R = {sp: [r for r in rows(train) if r['split'] == sp] for sp in ('train', 'dev')}
    Xtr, ytr, _, _ = subset(train, desc, inp, R['train'])
    keep = cap(ytr, TRAIN_CAP, SEED); Xtr, ytr = Xtr[keep], ytr[keep]
    assert not np.isnan(Xtr).any(), 'training rows without features'
    Xdv, ydv, kdv, rdv = subset(train, desc, inp, R['dev'])
    f, info = fit_svm(Xtr, ytr, Xdv, ydv) if clf == 'svm' else fit_mlp(Xtr, ytr, Xdv, ydv, seed)
    sdv = f(Xdv); thr, dev_eer = eer_threshold(sdv, ydv)
    out = dict(dev_keys=kdv, dev_scores=sdv, dev_labels=ydv, thr=thr)
    report = dict(train=train, desc=desc, input=inp, clf=clf, seed=seed, thr=thr, dev_eer=dev_eer * 100,
                  n_train=int(len(ytr)), info={k: v for k, v in info.items() if k != 'grid'}, test={})
    for ds in DATASETS:
        if not os.path.exists(f'{FEATURES}/{ds}_keys.npy') or not os.path.exists(f'{FEATURES}/{ds}_{inp}_{desc}.npy'):
            print(f'  skipping {ds}: no features yet', flush=True); continue
        Xte, yte, kte, rte = subset(ds, desc, inp, [r for r in rows(ds) if r['split'] == 'test'])
        s = f(Xte)
        out[f'test_{ds}_keys'] = kte; out[f'test_{ds}_scores'] = s; out[f'test_{ds}_labels'] = yte
        report['test'][ds] = summary(s, yte, thr, np.array([r['pai'] for r in rte]))
    report['seconds'] = time.time() - t0
    d = f'{RESULTS}/{clf}'; os.makedirs(d, exist_ok=True)
    name = f'{train}_{inp}_{desc}' + (f'_s{seed}' if clf != 'svm' else '')
    np.savez(f'{d}/{name}.npz', **out)
    json.dump(report, open(f'{d}/{name}.json', 'w'), indent=1)
    if clf == 'svm':
        import joblib
        joblib.dump(f.model, f'{d}/{name}.joblib')
    print(f'{clf} {name}: dev EER {dev_eer * 100:.2f} | intra HTER {report["test"][train]["hter"]:.2f} '
          f'AUC {report["test"][train]["auc"]:.3f} | {info.get("C", "")} {info.get("gamma_factor", "")} | {time.time() - t0:.0f}s', flush=True)


LOO_TRAIN_PER_SOURCE, LOO_DEV_PER_SOURCE = TRAIN_CAP // 4, 2000


def run_loo(held, desc, inp):
    t0 = time.time()
    Xt, yt, Xd, yd, kd = [], [], [], [], []
    for i, src in enumerate(d for d in DATASETS if d != held):
        R = {sp: [r for r in rows(src) if r['split'] == sp] for sp in ('train', 'dev')}
        X, y, _, _ = subset(src, desc, inp, R['train'])
        k = cap(y, LOO_TRAIN_PER_SOURCE, SEED + i); Xt.append(X[k]); yt.append(y[k])
        assert not np.isnan(X[k]).any(), f'{src}: training rows without features'
        X, y, kk, _ = subset(src, desc, inp, R['dev'])
        k = cap(y, LOO_DEV_PER_SOURCE, SEED + i); Xd.append(X[k]); yd.append(y[k]); kd.append(kk[k])
    Xtr, ytr, Xdv, ydv, kdv = (np.concatenate(a) for a in (Xt, yt, Xd, yd, kd))
    f, info = fit_svm(Xtr, ytr, Xdv, ydv)
    sdv = f(Xdv); thr, dev_eer = eer_threshold(sdv, ydv)
    Xte, yte, kte, rte = subset(held, desc, inp, [r for r in rows(held) if r['split'] == 'test'])
    s = f(Xte)
    rep = dict(held_out=held, desc=desc, input=inp, clf='svm', thr=thr, dev_eer=dev_eer * 100, n_train=int(len(ytr)),
               n_dev=int(len(ydv)), info={k: v for k, v in info.items() if k != 'grid'},
               test={held: summary(s, yte, thr, np.array([r['pai'] for r in rte]))}, seconds=time.time() - t0)
    d = f'{RESULTS}/loo'; os.makedirs(d, exist_ok=True)
    np.savez(f'{d}/{held}_{inp}_{desc}.npz', dev_keys=kdv, dev_scores=sdv, dev_labels=ydv, thr=thr,
             **{f'test_{held}_keys': kte, f'test_{held}_scores': s, f'test_{held}_labels': yte})
    json.dump(rep, open(f'{d}/{held}_{inp}_{desc}.json', 'w'), indent=1)
    print(f'loo {held} {desc}: dev EER {dev_eer * 100:.2f} | held-out HTER {rep["test"][held]["hter"]:.2f} '
          f'AUC {rep["test"][held]["auc"]:.3f} | {time.time() - t0:.0f}s', flush=True)


def protocol_sets(rs, proto, fold):
    def take(r, sp):
        u, p, s, f = int(r['subject']), int(r['m1']), int(r['m2']), int(r['m3'])
        if r['split'] != sp:
            return False
        test = sp == 'test'
        if proto == 1:
            return (s == 3) if test else (s in (1, 2))
        if proto == 2:
            return (f in (1, 3, 5)) if test else (f in (1, 2, 4))
        if proto == 3:
            return (p == fold) if test else (p != fold)
        if proto == 4:
            return (s == 3 and p == fold and f in (1, 3, 5)) if test else (s in (1, 2) and p != fold and f in (1, 2, 4))
    return {sp: [r for r in rs if take(r, sp)] for sp in ('train', 'dev', 'test')}


def run_protocols(desc, inp, clf, seed=0):
    rs = rows('oulu', 'oulu_full')
    res = []
    for proto, folds in ((1, [0]), (2, [0]), (3, range(1, 7)), (4, range(1, 7))):
        for fold in folds:
            S = protocol_sets(rs, proto, fold)
            Xtr, ytr, _, _ = subset('oulu', desc, inp, S['train'])
            Xdv, ydv, _, _ = subset('oulu', desc, inp, S['dev'])
            Xte, yte, kte, rte = subset('oulu', desc, inp, S['test'])
            f, info = fit_svm(Xtr, ytr, Xdv, ydv) if clf == 'svm' else fit_mlp(Xtr, ytr, Xdv, ydv, seed)
            thr, _ = eer_threshold(f(Xdv), ydv)
            s = f(Xte)
            m = summary(s, yte, thr, np.array([r['pai'] for r in rte]))
            res.append(dict(protocol=proto, fold=fold, n=[len(ytr), len(ydv), len(yte)], **m))
            print(f'P{proto}.{fold} {desc} {clf}: APCER {m["apcer_max"]:.2f} BPCER {m["frr"]:.2f} ACER {m["acer"]:.2f}', flush=True)
    d = f'{RESULTS}/protocols'; os.makedirs(d, exist_ok=True)
    json.dump(res, open(f'{d}/{clf}_{inp}_{desc}' + (f'_s{seed}' if clf != 'svm' else '') + '.json', 'w'), indent=1)


def rescore():
    """Score test sets that were not available when an SVM was trained (saved .joblib models)."""
    import glob, joblib
    for jf in sorted(glob.glob(f'{RESULTS}/svm/*.json')):
        rep = json.load(open(jf)); missing = [ds for ds in DATASETS if ds not in rep['test']
                                             and os.path.exists(f'{FEATURES}/{ds}_keys.npy')]
        if not missing:
            continue
        sc, m = joblib.load(jf.replace('.json', '.joblib'))
        out = dict(np.load(jf.replace('.json', '.npz'), allow_pickle=True))
        for ds in missing:
            Xte, yte, kte, rte = subset(ds, rep['desc'], rep['input'], [r for r in rows(ds) if r['split'] == 'test'])
            sc_ = m.decision_function(sc.transform(Xte))
            out[f'test_{ds}_keys'] = kte; out[f'test_{ds}_scores'] = sc_; out[f'test_{ds}_labels'] = yte
            rep['test'][ds] = summary(sc_, yte, rep['thr'], np.array([r['pai'] for r in rte]))
        np.savez(jf.replace('.json', '.npz'), **out); json.dump(rep, open(jf, 'w'), indent=1)
        print('rescored', os.path.basename(jf), missing, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'rescore':
        rescore()
    elif a[0] == 'loo':
        run_loo(a[1], a[2], a[3])
    elif a[0] == 'oulu_protocols':
        run_protocols(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 0)
    else:
        run(a[0], a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 0)
