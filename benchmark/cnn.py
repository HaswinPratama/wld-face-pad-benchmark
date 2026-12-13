"""Lightweight CNN baseline: MobileNetV3-Small (ImageNet weights) on 112x112 face crops.

Same splits, training subset (<=12k), dev-EER threshold and test sets as the descriptor models.
AdamW (lr 3e-4, wd 1e-4), batch 64, class-weighted cross-entropy, horizontal flip + 4-px random
shift, at most 12 epochs with early stopping (patience 3) on the dev EER.

  cnn.py run <train_ds> <seed>          -> results/cnn/<train>_crop_cnn_s<seed>.{npz,json}
  cnn.py oulu_protocols <seed>          -> results/protocols/cnn_crop_cnn_s<seed>.json
  cnn.py loo <held_out_ds> <seed>       -> results/loo/<held>_crop_cnn_s<seed>.{npz,json}
     trained on the other four databases with the same per-source subsets as train_eval.py loo
"""
import json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torchvision
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, RESULTS, DATASETS, SEED
from metrics import eer_threshold, summary
from train_eval import rows, cap, protocol_sets, TRAIN_CAP, LOO_TRAIN_PER_SOURCE, LOO_DEV_PER_SOURCE

DEV = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_jpg = {}


def jpgs(ds):
    if ds not in _jpg:
        import glob
        keys, data = [], []
        for f in sorted(glob.glob(f'{CACHE}/{ds}*_crop112.npy')):
            data += list(np.load(f, allow_pickle=True))
            keys += list(np.load(f.replace('_crop112.npy', '.npz'))['keys']) if os.path.exists(f.replace('_crop112.npy', '.npz')) \
                else list(np.load(f.replace('_crop112.npy', '_keys.npy')))
        _jpg[ds] = dict(zip(keys, data))
    return _jpg[ds]


def batch(ds, keys, train=False, rng=None):
    J = jpgs(ds)
    ims = np.stack([cv2.imdecode(np.frombuffer(J[k], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for k in keys])
    x = torch.tensor(ims.copy()).permute(0, 3, 1, 2).float() / 255
    if train:
        flip = torch.tensor(rng.random(len(keys)) < 0.5)
        x[flip] = x[flip].flip(3)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode='reflect')
        dx, dy = rng.integers(0, 9, 2)
        x = x[:, :, dy:dy + 112, dx:dx + 112]
    return ((x - MEAN) / STD).contiguous().to(DEV)


def score(net, ds, keys):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(keys), 256):
            z = net(batch(ds, keys[i:i + 256]))
            out.append((z[:, 1] - z[:, 0]).float().cpu().numpy())
    return np.concatenate(out)


def train_net(ds, ktr, ytr, kdv, ydv, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1')
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
    net = net.to(DEV)
    w = torch.tensor([len(ytr) / (2 * np.sum(ytr == c)) for c in (0, 1)], dtype=torch.float32, device=DEV)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    best, state, wait = 1e9, None, 0
    for ep in range(12):
        net.train()
        perm = rng.permutation(len(ktr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = lossf(net(batch(ds, ktr[b], True, rng)), torch.tensor(ytr[b], device=DEV))
            loss.backward(); opt.step()
        e = eer_threshold(score(net, ds, kdv), ydv)[1]
        if e < best - 1e-6:
            best, wait, state = e, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 3:
                break
    net.load_state_dict(state)
    return net, dict(epochs=ep + 1, dev_eer=best)


def run(train, seed):
    t0 = time.time()
    R = {sp: [r for r in rows(train) if r['split'] == sp] for sp in ('train', 'dev')}
    ytr = np.array([int(r['label']) for r in R['train']]); keep = cap(ytr, TRAIN_CAP, SEED)
    ktr = np.array([R['train'][i]['key'] for i in keep]); ytr = ytr[keep]
    kdv = np.array([r['key'] for r in R['dev']]); ydv = np.array([int(r['label']) for r in R['dev']])
    net, info = train_net(train, ktr, ytr, kdv, ydv, seed)
    sdv = score(net, train, kdv); thr, dev_eer = eer_threshold(sdv, ydv)
    out = dict(dev_keys=kdv, dev_scores=sdv, dev_labels=ydv, thr=thr)
    report = dict(train=train, desc='cnn', input='crop', clf='cnn', seed=seed, thr=thr, dev_eer=dev_eer * 100,
                  n_train=int(len(ytr)), info=info, test={})
    import glob
    for ds in DATASETS:
        if not glob.glob(f'{CACHE}/{ds}*_crop112.npy'):
            print(f'  skipping {ds}: not cached yet', flush=True); continue
        rte = [r for r in rows(ds) if r['split'] == 'test']
        kte = np.array([r['key'] for r in rte]); yte = np.array([int(r['label']) for r in rte])
        if not all(k in jpgs(ds) for k in kte):
            print(f'  skipping {ds}: not fully cached yet', flush=True); continue
        s = score(net, ds, kte)
        out[f'test_{ds}_keys'] = kte; out[f'test_{ds}_scores'] = s; out[f'test_{ds}_labels'] = yte
        report['test'][ds] = summary(s, yte, thr, np.array([r['pai'] for r in rte]))
    report['seconds'] = time.time() - t0
    d = f'{RESULTS}/cnn'; os.makedirs(d, exist_ok=True)
    np.savez(f'{d}/{train}_crop_cnn_s{seed}.npz', **out)
    json.dump(report, open(f'{d}/{train}_crop_cnn_s{seed}.json', 'w'), indent=1)
    torch.save(net.state_dict(), f'{d}/{train}_crop_cnn_s{seed}.pt')
    print(f'cnn {train} s{seed}: dev EER {dev_eer * 100:.2f} | intra HTER {report["test"][train]["hter"]:.2f} '
          f'AUC {report["test"][train]["auc"]:.3f} | {info} | {time.time() - t0:.0f}s', flush=True)


def run_loo(held, seed):
    t0 = time.time()
    srcs = [d for d in DATASETS if d != held]
    pool_name = f'loo_{held}'
    _jpg[pool_name] = {k: v for d in srcs for k, v in jpgs(d).items()}
    ktr, ytr, kdv, ydv = [], [], [], []
    for i, src in enumerate(srcs):
        R = {sp: [r for r in rows(src) if r['split'] == sp] for sp in ('train', 'dev')}
        y = np.array([int(r['label']) for r in R['train']]); k = cap(y, LOO_TRAIN_PER_SOURCE, SEED + i)
        ktr += [R['train'][j]['key'] for j in k]; ytr += list(y[k])
        y = np.array([int(r['label']) for r in R['dev']]); k = cap(y, LOO_DEV_PER_SOURCE, SEED + i)
        kdv += [R['dev'][j]['key'] for j in k]; ydv += list(y[k])
    ktr, ytr, kdv, ydv = np.array(ktr), np.array(ytr), np.array(kdv), np.array(ydv)
    net, info = train_net(pool_name, ktr, ytr, kdv, ydv, seed)
    sdv = score(net, pool_name, kdv); thr, dev_eer = eer_threshold(sdv, ydv)
    rte = [r for r in rows(held) if r['split'] == 'test']
    kte = np.array([r['key'] for r in rte]); yte = np.array([int(r['label']) for r in rte])
    s = score(net, held, kte)
    rep = dict(held_out=held, desc='cnn', input='crop', clf='cnn', seed=seed, thr=thr, dev_eer=dev_eer * 100,
               n_train=int(len(ytr)), n_dev=int(len(ydv)), info=info,
               test={held: summary(s, yte, thr, np.array([r['pai'] for r in rte]))}, seconds=time.time() - t0)
    d = f'{RESULTS}/loo'; os.makedirs(d, exist_ok=True)
    np.savez(f'{d}/{held}_crop_cnn_s{seed}.npz', dev_keys=kdv, dev_scores=sdv, dev_labels=ydv, thr=thr,
             **{f'test_{held}_keys': kte, f'test_{held}_scores': s, f'test_{held}_labels': yte})
    json.dump(rep, open(f'{d}/{held}_crop_cnn_s{seed}.json', 'w'), indent=1)
    del _jpg[pool_name]
    print(f'loo {held} cnn s{seed}: dev EER {dev_eer * 100:.2f} | held-out HTER {rep["test"][held]["hter"]:.2f} '
          f'AUC {rep["test"][held]["auc"]:.3f} | {info} | {time.time() - t0:.0f}s', flush=True)


def run_protocols(seed):
    rs = rows('oulu', 'oulu_full'); res = []
    for proto, folds in ((1, [0]), (2, [0]), (3, range(1, 7)), (4, range(1, 7))):
        for fold in folds:
            S = protocol_sets(rs, proto, fold)
            k = {sp: np.array([r['key'] for r in S[sp]]) for sp in S}
            y = {sp: np.array([int(r['label']) for r in S[sp]]) for sp in S}
            net, _ = train_net('oulu', k['train'], y['train'], k['dev'], y['dev'], seed)
            thr, _ = eer_threshold(score(net, 'oulu', k['dev']), y['dev'])
            m = summary(score(net, 'oulu', k['test']), y['test'], thr, np.array([r['pai'] for r in S['test']]))
            res.append(dict(protocol=proto, fold=fold, n=[len(y[s]) for s in ('train', 'dev', 'test')], **m))
            print(f'P{proto}.{fold} cnn: APCER {m["apcer_max"]:.2f} BPCER {m["frr"]:.2f} ACER {m["acer"]:.2f}', flush=True)
    os.makedirs(f'{RESULTS}/protocols', exist_ok=True)
    json.dump(res, open(f'{RESULTS}/protocols/cnn_crop_cnn_s{seed}.json', 'w'), indent=1)


def rescore():
    """Score test sets that were not cached when a CNN was trained (saved .pt models)."""
    import glob
    for jf in sorted(glob.glob(f'{RESULTS}/cnn/*.json')):
        rep = json.load(open(jf))
        net = None; out = None
        for ds in DATASETS:
            if ds in rep['test']:
                continue
            rte = [r for r in rows(ds) if r['split'] == 'test']
            kte = np.array([r['key'] for r in rte]); yte = np.array([int(r['label']) for r in rte])
            if not glob.glob(f'{CACHE}/{ds}*_crop112.npy') or not all(k in jpgs(ds) for k in kte):
                continue
            if net is None:
                net = torchvision.models.mobilenet_v3_small(); net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
                net.load_state_dict(torch.load(jf.replace('.json', '.pt'), map_location='cpu')); net = net.to(DEV)
                out = dict(np.load(jf.replace('.json', '.npz'), allow_pickle=True))
            s = score(net, ds, kte)
            out[f'test_{ds}_keys'] = kte; out[f'test_{ds}_scores'] = s; out[f'test_{ds}_labels'] = yte
            rep['test'][ds] = summary(s, yte, rep['thr'], np.array([r['pai'] for r in rte]))
            print('rescored', os.path.basename(jf), ds, flush=True)
        if out is not None:
            np.savez(jf.replace('.json', '.npz'), **out); json.dump(rep, open(jf, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'rescore':
        rescore()
    elif sys.argv[1] == 'loo':
        run_loo(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]))
    else:
        run_protocols(int(sys.argv[2]))
