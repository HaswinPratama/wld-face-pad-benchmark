"""Controlled illumination test on the OULU-NPU test split (main 1:3 benchmark).

Each full-resolution test frame is perturbed, then face-cropped with the box detected on the
unperturbed frame (so only the photometry changes), resized and scored by the OULU-NPU models
with their frozen dev-EER thresholds.
  gain    I' = clip(k I)            k in 0.5, 0.7, 1.4, 2.0
  offset  I' = clip(I + b)          b in -50, -25, +25, +50
  gamma   I' = 255 (I/255)^g        g in 0.5, 0.7, 1.5, 2.2
  cast    R' = (1+s) R, B' = (1-s) B  (warm, s>0) / the reverse (cool), s in 0.15, 0.30
Also reports, per descriptor, the mean L1 change of the feature vector relative to the original.
"""
import csv, json, os, sys
import numpy as np, cv2, joblib, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, FEATURES, RESULTS
import features as F
from metrics import rates
from sklearn.metrics import roc_auc_score

CONDS = [('none', 0)] + [('gain', k) for k in (0.5, 0.7, 1.4, 2.0)] + [('offset', b) for b in (-50, -25, 25, 50)] \
    + [('gamma', g) for g in (0.5, 0.7, 1.5, 2.2)] + [('warm', s) for s in (0.15, 0.3)] + [('cool', s) for s in (0.15, 0.3)]


def perturb(img, kind, v):
    x = img.astype(np.float32)
    if kind == 'gain':
        x = x * v
    elif kind == 'offset':
        x = x + v
    elif kind == 'gamma':
        x = 255 * (x / 255) ** v
    elif kind in ('warm', 'cool'):
        s = v if kind == 'warm' else -v
        x[:, :, 2] *= 1 + s; x[:, :, 0] *= 1 - s          # BGR
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def work(args):
    src, sq = args
    img = cv2.imread(src); x0, y0, side = sq
    out = []
    for kind, v in CONDS:
        crop = perturb(img, kind, v)[y0:y0 + side, x0:x0 + side]
        c64 = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        c112 = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
        out.append((F.describe(c64), c112))
    return out


def main():
    rs = [r for r in csv.DictReader(open(f'{MANIFESTS}/oulu.csv')) if r['split'] == 'test']
    meta = np.load(f'{FEATURES}/oulu_meta.npz')
    sq = dict(zip(meta['keys'], meta['square']))
    y = np.array([int(r['label']) for r in rs])
    with Pool(7, initializer=F._init) as p:
        res = p.map(work, [(r['src'], sq[r['key']]) for r in rs], chunksize=8)
    models = {d: (joblib.load(f'{RESULTS}/svm/oulu_crop_{d}.joblib'),
                  json.load(open(f'{RESULTS}/svm/oulu_crop_{d}.json'))['thr']) for d in ('lbp', 'cta', 'wld')}
    import cnn
    import torchvision, torch.nn as nn
    net = torchvision.models.mobilenet_v3_small(); net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
    net.load_state_dict(torch.load(f'{RESULTS}/cnn/oulu_crop_cnn_s0.pt', map_location='cpu')); net = net.to(cnn.DEV).eval()
    cnn_thr = json.load(open(f'{RESULTS}/cnn/oulu_crop_cnn_s0.json'))['thr']
    out = []
    base = {}
    for ci, (kind, v) in enumerate(CONDS):
        row = dict(kind=kind, value=v)
        for di, d in enumerate(('lbp', 'cta', 'wld')):
            X = np.stack([r[ci][0][di] for r in res])
            if ci == 0:
                base[d] = X
            (sc, m), thr = models[d]
            s = m.decision_function(sc.transform(X))
            far, frr, hter = rates(s, y, thr)
            row[d] = dict(far=far, frr=frr, hter=hter, auc=float(roc_auc_score(y, s)),
                          feat_l1=float(np.mean(np.abs(X - base[d]).sum(1) / np.abs(base[d]).sum(1))))
            if d == 'wld':     # per-channel change of the WLD histogram (Y, Cb, Cr)
                row['wld_l1_per_channel'] = [float(np.mean(np.abs(X[:, 48 * c:48 * (c + 1)] - base[d][:, 48 * c:48 * (c + 1)]).sum(1)))
                                             for c in range(3)]
        ims = np.stack([r[ci][1] for r in res])
        with torch.no_grad():
            ss = []
            for i in range(0, len(ims), 256):
                x = torch.tensor(ims[i:i + 256][:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float() / 255
                z = net(((x - cnn.MEAN) / cnn.STD).contiguous().to(cnn.DEV))
                ss.append((z[:, 1] - z[:, 0]).cpu().numpy())
        s = np.concatenate(ss); far, frr, hter = rates(s, y, cnn_thr)
        row['cnn'] = dict(far=far, frr=frr, hter=hter, auc=float(roc_auc_score(y, s)))
        out.append(row)
        print(kind, v, {k: round(row[k]['hter'], 2) for k in ('lbp', 'cta', 'wld', 'cnn')},
              'feat L1', {k: round(row[k]['feat_l1'], 3) for k in ('lbp', 'cta', 'wld')}, flush=True)
    json.dump(out, open(f'{RESULTS}/illum.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
