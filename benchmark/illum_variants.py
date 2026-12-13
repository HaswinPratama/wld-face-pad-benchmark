"""Illumination sweep (same conditions and procedure as illum.py) for the WLD variants.

Scores each perturbed OULU-NPU test crop with the OULU-NPU SVM of every variant in VARIANTS (and of
the original WLD, as a check that the unperturbed point reproduces results/illum.json).
-> results/illum_variants.json
"""
import csv, json, os, sys
import numpy as np, cv2, joblib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, FEATURES, RESULTS
import features_rgb as V
from illum import CONDS, perturb
from metrics import rates
from sklearn.metrics import roc_auc_score

NAMES = ('wldycc',) + V.VARIANTS


def work(args):
    src, sq = args
    img = cv2.imread(src); x0, y0, side = sq
    out = []
    for kind, v in CONDS:
        c64 = cv2.resize(perturb(img, kind, v)[y0:y0 + side, x0:x0 + side], (64, 64), interpolation=cv2.INTER_AREA)
        d = V.describe(c64)
        out.append([d[n] for n in NAMES])
    return out


def main():
    rs = [r for r in csv.DictReader(open(f'{MANIFESTS}/oulu.csv')) if r['split'] == 'test']
    meta = np.load(f'{FEATURES}/oulu_meta.npz'); sq = dict(zip(meta['keys'], meta['square']))
    y = np.array([int(r['label']) for r in rs])
    with Pool(7, initializer=V._init, initargs=(sq,)) as p:
        res = p.map(work, [(r['src'], sq[r['key']]) for r in rs], chunksize=8)
    out = []; base = {}
    for ci, (kind, v) in enumerate(CONDS):
        row = dict(kind=kind, value=v)
        for ni, n in enumerate(NAMES):
            desc = 'wld' if n == 'wldycc' else n
            X = np.stack([r[ci][ni] for r in res])
            if ci == 0:
                base[n] = X
            (sc, m) = joblib.load(f'{RESULTS}/svm/oulu_crop_{desc}.joblib')
            thr = json.load(open(f'{RESULTS}/svm/oulu_crop_{desc}.json'))['thr']
            s = m.decision_function(sc.transform(X))
            far, frr, hter = rates(s, y, thr)
            row[desc] = dict(far=far, frr=frr, hter=hter, auc=float(roc_auc_score(y, s)),
                             feat_l1=float(np.mean(np.abs(X - base[n]).sum(1) / np.abs(base[n]).sum(1))))
        out.append(row)
        print(kind, v, {k: round(row[k]['hter'], 2) for k in row if isinstance(row[k], dict)},
              'L1', {k: round(row[k]['feat_l1'], 3) for k in row if isinstance(row[k], dict)}, flush=True)
    json.dump(out, open(f'{RESULTS}/illum_variants.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
