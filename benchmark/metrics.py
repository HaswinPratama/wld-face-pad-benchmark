"""Metrics. Label 1 = bona fide, 0 = attack; accept as bona fide if score >= t.

FAR = APCER (pooled) = fraction of attacks accepted; FRR = BPCER = fraction of bona fide rejected.
"""
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


def eer_threshold(s, y):
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    t = thr[i] if np.isfinite(thr[i]) else thr[i + 1]
    return float(t), float((fpr[i] + fnr[i]) / 2)


def threshold_at_bpcer(s, y, bpcer):
    """Largest threshold whose BPCER (bona fide rejected) on (s, y) does not exceed `bpcer`."""
    b = np.sort(s[y == 1])
    k = int(np.floor(bpcer * len(b)))
    return float(b[k]) if k < len(b) else float(b[-1])


def rates(s, y, t):
    far = float(np.mean(s[y == 0] >= t)) * 100
    frr = float(np.mean(s[y == 1] < t)) * 100
    return far, frr, (far + frr) / 2


def summary(s, y, t, pai=None):
    far, frr, hter = rates(s, y, t)
    out = dict(far=far, frr=frr, hter=hter, eer=eer_threshold(s, y)[1] * 100,
               auc=float(roc_auc_score(y, s)))
    if pai is not None:
        per = {p: float(np.mean(s[(pai == p) & (y == 0)] >= t)) * 100 for p in np.unique(pai[y == 0])}
        out['apcer_per_pai'] = per
        out['apcer_max'] = max(per.values())
        out['acer'] = (out['apcer_max'] + frr) / 2
    return out


def cluster_bootstrap(groups, fn, n=2000, seed=0):
    """Percentile CI of fn(index_array) resampling whole groups (subjects) with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals
