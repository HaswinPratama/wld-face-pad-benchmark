"""Aggregate every result into results/analysis.json (all numbers used in the paper).

Methods: LBP, CTA, WLD = RBF SVM on face crops (main); *_whole = the same on whole frames;
         *_mlp = MLP (5 seeds); CNN = MobileNetV3-Small (seeds).
Statistics: 95% CIs and paired tests by subject-level (cluster) bootstrap, 2,000 resamples,
because frames of one subject are not independent (McNemar/DeLong would assume they are).
"""
import csv, glob, json, os, sys
import numpy as np
from scipy.stats import hypergeom
from sklearn.metrics import roc_curve, roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, RESULTS, DATASETS
from metrics import eer_threshold, rates, summary, cluster_bootstrap, threshold_at_bpcer

DESCS = ('lbp', 'cta', 'wld')
NB = int(os.environ.get('NB', 2000))          # NB=30 for a quick dry run
OUT = os.environ.get('ANALYSIS_OUT', None)
META = {ds: {r['key']: r for r in csv.DictReader(open(f'{MANIFESTS}/{ds}.csv'))} for ds in DATASETS}


def load(kind, train, desc, inp='crop', seed=None):
    name = f'{train}_{inp}_{desc}' + ('' if seed is None else f'_s{seed}')
    f = f'{RESULTS}/{kind}/{name}.npz'
    j = f.replace('.npz', '.json')
    return (dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None,   # MLP: only the json is kept
            json.load(open(j)) if os.path.exists(j) else None)


def seeds(kind, train, desc):
    return sorted(int(f.rsplit('_s', 1)[1][:-5]) for f in glob.glob(f'{RESULTS}/{kind}/{train}_crop_{desc}_s*.json'))


def models(train):
    """Main models trained on `train`: (name, npz, thr)."""
    out = {}
    for d in DESCS:
        z, j = load('svm', train, d)
        if z is not None:
            out[d.upper()] = (z, float(z['thr']))
    s = seeds('cnn', train, 'cnn')
    if s:
        z, j = load('cnn', train, 'cnn', seed=s[0])
        out['CNN'] = (z, float(z['thr']))
    return out


def test_arrays(z, ds):
    k = z[f'test_{ds}_keys']; s = z[f'test_{ds}_scores'].astype(np.float64); y = z[f'test_{ds}_labels']
    g = np.array([META[ds][kk]['subject'] for kk in k])
    return k, s, y, g


def hter_ci(s, y, g, t):
    lo, hi, _ = cluster_bootstrap(g, lambda i: rates(s[i], y[i], t)[2] if 0 < y[i].sum() < len(i) else None, NB)
    return [lo, hi]


def auc_ci(s, y, g):
    lo, hi, _ = cluster_bootstrap(g, lambda i: roc_auc_score(y[i], s[i]) if 0 < y[i].sum() < len(i) else None, NB)
    return [lo, hi]


def paired(sa, sb, y, g, ta, tb):
    """Bootstrap of (HTER_a - HTER_b) and (AUC_a - AUC_b); two-sided p from the bootstrap distribution."""
    def dh(i):
        if not 0 < y[i].sum() < len(i):
            return None
        return rates(sa[i], y[i], ta)[2] - rates(sb[i], y[i], tb)[2]

    def da(i):
        if not 0 < y[i].sum() < len(i):
            return None
        return roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i])
    out = {}
    for name, fn, point in (('d_hter', dh, rates(sa, y, ta)[2] - rates(sb, y, tb)[2]),
                            ('d_auc', da, roc_auc_score(y, sa) - roc_auc_score(y, sb))):
        lo, hi, v = cluster_bootstrap(g, fn, NB, seed=1)
        p = max(2 * min(np.mean(v <= 0), np.mean(v >= 0)), 1 / len(v))
        out[name] = dict(value=float(point), ci=[lo, hi], p=float(p))
    return out


def main():
    A = {}
    # ---------------- intra-dataset (main) ----------------
    A['intra'] = {}
    for ds in DATASETS:
        A['intra'][ds] = {}
        for m, (z, t) in models(ds).items():
            k, s, y, g = test_arrays(z, ds)
            r = summary(s, y, t, np.array([META[ds][kk]['pai'] for kk in k]))
            r['hter_ci'] = hter_ci(s, y, g, t); r['auc_ci'] = auc_ci(s, y, g)
            # operating points fixed on the development split
            for b in (1, 5):
                tb = threshold_at_bpcer(z['dev_scores'].astype(np.float64), z['dev_labels'], b / 100)
                far, frr, _ = rates(s, y, tb)
                r[f'apcer_at_dev_bpcer{b}'] = far; r[f'bpcer_at_dev_bpcer{b}'] = frr
            A['intra'][ds][m] = r
        sd = seeds('cnn', ds, 'cnn')
        if sd:
            hs = [load('cnn', ds, 'cnn', seed=x)[1]['test'][ds] for x in sd]
            A['intra'][ds]['CNN']['seeds'] = dict(n=len(sd), hter_mean=float(np.mean([h['hter'] for h in hs])),
                                                  hter_std=float(np.std([h['hter'] for h in hs], ddof=1)) if len(sd) > 1 else 0.0,
                                                  auc_mean=float(np.mean([h['auc'] for h in hs])))
        print('intra', ds, {m: round(v['hter'], 2) for m, v in A['intra'][ds].items()}, flush=True)

    # ---------------- paired significance (intra) ----------------
    A['significance'] = {}
    for ds in DATASETS:
        M = models(ds)
        if 'WLD' not in M:
            continue
        kw, sw, y, g = test_arrays(M['WLD'][0], ds)
        A['significance'][ds] = {}
        for other in ('LBP', 'CTA', 'CNN'):
            if other in M:
                ko, so, yo, _ = test_arrays(M[other][0], ds)
                assert (ko == kw).all()
                A['significance'][ds][f'WLD-{other}'] = paired(sw, so, y, g, M['WLD'][1], M[other][1])

    # ---------------- cross-dataset matrix ----------------
    A['cross'] = {}
    for tr in DATASETS:
        A['cross'][tr] = {}
        for m, (z, t) in models(tr).items():
            A['cross'][tr][m] = {}
            for te in DATASETS:
                if f'test_{te}_keys' not in z:
                    continue
                k, s, y, g = test_arrays(z, te)
                r = summary(s, y, t)
                A['cross'][tr][m][te] = dict(far=r['far'], frr=r['frr'], hter=r['hter'], auc=r['auc'], eer=r['eer'])
    A['cross_mean'] = {}
    for m in ('LBP', 'CTA', 'WLD', 'CNN'):
        cells = [A['cross'][tr][m][te] for tr in DATASETS if m in A['cross'][tr] for te in DATASETS
                 if te != tr and te in A['cross'][tr][m]]
        if cells:
            A['cross_mean'][m] = {k: float(np.mean([c[k] for c in cells])) for k in ('hter', 'auc', 'far', 'frr')}
            A['cross_mean'][m]['n'] = len(cells)
            A['cross_mean'][m]['auc_below_0.5'] = int(sum(c['auc'] < 0.5 for c in cells))
            A['cross_mean'][m]['per_train'] = {tr: float(np.mean([A['cross'][tr][m][te]['hter'] for te in DATASETS
                                                                  if te != tr and te in A['cross'][tr][m]])) for tr in DATASETS if m in A['cross'][tr]}

    # ---------------- whole frame vs face crop (SVM) ----------------
    A['input_ablation'] = {}
    for d in DESCS:
        for inp in ('crop', 'whole'):
            intra, cross = [], []
            per = {}
            for tr in DATASETS:
                z, j = load('svm', tr, d, inp)
                if j is None:
                    continue
                intra.append(j['test'][tr]['hter']); per[tr] = j['test'][tr]['hter']
                cross += [j['test'][te]['hter'] for te in DATASETS if te != tr and te in j['test']]
            if intra:
                A['input_ablation'][f'{d}_{inp}'] = dict(intra=per, intra_mean=float(np.mean(intra)),
                                                         cross_mean=float(np.mean(cross)) if cross else None)

    # ---------------- classifier: SVM vs MLP (5 seeds) ----------------
    A['classifier'] = {}
    for d in DESCS:
        for ds in DATASETS:
            sv = load('svm', ds, d)[1]
            ml = [load('mlp', ds, d, seed=x)[1] for x in seeds('mlp', ds, d)]
            if sv is None:
                continue
            e = dict(svm=sv['test'][ds]['hter'], svm_cross=float(np.mean([sv['test'][te]['hter'] for te in DATASETS if te != ds and te in sv['test']])))
            if ml:
                h = [j['test'][ds]['hter'] for j in ml]
                e.update(mlp_mean=float(np.mean(h)), mlp_std=float(np.std(h, ddof=1)) if len(h) > 1 else 0.0, mlp_n=len(h),
                         mlp_cross=float(np.mean([j['test'][te]['hter'] for j in ml for te in DATASETS if te != ds and te in j['test']])))
            A['classifier'][f'{d}_{ds}'] = e

    # ---------------- score fusion (z-score sum, dev statistics) ----------------
    A['fusion'] = {}
    combos = [('WLD', 'LBP'), ('WLD', 'CTA'), ('LBP', 'CTA'), ('LBP', 'CTA', 'WLD')]
    for tr in DATASETS:
        M = models(tr)
        A['fusion'][tr] = {}
        for combo in combos:
            if not all(c in M for c in combo):
                continue
            zs = [M[c][0] for c in combo]
            assert all((x['dev_keys'] == zs[0]['dev_keys']).all() for x in zs)
            mu = [x['dev_scores'].astype(np.float64).mean() for x in zs]; sd = [x['dev_scores'].astype(np.float64).std() for x in zs]
            fdev = np.mean([(x['dev_scores'] - a) / b for x, a, b in zip(zs, mu, sd)], 0)
            t, _ = eer_threshold(fdev, zs[0]['dev_labels'])
            res = {}
            for te in DATASETS:
                if not all(f'test_{te}_keys' in x for x in zs):
                    continue
                k, _, y, g = test_arrays(zs[0], te)
                fs = np.mean([(x[f'test_{te}_scores'] - a) / b for x, a, b in zip(zs, mu, sd)], 0)
                r = summary(fs, y, t); res[te] = dict(hter=r['hter'], auc=r['auc'], far=r['far'], frr=r['frr'])
            name = '+'.join(combo)
            single_best_intra = min(A['intra'][tr][c]['hter'] for c in combo)
            A['fusion'][tr][name] = dict(intra=res.get(tr), cross_mean=float(np.mean([v['hter'] for te, v in res.items() if te != tr])),
                                         best_single_intra=single_best_intra,
                                         best_single_cross=min(A['cross_mean'][c]['per_train'][tr] for c in combo))

    # ---------------- WLD channel ablation: Y only / Cb+Cr only, alone and fused with LBP ----------------
    A['wld_channels'] = {}
    for tr in DATASETS:
        M = models(tr)
        e = {}
        for d in ('wldy', 'wldc'):
            z, j = load('svm', tr, d)
            if z is None:
                continue
            e[d] = dict(intra=j['test'][tr]['hter'], auc=j['test'][tr]['auc'],
                        cross_mean=float(np.mean([j['test'][te]['hter'] for te in DATASETS if te != tr and te in j['test']])))
            if 'LBP' in M:
                zs = [M['LBP'][0], z]
                assert (zs[0]['dev_keys'] == z['dev_keys']).all()
                mu = [x['dev_scores'].astype(np.float64).mean() for x in zs]; sd = [x['dev_scores'].astype(np.float64).std() for x in zs]
                fdev = np.mean([(x['dev_scores'] - a) / b for x, a, b in zip(zs, mu, sd)], 0)
                t, _ = eer_threshold(fdev, zs[0]['dev_labels'])
                fh = {}
                for te in DATASETS:
                    if not all(f'test_{te}_keys' in x for x in zs):
                        continue
                    k, _, y, g = test_arrays(zs[0], te)
                    assert (k == z[f'test_{te}_keys']).all()
                    fs = np.mean([(x[f'test_{te}_scores'] - a) / b for x, a, b in zip(zs, mu, sd)], 0)
                    fh[te] = summary(fs, y, t)['hter']
                e[d]['fused_with_lbp'] = fh[tr]
                e[d]['fused_with_lbp_cross'] = float(np.mean([v for te, v in fh.items() if te != tr]))
        if e:
            A['wld_channels'][tr] = e

    # ---------------- error overlap at the frozen thresholds ----------------
    A['overlap'] = {}
    for ds in DATASETS:
        M = models(ds)
        if not all(c in M for c in ('LBP', 'CTA', 'WLD')):
            continue
        err = {}
        for c in ('LBP', 'CTA', 'WLD'):
            k, s, y, g = test_arrays(M[c][0], ds); t = M[c][1]
            err[c] = dict(fr=(y == 1) & (s < t), fa=(y == 0) & (s >= t), nb=int((y == 1).sum()), na=int((y == 0).sum()))
        A['overlap'][ds] = {}
        for a, b in (('LBP', 'CTA'), ('WLD', 'LBP'), ('WLD', 'CTA')):
            e = {}
            for kind, N in (('fr', err[a]['nb']), ('fa', err[a]['na'])):
                na, nb, both = int(err[a][kind].sum()), int(err[b][kind].sum()), int((err[a][kind] & err[b][kind]).sum())
                exp = na * nb / N
                e[kind] = dict(a=na, b=nb, shared=both, expected=exp, ratio=both / exp if exp else None,
                               p=float(hypergeom.sf(both - 1, N, na, nb)))
            A['overlap'][ds][f'{a}-{b}'] = e

    # ---------------- breakdowns ----------------
    A['oulu_session'] = {}; A['oulu_phone'] = {}
    for m, (z, t) in models('oulu').items():
        k, s, y, g = test_arrays(z, 'oulu')
        for key, col in (('oulu_session', 'm2'), ('oulu_phone', 'm1')):
            v = np.array([int(META['oulu'][kk][col]) for kk in k])
            A[key][m] = {int(u): dict(zip(('far', 'frr', 'hter'), rates(s[v == u], y[v == u], t))) for u in np.unique(v)}
    A['hifi_light'] = {}; A['hifi_scene'] = {}
    for m, (z, t) in models('hifi').items():
        k, s, y, g = test_arrays(z, 'hifi')
        for key, col in (('hifi_light', 'm2'), ('hifi_scene', 'm1')):
            v = np.array([int(META['hifi'][kk][col]) for kk in k])
            A[key][m] = {int(u): dict(zip(('far', 'frr', 'hter'), rates(s[v == u], y[v == u], t)), n=int((v == u).sum()))
                         for u in np.unique(v)}

    # ---------------- DET curves (test split, intra) ----------------
    A['det'] = {}
    for ds in ('oulu', 'hifi'):
        A['det'][ds] = {}
        for m, (z, t) in models(ds).items():
            k, s, y, g = test_arrays(z, ds)
            fpr, tpr, _ = roc_curve(y, s)
            idx = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
            A['det'][ds][m] = dict(apcer=fpr[idx].tolist(), bpcer=(1 - tpr[idx]).tolist())

    # ---------------- OULU-NPU official protocols ----------------
    A['protocols'] = {}
    for f in sorted(glob.glob(f'{RESULTS}/protocols/*.json')):
        name = os.path.basename(f)[:-5]
        R = json.load(open(f)); tab = {}
        for p in (1, 2, 3, 4):
            rs = [r for r in R if r['protocol'] == p]
            tab[p] = {k: dict(mean=float(np.mean([r[k] for r in rs])), std=float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0)
                      for k in ('apcer_max', 'frr', 'acer', 'auc')}
        A['protocols'][name] = tab

    # ---------------- WLD variants that restore the invariance ----------------
    A['variants'] = {}
    groups = {'multiplicative': lambda r: (r['kind'] == 'gain' and r['value'] < 1) or r['kind'] in ('warm', 'cool'),
              'brightening': lambda r: r['kind'] == 'gain' and r['value'] > 1,
              'offset_gamma': lambda r: r['kind'] in ('offset', 'gamma')}
    IV = json.load(open(f'{RESULTS}/illum_variants.json')) if os.path.exists(f'{RESULTS}/illum_variants.json') else []
    I0 = json.load(open(f'{RESULTS}/illum.json')) if os.path.exists(f'{RESULTS}/illum.json') else []
    for v in ('wld', 'wldrgb', 'wldyrg', 'wldgw', 'lbp', 'cta'):
        e = {'intra': {}, 'auc': {}}
        cross = []
        for tr in DATASETS:
            z, j = load('svm', tr, v)
            if j is None:
                continue
            e['intra'][tr] = j['test'][tr]['hter']; e['auc'][tr] = j['test'][tr]['auc']
            cross += [j['test'][te]['hter'] for te in DATASETS if te != tr and te in j['test']]
        if not e['intra']:
            continue
        e['intra_mean'] = float(np.mean(list(e['intra'].values()))); e['n_intra'] = len(e['intra'])
        e['cross_mean'] = float(np.mean(cross)) if cross else None; e['n_cross'] = len(cross)
        pf = f'{RESULTS}/protocols/svm_crop_{v}.json'
        if os.path.exists(pf):
            R = json.load(open(pf))
            e['protocols'] = {p: float(np.mean([r['acer'] for r in R if r['protocol'] == p])) for p in (1, 2, 3, 4)}
        src = I0 if v in ('lbp', 'cta') else IV          # LBP/CTA sweep: illum.json; WLD variants: illum_variants.json
        if src and v in src[0]:
            base = src[0][v]['hter']
            e['sweep'] = {g: float(np.mean([r[v]['hter'] for r in src if fn(r)])) for g, fn in groups.items()}
            e['sweep_none'] = base
            e['sweep_worst'] = float(max(r[v]['hter'] for r in src))
        if v not in ('lbp', 'cta'):                       # natural lighting: CASIA-HiFiMask lighting codes
            z, j = load('svm', 'hifi', v)
            if z is not None:
                k, s_, y, g = test_arrays(z, 'hifi')
                lc = np.array([int(META['hifi'][kk]['m2']) for kk in k])
                e['hifi_light'] = {int(u): rates(s_[lc == u], y[lc == u], float(z['thr']))[2] for u in np.unique(lc)}
        A['variants'][v] = e

    # ---------------- multi-source leave-one-database-out ----------------
    A['loo'] = {}
    for held in DATASETS:
        A['loo'][held] = {}
        for name, desc in (('LBP', 'lbp'), ('CTA', 'cta'), ('WLD', 'wld'), ('WLD-Yrg', 'wldyrg')):
            f = f'{RESULTS}/loo/{held}_crop_{desc}.npz'
            if not os.path.exists(f):
                continue
            z = dict(np.load(f, allow_pickle=True)); t = float(z['thr'])
            k, s, y, g = test_arrays(z, held)
            r = summary(s, y, t, np.array([META[held][kk]['pai'] for kk in k]))
            r['hter_ci'] = hter_ci(s, y, g, t)
            A['loo'][held][name] = r
        sd = sorted(int(f.rsplit('_s', 1)[1][:-5]) for f in glob.glob(f'{RESULTS}/loo/{held}_crop_cnn_s*.json'))
        if sd:
            hs = [json.load(open(f'{RESULTS}/loo/{held}_crop_cnn_s{x}.json'))['test'][held] for x in sd]
            A['loo'][held]['CNN'] = dict(hter=float(np.mean([h['hter'] for h in hs])),
                                         hter_std=float(np.std([h['hter'] for h in hs], ddof=1)) if len(sd) > 1 else 0.0,
                                         auc=float(np.mean([h['auc'] for h in hs])), far=float(np.mean([h['far'] for h in hs])),
                                         frr=float(np.mean([h['frr'] for h in hs])), n=len(sd))
    A['loo_mean'] = {}
    for m in ('LBP', 'CTA', 'WLD', 'WLD-Yrg', 'CNN'):
        cells = [A['loo'][h][m] for h in DATASETS if m in A['loo'][h]]
        if cells:
            A['loo_mean'][m] = dict(hter=float(np.mean([c['hter'] for c in cells])), auc=float(np.mean([c['auc'] for c in cells])), n=len(cells))

    if os.path.exists(f'{RESULTS}/illum.json'):
        A['illum'] = json.load(open(f'{RESULTS}/illum.json'))
    if os.path.exists(f'{RESULTS}/timing.json'):
        A['timing'] = json.load(open(f'{RESULTS}/timing.json'))
    out = OUT or f'{RESULTS}/analysis.json'
    json.dump(A, open(out, 'w'), indent=1, default=float)
    print('written', out)


if __name__ == '__main__':
    main()
