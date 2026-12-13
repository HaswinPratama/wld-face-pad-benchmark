"""Photometrically motivated WLD variants (144-D each) for the face crops of one database.

  wldrgb : WLD on R, G, B. A gain on each RGB channel (global gain or a von Kries color cast)
           leaves the Weber ratio and the Sobel orientation of that channel unchanged.
  wldyrg : WLD on Y and on the chromaticities r = R/(R+G+B), g = G/(R+G+B); a global gain leaves
           r and g unchanged pixel by pixel and Y's WLD unchanged (Proposition 1(ii)).
  wldgw  : WLD on Y, Cb, Cr computed (in floating point, unclipped) after dividing each RGB channel
           by its mean over the crop ("gray world"); a gain on each RGB channel cancels exactly.


A gain on each RGB channel (global gain or a von Kries color cast) multiplies every pixel of that
channel by a constant, which leaves the Weber ratio and the Sobel orientation unchanged; in Cb/Cr
the same gain becomes a gain plus an offset (Proposition 1(iv) of the paper).

The 64x64 crops are rebuilt from the original images with the face squares stored in
features/<ds>_meta.npz (same crop, same INTER_AREA resize as cache.py), so WLD-RGB sees exactly the
pixels the other descriptors saw. As a check, WLD-YCbCr is recomputed from the rebuilt crop and
compared with the stored features/<ds>_crop_wld.npy.

usage: features_rgb.py <ds> [--rows csv] [--remap DIR] [--part NAME]   -> features/parts/<ds>_<part>.npz
       features_rgb.py assemble <ds>                                  -> features/<ds>_crop_<variant>.npy
"""
import argparse, collections, csv, glob, os, sys, time
import numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, FEATURES
import features as F

PARTS = f'{FEATURES}/parts'
_sq = None


def _init(sq):
    global _sq
    F._init(); _sq = sq


VARIANTS = ('wldrgb', 'wldyrg', 'wldgw')


def ycc_float(b, g, r):
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 128 + 0.564 * (b - y), 128 + 0.713 * (r - y)


def describe(img):
    wld = F._wld
    ch = lambda planes: np.concatenate([wld.extract_wld_features(np.asarray(c, np.float32)) for c in planes])
    f = img.astype(np.float32); b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    out = {'wldrgb': ch((r, g, b))}
    s = b + g + r + 1e-6
    out['wldyrg'] = ch((cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0], 255 * r / s, 255 * g / s))
    m = f.reshape(-1, 3).mean(0) + 1e-6
    out['wldgw'] = ch(ycc_float(*(128 * f[:, :, i] / m[i] for i in range(3))))
    out['wldycc'] = wld.extract_color_wld_features(img, 'YCbCr').reshape(3, 48)[[0, 2, 1]].ravel()
    return {k: v.astype(np.float32) for k, v in out.items()}


def crop64(img, sq):
    x0, y0, side = (int(v) for v in sq)
    return cv2.resize(img[y0:y0 + side, x0:x0 + side], (64, 64), interpolation=cv2.INTER_AREA)


def work(task):
    src, items = task
    if items[0][1] < 0:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            return [(items[0][0], None)]
        return [(items[0][0], describe(crop64(img, _sq[items[0][0]])))]
    cap = cv2.VideoCapture(src); frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n_slots = max(s for _, s in items) + 1
    idx = np.linspace(0, len(frames) - 1, n_slots).round().astype(int)
    return [(key, describe(crop64(frames[idx[slot]], _sq[key]))) for key, slot in items]


def run(ds, rows_csv, remap, part):
    meta = np.load(f'{FEATURES}/{ds}_meta.npz')
    sq = dict(zip(meta['keys'], meta['square']))
    man = rows_csv or f'{MANIFESTS}/{"oulu_full" if ds == "oulu" else ds}.csv'
    groups = collections.OrderedDict()
    for r in csv.DictReader(open(man)):
        if not remap and r['src'].startswith('gs://'):
            continue
        src = r['src'] if not remap else os.path.join(remap, os.path.basename(r['src']))
        groups.setdefault(src, []).append((r['key'], int(r['frame'])))
    t0 = time.time(); keys, V, bad = [], [], []
    with Pool(7, initializer=_init, initargs=(sq,)) as pool:
        for res in pool.imap(work, list(groups.items()), chunksize=8):
            for k, v in res:
                if v is None:
                    bad.append(k); continue
                keys.append(k); V.append(v)
    os.makedirs(PARTS, exist_ok=True)
    np.savez(f'{PARTS}/{ds}_{part}.npz', keys=np.array(keys), **{n: np.stack([v[n] for v in V]) for n in VARIANTS + ('wldycc',)})
    print(f'{ds} {part}: {len(keys)} crops, {len(bad)} unreadable {bad[:3]}, {time.time() - t0:.0f}s', flush=True)


def assemble(ds, allow_missing=False):
    """allow_missing: rows without features (HiFiMask training images that no model uses) become NaN;
    train_eval.py refuses NaN rows, so a model can never silently train on them."""
    keys = np.load(f'{FEATURES}/{ds}_keys.npy')
    parts = [np.load(f) for f in sorted(glob.glob(f'{PARTS}/{ds}_*.npz'))]
    pk = np.concatenate([p['keys'] for p in parts])
    pos = {k: i for i, k in enumerate(pk)}
    missing = [k for k in keys if k not in pos]
    assert allow_missing or not missing, f'{len(missing)} keys missing, e.g. {missing[:3]}'
    have = np.array([k in pos for k in keys])
    idx = np.array([pos[k] for k in keys[have]])
    print(f'{ds}: {have.sum()} of {len(keys)} rows have features')
    ycc = np.concatenate([p['wldycc'] for p in parts])[idx]
    ref = np.load(f'{FEATURES}/{ds}_crop_wld.npy')[have].astype(np.float32)
    err = np.abs(ycc.astype(np.float16).astype(np.float32) - ref).max(1)
    print(f'{ds}: check against stored WLD-YCbCr: max |diff| {err.max():.2e}, rows with diff > 1e-3: {(err > 1e-3).sum()}')
    for n in VARIANTS:
        X = np.full((len(keys), 144), np.nan, np.float16)
        X[have] = np.concatenate([p[n] for p in parts])[idx]
        np.save(f'{FEATURES}/{ds}_crop_{n}.npy', X)
        print(f'{ds}: wrote {ds}_crop_{n}.npy {X.shape}')


if __name__ == '__main__':
    if sys.argv[1] == 'assemble':
        for d in sys.argv[2:]:
            if not d.startswith('--'):
                assemble(d, allow_missing='--allow-missing' in sys.argv)
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('ds'); ap.add_argument('--rows'); ap.add_argument('--remap'); ap.add_argument('--part', default='local')
        a = ap.parse_args()
        run(a.ds, a.rows, a.remap, a.part)
