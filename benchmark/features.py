"""Compute LBP, CTA and WLD descriptors for every cached image (whole frame and face crop).

LBP  : grayscale, 3x3 blocks (21x21 px of the 64x64 image, as in the original code), uniform
       LBP u2 (skimage 'nri_uniform', P=8, R=1, 59 bins per block) -> 531-D.
       (The original code used method='uniform' = riu2 with 10 codes but 59 histogram bins, so 49
       of every 59 bins were always zero; this is the corrected version.)
CTA  : the same LBP on the six channels Y, Cb, Cr, H, S, V -> 3,186-D.
WLD  : the original WLDFeatureExtractor (M=6, T=8, R=1, N=8, global histogram) on Y, Cb, Cr
       (reordered from OpenCV's Y, Cr, Cb) -> 144-D.

usage: features.py <ds> [<ds> ...]      writes features/<ds>_{whole,crop}_{lbp,cta,wld}.npy and <ds>_keys.npy
                                         (plus <ds>_crop_wldy.npy and <ds>_crop_wldc.npy for the channel ablation)
"""
import glob, os, sys, time
import numpy as np, cv2
from multiprocessing import Pool
from skimage.feature import local_binary_pattern
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, FEATURES
from wld_extractor import WLDFeatureExtractor

_wld = None


def _init():
    global _wld
    cv2.setNumThreads(1)
    _wld = WLDFeatureExtractor(M=6, T=8, radius=1, num_neighbors=8, use_blocks=False)


def lbp_blocks(ch):
    b = ch.shape[0] // 3
    out = []
    for i in range(3):
        for j in range(3):
            code = local_binary_pattern(ch[i * b:(i + 1) * b, j * b:(j + 1) * b], 8, 1, method='nri_uniform')
            h, _ = np.histogram(code.ravel(), bins=59, range=(0, 59), density=True)
            out.append(h)
    return np.concatenate(out)


def describe(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, [0, 2, 1]]      # Y, Cb, Cr
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lbp = lbp_blocks(gray)
    cta = np.concatenate([lbp_blocks(np.ascontiguousarray(c[:, :, k])) for c in (ycc, hsv) for k in range(3)])
    wld = _wld.extract_color_wld_features(img, 'YCbCr').reshape(3, 48)[[0, 2, 1]].ravel()
    return lbp.astype(np.float32), cta.astype(np.float32), wld.astype(np.float32)


def work(img):
    return describe(img)


def load_cache(ds):
    shards = sorted(f for f in glob.glob(f'{CACHE}/{ds}*.npz'))
    parts = [np.load(f) for f in shards]
    keys = np.concatenate([p['keys'] for p in parts])
    np.savez(f'{FEATURES}/{ds}_meta.npz', keys=keys,
             **{k: np.concatenate([p[k] for p in parts]) for k in ('square', 'det', 'det_score', 'shape')})
    return keys, {k: np.concatenate([p[k] for p in parts]) for k in ('whole64', 'crop64')}, shards


def main(ds):
    keys, imgs, shards = load_cache(ds)
    print(ds, len(keys), 'images from', [os.path.basename(s) for s in shards], flush=True)
    np.save(f'{FEATURES}/{ds}_keys.npy', keys)
    for inp in ('crop', 'whole'):
        t0 = time.time()
        with Pool(7, initializer=_init) as pool:
            res = pool.map(work, list(imgs[f'{inp}64']), chunksize=64)
        for i, name in enumerate(('lbp', 'cta', 'wld')):
            np.save(f'{FEATURES}/{ds}_{inp}_{name}.npy', np.stack([r[i] for r in res]).astype(np.float16))
        print(f'{ds} {inp}: done in {time.time() - t0:.0f}s', flush=True)
    # channel ablation: the Y part (48-D) and the Cb+Cr part (96-D) of the face-crop WLD
    w = np.load(f'{FEATURES}/{ds}_crop_wld.npy')
    np.save(f'{FEATURES}/{ds}_crop_wldy.npy', w[:, :48])
    np.save(f'{FEATURES}/{ds}_crop_wldc.npy', w[:, 48:])


if __name__ == '__main__':
    for d in sys.argv[1:]:
        main(d)
