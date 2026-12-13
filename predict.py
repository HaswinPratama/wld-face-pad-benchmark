"""Score face images with the pretrained OULU-NPU models (LBP, CTA or WLD + RBF SVM).

usage: python3 -I predict.py IMAGE [IMAGE ...] [--desc lbp cta wld]

Each image goes through the same steps as the benchmark: YuNet face detection, a square crop of
1.2 times the larger side of the face box resized to 64x64, the descriptor, standardization and the
RBF SVM. The score is compared with the threshold fixed on the OULU-NPU development split
(score >= threshold: bona fide).

Before the first run:
  bash models/download_yunet.sh
  bash pretrained_models/download_models.sh
"""
import argparse, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'benchmark'))
import cache, features

DESCS = ('lbp', 'cta', 'wld')


def load_model(desc):
    path = os.path.join(HERE, 'pretrained_models', f'oulu_{desc}.npz')
    if not os.path.exists(path):
        sys.exit(f'{path} not found; run: bash pretrained_models/download_models.sh')
    return dict(np.load(path))


def svm_score(m, x):
    """Decision value of the RBF SVM: sum_i a_i exp(-gamma |z - sv_i|^2) + b, z = standardized x."""
    z = (x - m['mean']) / m['scale']
    d2 = ((m['support_vectors'] - z) ** 2).sum(1)
    return float(np.exp(-m['gamma'] * d2) @ m['dual_coef'] + m['intercept'])


def face_crop(img):
    r = cache.face_box(img)
    crop, _ = cache.square_crop(img, r[0] if r else None)
    return cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA), (r[1] if r else None)


def main():
    ap = argparse.ArgumentParser(description='Bona fide / attack decision for face images.')
    ap.add_argument('images', nargs='+')
    ap.add_argument('--desc', nargs='+', choices=DESCS, default=list(DESCS))
    a = ap.parse_args()
    if not os.path.exists(cache.YUNET):
        sys.exit(f'{cache.YUNET} not found; run: bash models/download_yunet.sh')
    models = {d: load_model(d) for d in a.desc}
    cache._init()
    features._init()
    for path in a.images:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f'{path}: cannot read the image')
            continue
        crop, det = face_crop(img)
        x = dict(zip(DESCS, features.describe(crop)))
        print(f'{path}  ({"face detected, confidence %.2f" % det if det is not None else "no face found, centre crop used"})')
        for d in a.desc:
            # the benchmark stored every feature vector as float16; round the same way
            s = svm_score(models[d], x[d].astype(np.float16).astype(np.float64))
            t = float(models[d]['threshold'])
            print(f'  {d.upper():3s}  score {s:+.3f}  threshold {t:+.3f}  ->  {"bona fide" if s >= t else "attack"}')


if __name__ == '__main__':
    main()
