"""Per-frame cost on one CPU core (Apple M2): face detection, descriptor extraction, classifier
inference, and model size. Writes results/timing.json."""
import json, os, sys, time
import numpy as np, cv2, joblib, torch, torch.nn as nn, torchvision
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, RESULTS, YUNET, DATA
import features as F
from skimage.feature import local_binary_pattern

cv2.setNumThreads(1); torch.set_num_threads(1)
F._init()
J = np.load(f'{CACHE}/oulu_crop112.npy', allow_pickle=True)[:200]
crops = [cv2.resize(cv2.imdecode(np.frombuffer(j, np.uint8), 1), (64, 64), interpolation=cv2.INTER_AREA) for j in J]


def t(fn, xs, rep=3):
    best = 1e9
    for _ in range(rep):
        t0 = time.perf_counter()
        for x in xs:
            fn(x)
        best = min(best, (time.perf_counter() - t0) / len(xs))
    return best * 1000


def lbp(img):
    return F.lbp_blocks(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def cta(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, [0, 2, 1]]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return np.concatenate([F.lbp_blocks(np.ascontiguousarray(c[:, :, k])) for c in (ycc, hsv) for k in range(3)])


def wld(img):
    return F._wld.extract_color_wld_features(img, 'YCbCr')


out = {'machine': 'Apple M2, 1 CPU thread', 'feature_ms': {}, 'classifier_ms': {}, 'model': {}}
for name, fn in (('lbp', lbp), ('cta', cta), ('wld', wld)):
    out['feature_ms'][name] = t(fn, crops)
    (sc, m) = joblib.load(f'{RESULTS}/svm/oulu_crop_{name}.joblib')
    X = np.stack([fn(c) for c in crops[:100]]).astype(np.float32)
    out['classifier_ms'][name] = t(lambda x: m.decision_function(sc.transform(x[None])), X)
    nsv, D = m.support_vectors_.shape
    out['model'][name] = dict(dim=int(D), n_sv=int(nsv), params=int(nsv * (D + 1)), mb_float32=nsv * (D + 1) * 4 / 1e6)
    # all five training databases
    out['model'][name]['n_sv_all'] = {}
    for ds in ('oulu', 'msu', 'celeba', 'hifi', 'replay'):
        f = f'{RESULTS}/svm/{ds}_crop_{name}.joblib'
        if os.path.exists(f):
            out['model'][name]['n_sv_all'][ds] = int(joblib.load(f)[1].support_vectors_.shape[0])
net = torchvision.models.mobilenet_v3_small(); net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2); net.eval()
x = torch.randn(1, 3, 112, 112)
with torch.no_grad():
    out['classifier_ms']['cnn'] = t(lambda _: net(x), range(50))
out['feature_ms']['cnn'] = 0.0
p = sum(v.numel() for v in net.parameters())
out['model']['cnn'] = dict(params=int(p), mb_float32=p * 4 / 1e6)
# face detection on a full OULU-NPU frame (1920x1080 -> 640 px) and the crop/resize step
import csv
src = [r['src'] for r in csv.DictReader(open(f'{os.path.dirname(os.path.abspath(__file__))}/manifests/oulu.csv'))][:30]
ims = [cv2.imread(s) for s in src]
det = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.6, 0.3, 5000)
def detect(img):
    s = 640 / max(img.shape[:2]); sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    det.setInputSize((sm.shape[1], sm.shape[0])); return det.detect(sm)
out['face_detection_ms'] = t(detect, ims)
json.dump(out, open(f'{RESULTS}/timing.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
