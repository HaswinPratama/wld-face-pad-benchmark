"""Decode every image once, detect the face, and cache the network/descriptor inputs.

Per image: whole frame resized to 64x64 (INTER_AREA, as in the original pipelines), face crop
resized to 64x64, face crop at 112x112 (JPEG q95, for the CNN), the face box in original
coordinates, and whether YuNet found a face (otherwise a centred square crop is used).

Face crop: square of side 1.2 * max(w, h) of the highest-scoring YuNet box, centred on the box,
shifted to lie inside the frame.

usage: cache.py <ds> [--rows manifest.csv] [--remap DIR] [--shard NAME]
  --remap DIR: read every src from DIR/<basename(src)> (for images copied to another folder)
"""
import argparse, csv, os, sys, time, collections
import numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MANIFESTS, CACHE, YUNET

CROP_SCALE = 1.2
DET_MAX_SIDE = 640
_det = None


def _init():
    global _det
    cv2.setNumThreads(1)
    _det = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.6, 0.3, 5000)


def face_box(img):
    h, w = img.shape[:2]
    s = min(1.0, DET_MAX_SIDE / max(h, w))
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    _det.setInputSize((sm.shape[1], sm.shape[0]))
    _, faces = _det.detect(sm)
    if faces is None or len(faces) == 0:
        return None
    f = faces[np.argmax(faces[:, -1])]
    return np.array(f[:4] / s, np.float32), float(f[-1])


def square_crop(img, box):
    h, w = img.shape[:2]
    if box is None:
        side = min(h, w); cx, cy = w / 2, h / 2
    else:
        x, y, bw, bh = box
        side = min(CROP_SCALE * max(bw, bh), min(h, w)); cx, cy = x + bw / 2, y + bh / 2
    side = int(round(side))
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return img[y0:y0 + side, x0:x0 + side], (x0, y0, side)


def process(img):
    r = face_box(img)
    box, score = (r if r is not None else (None, 0.0))
    crop, sq = square_crop(img, box)
    whole64 = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    crop64 = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    crop112 = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode('.jpg', crop112, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return whole64, crop64, jpg.tobytes(), np.array(sq, np.int32), box is not None, score, img.shape[:2]


def work(task):
    src, items = task          # items: [(key, frame_slot)], frame_slot -1 for still images
    out = []
    if items[0][1] < 0:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            return [(items[0][0], None)]
        return [(items[0][0], process(img))]
    cap = cv2.VideoCapture(src); frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n_slots = max(s for _, s in items) + 1
    idx = np.linspace(0, len(frames) - 1, n_slots).round().astype(int)
    for key, slot in items:
        out.append((key, process(frames[idx[slot]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds'); ap.add_argument('--rows'); ap.add_argument('--remap'); ap.add_argument('--shard', default='')
    a = ap.parse_args()
    man = a.rows or f'{MANIFESTS}/{"oulu_full" if a.ds == "oulu" else a.ds}.csv'
    groups = collections.OrderedDict()
    for r in csv.DictReader(open(man)):
        src = r['src'] if not a.remap else os.path.join(a.remap, os.path.basename(r['src']))
        groups.setdefault(src, []).append((r['key'], int(r['frame'])))
    tasks = list(groups.items())
    keys, W, C, J, SQ, DET, SC, SH, bad = [], [], [], [], [], [], [], [], []
    t0 = time.time()
    with Pool(7, initializer=_init) as pool:
        for i, res in enumerate(pool.imap(work, tasks, chunksize=8)):
            for key, v in res:
                if v is None:
                    bad.append(key); continue
                keys.append(key); W.append(v[0]); C.append(v[1]); J.append(v[2]); SQ.append(v[3])
                DET.append(v[4]); SC.append(v[5]); SH.append(v[6])
            if i % 2000 == 0:
                print(f'{a.ds}{a.shard}: {i}/{len(tasks)} sources, {len(keys)} images, {time.time() - t0:.0f}s', flush=True)
    name = f'{CACHE}/{a.ds}{"_" + a.shard if a.shard else ""}'
    np.savez(name + '.npz', keys=np.array(keys), whole64=np.stack(W), crop64=np.stack(C),
             square=np.stack(SQ), det=np.array(DET), det_score=np.array(SC, np.float32), shape=np.array(SH, np.int32))
    jo = np.empty(len(J), object); jo[:] = J
    np.save(name + '_crop112.npy', jo, allow_pickle=True)
    print(f'{a.ds}{a.shard}: {len(keys)} images cached, face found in {np.mean(DET) * 100:.2f}%, '
          f'{len(bad)} unreadable {bad[:3]}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
