"""Build subject-disjoint, real:attack = 1:3 split manifests for the five databases.

Output: manifests/<ds>.csv (main benchmark) and manifests/oulu_full.csv (all OULU-NPU videos,
used for the official Protocols 1-4). Columns:
  key, ds, split, label (1 bona fide / 0 attack), subject, video, pai, m1, m2, m3, src, frame

* OULU-NPU   users 1-20 / 21-35 / 36-55 (official partition), one frame per video; main
             benchmark = the 1:3 subset in oulu-npu/ratio-1-3. m1 phone, m2 session, m3 file id.
* MSU-MFSD   official subject lists (15 train / 20 test); 5 of the 15 training subjects form
             the development split. 30 evenly spaced frames per video. Natively 1:3 by video.
* Replay-Att official client split (train 15 / devel 15 / test 20). 4 bona fide videos and
             12 of the 20 attack videos per client (6 per lighting condition) -> 1:3.
             30 evenly spaced frames per video, read from the .mov files. m1 lighting, m2 support.
* CelebA-Sp  no official subject lists available locally: subjects (file prefix) are split
             70/15/15, then the majority class is subsampled to 1:3; train capped at 24k.
* HiFiMask   Protocol 1 subjects (45 train / 6 dev / 24 test). The local "valid" folder holds
             the 24-subject set and becomes test; the local "test" folder (6 subjects) becomes
             dev. Train: 24k-image random subset (6k bona fide + 18k mask) of the 45-subject
             training images (HIFI_TRAIN in common.py). m1 scene, m2 light, m3 sensor; pai = mask type.
"""
import csv, os, re, random, subprocess, collections
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import DATA, MANIFESTS, SEED, HIFI_TRAIN

FIELDS = ['key', 'ds', 'split', 'label', 'subject', 'video', 'pai', 'm1', 'm2', 'm3', 'src', 'frame']
FRAMES_PER_VIDEO = 30


def write(name, rows):
    keys = [r['key'] for r in rows]
    assert len(keys) == len(set(keys)), f'duplicate keys in {name}'
    with open(f'{MANIFESTS}/{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    c = collections.Counter((r['split'], r['label']) for r in rows)
    subj = {s: len({r['subject'] for r in rows if r['split'] == s}) for s in ('train', 'dev', 'test')}
    vids = {s: len({r['video'] for r in rows if r['split'] == s}) for s in ('train', 'dev', 'test')}
    print(f'{name:10s}', {s: f'{c[(s, 1)]}:{c[(s, 0)]}' for s in ('train', 'dev', 'test')},
          'subjects', subj, 'videos', vids)
    for a in ('train', 'dev', 'test'):
        for b in ('train', 'dev', 'test'):
            if a < b:
                sa = {r['subject'] for r in rows if r['split'] == a}
                sb = {r['subject'] for r in rows if r['split'] == b}
                assert not (sa & sb), f'{name}: subjects shared between {a} and {b}'


def files(root):
    for split in sorted(os.listdir(root)):
        if not os.path.isdir(f'{root}/{split}'):
            continue
        for cls in sorted(os.listdir(f'{root}/{split}')):
            p = f'{root}/{split}/{cls}'
            if os.path.isdir(p):
                for f in sorted(os.listdir(p)):
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                        yield split, cls, f, f'{p}/{f}'


def oulu():
    def row(f, src):
        p, s, u, fid = (int(x) for x in f.split('_')[:4])
        split = 'train' if u <= 20 else 'dev' if u <= 35 else 'test'
        pai = 'bona' if fid == 1 else 'print' if fid in (2, 3) else 'replay'
        return dict(key=f'oulu/{f}', ds='oulu', split=split, label=int(fid == 1), subject=u,
                    video=f'{p}_{s}_{u}_{fid}', pai=pai, m1=p, m2=s, m3=fid, src=src, frame=-1)
    full = [row(f, src) for _, _, f, src in files(f'{DATA}/oulu-npu/raw-images')]
    write('oulu_full', full)
    keep = {f for _, _, f, _ in files(f'{DATA}/oulu-npu/ratio-1-3/raw-images')}
    write('oulu', [r for r in full if r['key'].split('/', 1)[1] in keep])


MSU_TRAIN = [2, 3, 5, 6, 7, 8, 9, 11, 12, 21, 22, 34, 53, 54, 55]
MSU_TEST = [1, 13, 14, 23, 24, 26, 28, 29, 30, 32, 33, 35, 36, 37, 39, 42, 48, 49, 50, 51]


def msu():
    dev = set(random.Random(SEED).sample(MSU_TRAIN, 5))
    vids = collections.defaultdict(list)
    for _, _, f, src in files(f'{DATA}/msu-mfsd/raw-images'):
        vids[f.split('_frame')[0]].append((int(re.search(r'frame_(\d+)', f).group(1)), f, src))
    rows = []
    for v, fr in sorted(vids.items()):
        m = re.match(r'(real|spoof)_client(\d+)_(android|laptop)_SD_(?:(.*)_)?scene01$', v)
        assert m, v
        kind, c, dev_type, inst = m.group(1), int(m.group(2)), m.group(3), m.group(4) or 'bona'
        split = 'test' if c in MSU_TEST else 'dev' if c in dev else 'train'
        assert c in MSU_TEST or c in MSU_TRAIN, c
        pai = 'bona' if kind == 'real' else 'print' if 'printed' in inst else 'replay'
        fr.sort()
        for i in np.unique(np.linspace(0, len(fr) - 1, FRAMES_PER_VIDEO).round().astype(int)):
            _, f, src = fr[i]
            rows.append(dict(key=f'msu/{f}', ds='msu', split=split, label=int(kind == 'real'),
                             subject=c, video=v, pai=pai, m1=dev_type, m2=inst, m3='', src=src, frame=-1))
    write('msu', rows)


def replay():
    base = f'{DATA}/replay-attack/raw-videos'
    rows = []
    for sp, split in (('train', 'train'), ('devel', 'dev'), ('test', 'test')):
        att = collections.defaultdict(list)
        for f in sorted(os.listdir(f'{base}/{sp}/real')):
            if not f.endswith('.mov'):
                continue
            c = int(re.search(r'client(\d+)', f).group(1))
            light = 'adverse' if 'adverse' in f else 'controlled'
            rows += vid_rows(f'{sp}/real/{f}', f'{base}/{sp}/real/{f}', split, 1, c, 'bona', light, '')
        for sup in ('fixed', 'hand'):
            for f in sorted(os.listdir(f'{base}/{sp}/attack/{sup}')):
                if f.endswith('.mov'):
                    c = int(re.search(r'client(\d+)', f).group(1))
                    att[c].append((sup, f))
        for c, lst in sorted(att.items()):
            assert len(lst) == 20, (c, len(lst))
            rng = random.Random(SEED * 1000 + c)
            for light in ('adverse', 'controlled'):
                pool = sorted(x for x in lst if x[1].endswith(f'_{light}.mov'))
                for sup, f in rng.sample(pool, 6):
                    pai = f.split('_')[1]          # print / mobile / highdef
                    rows += vid_rows(f'{sp}/attack/{sup}/{f}', f'{base}/{sp}/attack/{sup}/{f}',
                                     split, 0, c, pai, light, sup)
    write('replay', rows)


def vid_rows(rel, src, split, label, subject, pai, m1, m2):
    v = rel.rsplit('.', 1)[0]
    return [dict(key=f'replay/{v}#{i}', ds='replay', split=split, label=label, subject=subject,
                 video=v, pai=pai, m1=m1, m2=m2, m3='', src=src, frame=i) for i in range(FRAMES_PER_VIDEO)]


def celeba():
    by_subj = collections.defaultdict(list)
    for _, cls, f, src in files(f'{DATA}/celeba-spoof/raw-images'):
        by_subj[f.split('_')[0]].append((f, int(cls == 'real'), src))
    subs = sorted(by_subj); random.Random(SEED).shuffle(subs)
    n = len(subs); cut = {s: ('train' if i < 0.70 * n else 'dev' if i < 0.85 * n else 'test') for i, s in enumerate(subs)}
    rng = random.Random(SEED)
    rows = []
    for split, cap in (('train', 24000), ('dev', None), ('test', None)):
        items = [(s, f, y, src) for s in subs if cut[s] == split for f, y, src in by_subj[s]]
        real = [x for x in items if x[2] == 1]; att = [x for x in items if x[2] == 0]
        nr = min(len(real), len(att) // 3)
        if cap:
            nr = min(nr, cap // 4)
        real = rng.sample(real, nr); att = rng.sample(att, 3 * nr)
        rows += [dict(key=f'celeba/{f}', ds='celeba', split=split, label=y, subject=int(s), video=f.rsplit('.', 1)[0],
                      pai='bona' if y else 'attack', m1='', m2='', m3='', src=src, frame=-1)
                 for s, f, y, src in sorted(real + att)]
    write('celeba', rows)


def hifi():
    def row(f, src, split):
        sk, su, mk, sc, li, se = f.rsplit('.', 1)[0].split('_')[:6]
        return dict(key=f'hifi/{f}', ds='hifi', split=split, label=int(mk == '0'), subject=int(su),
                    video='_'.join((sk, su, mk, sc, li, se)), pai='bona' if mk == '0' else f'mask{mk}',
                    m1=int(sc), m2=int(li), m3=int(se), src=src, frame=-1)
    rows = []
    for local, split in (('valid', 'test'), ('test', 'dev')):
        for cls in ('real', 'spoof'):
            p = f'{DATA}/casia-hifimask/raw-images/{local}/{cls}'
            rows += [row(f, f'{p}/{f}', split) for f in sorted(os.listdir(p)) if f.endswith('.png')]
    listing = f'{MANIFESTS}/hifi_train_listing.txt'
    if not os.path.exists(listing):
        out = []
        for cls in ('real', 'spoof'):
            if HIFI_TRAIN.startswith('gs://'):
                r = subprocess.run(['gcloud', 'storage', 'ls', f'{HIFI_TRAIN}/{cls}/'], capture_output=True, text=True, check=True)
                out += [l.strip() for l in r.stdout.splitlines() if l.strip().endswith('.png')]
            else:
                p = f'{HIFI_TRAIN}/{cls}'
                out += [f'{p}/{f}' for f in sorted(os.listdir(p)) if f.endswith('.png')]
        open(listing, 'w').write('\n'.join(out) + '\n')
    urls = open(listing).read().split()
    real = [u for u in urls if '/real/' in u]; att = [u for u in urls if '/spoof/' in u]
    rng = random.Random(SEED)
    for u in sorted(rng.sample(real, 6000) + rng.sample(att, 18000)):
        rows.append(row(u.rsplit('/', 1)[1], u, 'train'))
    write('hifi', rows)


if __name__ == '__main__':
    oulu(); msu(); replay(); celeba(); hifi()
