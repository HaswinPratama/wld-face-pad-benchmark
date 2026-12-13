"""Run every training job (SVM grid, MLP seeds, OULU-NPU protocols) with a process pool.
Skips jobs whose result file exists. usage: run_all.py <stage> [workers]"""
import os, subprocess, sys
from multiprocessing.pool import ThreadPool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATASETS, FEATURES, LOGS
PY = sys.executable
DESCS = ('wld', 'lbp', 'cta')


def jobs(stage):
    if stage == 'svm':
        # CTA first: the slowest jobs start early
        return [(f'{RESULTS}/svm/{t}_{i}_{d}.json', ['svm', t, d, i]) for d in ('cta', 'lbp', 'wld')
                for i in ('crop', 'whole') for t in DATASETS]
    if stage == 'mlp':
        return [(f'{RESULTS}/mlp/{t}_crop_{d}_s{s}.json', ['mlp', t, d, 'crop', str(s)]) for s in range(5)
                for d in DESCS for t in DATASETS]
    if stage == 'protocols':
        return [(f'{RESULTS}/protocols/svm_crop_{d}.json', ['oulu_protocols', d, 'crop', 'svm']) for d in DESCS]


def go(job):
    out, args = job
    if os.path.exists(out):
        return
    train = args[1] if args[0] in ('svm', 'mlp') else 'oulu'
    if not os.path.exists(f'{FEATURES}/{train}_keys.npy'):
        print('WAIT', ' '.join(args), '(no features yet)', flush=True); return
    log = open(f'{LOGS}/' + '_'.join(args) + '.log', 'w')
    r = subprocess.run([PY, '-I', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_eval.py')] + args, stdout=log, stderr=subprocess.STDOUT)
    print(('OK  ' if r.returncode == 0 else 'FAIL') + ' ' + ' '.join(args), flush=True)


if __name__ == '__main__':
    stage = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    with ThreadPool(n) as p:
        p.map(go, jobs(stage), chunksize=1)
    print('STAGE DONE', stage)
