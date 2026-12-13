"""Shared paths and helpers for the protocol-controlled WLD / LBP / CTA / CNN benchmark.

Label convention everywhere in this folder: label 1 = bona fide (genuine), 0 = attack.
Scores: higher = more likely bona fide. A sample is accepted as bona fide if score >= threshold.
"""
import os

# Repository root; every generated folder (manifests, cache, features, results, logs) lives under it.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Folder that holds the five databases (see README.md for the expected layout).
DATA = os.environ.get('PAD_DATA', os.path.join(ROOT, 'data'))
MANIFESTS = f'{ROOT}/manifests'
CACHE = f'{ROOT}/cache'
FEATURES = f'{ROOT}/features'
RESULTS = f'{ROOT}/results'
YUNET = f'{ROOT}/models/face_detection_yunet_2023mar.onnx'
LOGS = f'{ROOT}/logs'
# CASIA-HiFiMask training images (Protocol 1, 45 subjects): a local folder with real/ and spoof/
# subfolders, or a gs:// prefix with the same layout.
HIFI_TRAIN = os.environ.get('HIFI_TRAIN', os.path.join(DATA, 'casia-hifimask', 'raw-images', 'train'))

DATASETS = ['oulu', 'msu', 'celeba', 'hifi', 'replay']
NAMES = {'oulu': 'OULU-NPU', 'msu': 'MSU-MFSD', 'celeba': 'CelebA-Spoof',
         'hifi': 'CASIA-HiFiMask', 'replay': 'Replay-Attack'}
SEED = 13

for d in (MANIFESTS, CACHE, FEATURES, RESULTS, LOGS):
    os.makedirs(d, exist_ok=True)
