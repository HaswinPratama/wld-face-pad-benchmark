# WLD face presentation attack detection benchmark

Code for the paper *Weber Local Descriptor for face presentation attack detection: An intra-dataset, cross-dataset, and illumination benchmark* (manuscript under review).

The benchmark compares the Weber Local Descriptor (WLD) with LBP and color LBP (CTA) on five databases: OULU-NPU, MSU-MFSD, Replay-Attack, CelebA-Spoof and CASIA-HiFiMask. Every descriptor sees the same YuNet face crop and is classified by the same RBF-SVM, and the threshold is fixed on the development split before any test set is scored. The code also covers:

- an MLP and a MobileNetV3-Small baseline,
- OULU-NPU Protocols 1–4,
- multi-source leave-one-database-out,
- a controlled illumination sweep (gain, offset, gamma, color cast),
- three gain-invariant WLD variants.

## Repository layout

```
benchmark/          the pipeline (one script per stage, run with python -I)
  common.py           paths, database names, random seed
  manifest.py         subject-disjoint splits, bona fide : attack = 1:3
  cache.py            YuNet face detection, 64x64 and 112x112 crops
  features.py         LBP (531-D), CTA (3,186-D), WLD (144-D)
  wld_extractor.py    WLD implementation (M=6, T=8, 3x3 neighbourhood)
  features_rgb.py     WLD-RGB, WLD-Yrg and gray-world WLD variants
  train_eval.py       SVM / MLP training, dev-EER threshold, scoring, leave-one-out
  run_all.py          runs the SVM and MLP grid in parallel
  cnn.py              MobileNetV3-Small baseline
  illum.py            illumination sweep on the OULU-NPU test split
  illum_variants.py   the same sweep for the WLD variants
  timing.py           per-frame cost on one CPU thread
  analysis.py         subject-level bootstrap CIs and paired tests -> results/analysis.json
  metrics.py          EER, APCER/BPCER/HTER, AUC
paper/make_tables.py  writes the LaTeX tables of the paper from analysis.json
published/            result files behind the numbers in the paper
splits/               the exact train/dev/test lists used (one row per image or video frame)
run_pipeline.sh       the whole pipeline in order
```

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the YuNet face detector `face_detection_yunet_2023mar.onnx` from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and put it in `models/`.

## Data

The databases are not part of this repository. Request them from their owners and follow their licences. Point `PAD_DATA` to a folder with this layout:

```
oulu-npu/raw-images/<split>/<class>/<phone>_<session>_<user>_<file>_frame.jpg   one frame per video
oulu-npu/ratio-1-3/raw-images/...                                              the 1:3 subset (see splits/oulu.csv.gz)
msu-mfsd/raw-images/<split>/<class>/<video>_frame_<n>.jpg
replay-attack/raw-videos/{train,devel,test}/{real,attack/fixed,attack/hand}/*.mov
celeba-spoof/raw-images/<split>/<class>/*.jpg
casia-hifimask/raw-images/{valid,test}/{real,spoof}/*.png
casia-hifimask/raw-images/train/{real,spoof}/*.png                             or set HIFI_TRAIN
```

`splits/*.csv.gz` lists every image (or, for Replay-Attack, every video frame) used, with its split, label, subject and attack type. `manifest.py` rebuilds the same lists from the raw folders. Compare its output with these files to check that your copy of a database matches ours.

## Running

```
PAD_DATA=/path/to/databases ./run_pipeline.sh
```

The script runs every stage in order and skips any step whose output already exists, so it can be stopped and restarted. Results go to `results/`, logs to `logs/`. `WORKERS` sets the number of parallel training jobs (default 4).

To rebuild only the paper's tables from the published results:

```
python3 -I paper/make_tables.py        # -> paper/generated/*.tex
```

## Conventions

- Label 1 is bona fide and 0 is attack. A higher score means more likely bona fide.
- The threshold is the equal-error-rate point on the development split of the training database. It is then kept fixed for every test set.
- FAR is the APCER pooled over attack types, FRR is the BPCER, and HTER is their mean.
- Confidence intervals use a subject-level bootstrap with 2,000 resamples, because frames of the same person are not independent.

## Licence

The code is released under the MIT licence (see `LICENSE`). The databases keep their own licences.
