<img src="imgs/pipeline.png" align="right" width=330>

<br>

# WLD Face PAD Benchmark
### [Paper](#citation) | [Results](#results) | [Pretrained models](#pretrained-models) | [Datasets](datasets/README.md)

Python implementation of a protocol-controlled benchmark of the **Weber Local Descriptor (WLD)** for face presentation attack detection (PAD). WLD, block-wise LBP, color-texture LBP (CTA) and a MobileNetV3-Small CNN share the same face crop, the same classifier for the descriptors (an RBF SVM) and a threshold frozen on development data. They are tested on five public databases: OULU-NPU, MSU-MFSD, Replay-Attack, CelebA-Spoof and CASIA-HiFiMask.

The figure on the right shows the WLD processing chain. LBP and CTA replace stages 2–3 with their own descriptors.

<br clear="right"/>

<img src="imgs/cross.png" width="1000px"/>

*Cross-dataset results. Each model is trained and thresholded on the row database and tested, with that frozen threshold, on the column database (O: OULU-NPU, M: MSU-MFSD, C: CelebA-Spoof, H: CASIA-HiFiMask, R: Replay-Attack). Top: HTER (%); bottom: AUC. The outlined diagonal is the intra-dataset result.*

**Weber Local Descriptor for face presentation attack detection: An intra-dataset, cross-dataset, and illumination benchmark**<br>
M. Haswin Anugrah Pratama, Achmad Rizal, Indrarini Dyah Irawati, Inung Wijayanto<br>
Telkom University, Bandung, Indonesia<br>
Manuscript, 2026.

This repository contains the full pipeline behind every number in the paper:
- subject-disjoint splits;
- face cropping;
- the descriptors and the gain-invariant WLD variants;
- SVM, MLP and CNN training;
- OULU-NPU Protocols 1–4;
- single- and multi-source leave-one-database-out;
- the illumination sweep;
- subject-level bootstrap statistics.

It also ships the exact split lists, the result files and pretrained OULU-NPU models. The code was written by [M. Haswin Anugrah Pratama](https://github.com/HaswinPratama).

## Main findings
- **WLD is not more robust to illumination than LBP.**
  - It has the highest error on the unseen-session OULU-NPU Protocol 1 (ACER 31.7%) and under every controlled lighting change.
  - Halving the image intensity nearly doubles its error (HTER from 11.9% to 21.1%).
- **The cause is WLD's chrominance histograms.**
  - They carry half of its information but are not invariant to gain.
  - Variants that restore the invariance (WLD-RGB, WLD-Yrg, gray-world WLD) no longer degrade under gains and color casts, but they lose accuracy and remain behind LBP.
- **CTA is the most accurate descriptor on every database.** When trained on four databases and tested on the fifth, the CNN generalizes best: its mean HTER is 31.1%, against 36.7–44.3% for the descriptors, with WLD the highest.
- **WLD is still useful as a complement.** Fused with LBP, it lowers LBP's error on all five databases.

## Results

### Intra-dataset
HTER (%) at the threshold frozen on the development split, with AUC in parentheses. The CNN figures are the mean over seeds.

| Database | LBP | CTA | WLD | CNN |
|---|---|---|---|---|
| OULU-NPU | 7.59 (0.978) | 2.59 (0.998) | 11.94 (0.947) | 3.69 (0.994) |
| MSU-MFSD | 9.71 (0.961) | 3.78 (0.996) | 10.12 (0.958) | 9.31 (0.966) |
| CelebA-Spoof | 15.59 (0.924) | 4.36 (0.990) | 15.03 (0.927) | 5.12 (0.988) |
| CASIA-HiFiMask | 25.47 (0.832) | 15.64 (0.923) | 34.13 (0.713) | 7.44 (0.981) |
| Replay-Attack | 5.69 (0.987) | 0.62 (1.000) | 4.51 (0.994) | 1.53 (0.998) |

### Leave-one-database-out
Each model is trained on the other four databases and tested on the held-out one. The table gives HTER (%) at the pooled development-EER threshold, with AUC in parentheses; CNN figures are the mean of three seeds.

| Held out | LBP | CTA | WLD | CNN |
|---|---|---|---|---|
| OULU-NPU | 34.2 (.68) | 34.0 (.70) | 39.4 (.67) | 27.8 (.81) |
| MSU-MFSD | 21.5 (.86) | 25.0 (.87) | 46.9 (.61) | 20.5 (.89) |
| CelebA-Spoof | 42.2 (.60) | 40.9 (.63) | 42.4 (.61) | 35.6 (.70) |
| CASIA-HiFiMask | 51.4 (.47) | 49.7 (.50) | 50.1 (.47) | 48.6 (.51) |
| Replay-Attack | 40.3 (.68) | 34.0 (.78) | 42.9 (.64) | 23.1 (.87) |
| **Mean** | 37.9 (.66) | 36.7 (.70) | 44.3 (.60) | **31.1 (.75)** |

### Controlled illumination changes
<img src="imgs/illum.png" width="620px"/>

*The OULU-NPU test frames are changed by a gain k, an offset b, a gamma g or a color cast s before face cropping. They are then scored by the unchanged OULU-NPU models at their frozen thresholds. The unperturbed result is the point k = 1, b = 0, g = 1, s = 0.*

### DET curves
<img src="imgs/det.png" width="620px"/>

*DET curves on the intra-dataset test splits (normal-deviate axes); lower left is better.*

## Prerequisites
- Linux or macOS
- Python 3.12. `requirements.txt` pins the package versions used for the paper.
- A CPU is enough for the descriptors. The CNN baseline uses the Apple-silicon GPU (MPS) when one is available, and the CPU otherwise.

## Getting Started
### Installation
- Clone this repo and install the dependencies:
```bash
git clone https://github.com/HaswinPratama/wld-face-pad-benchmark
cd wld-face-pad-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
- Download the YuNet face detector, which is used for every face crop:
```bash
bash models/download_yunet.sh
```

### Apply a pretrained model
- Download the RBF-SVM models trained on OULU-NPU (see [Pretrained models](#pretrained-models)):
```bash
bash pretrained_models/download_models.sh
```
- Score your own images:
```bash
python3 -I predict.py path/to/image1.jpg path/to/image2.jpg
```
Each image is face-cropped exactly as in the benchmark and scored by each descriptor. Here is the output for two OULU-NPU test frames, one bona fide and one replay attack (the images themselves are not included):
```
test/real/6_3_51_1_frame.jpg  (face detected, confidence 0.95)
  LBP  score +1.357  threshold -0.275  ->  bona fide
  CTA  score +1.018  threshold -0.218  ->  bona fide
  WLD  score +1.687  threshold -0.324  ->  bona fide
test/spoof/4_1_38_2_frame.jpg  (face detected, confidence 0.94)
  LBP  score -0.117  threshold -0.275  ->  bona fide
  CTA  score -0.559  threshold -0.218  ->  attack
  WLD  score -2.365  threshold -0.324  ->  attack
```
Use `--desc wld` to run a single descriptor.

### Reproduce the benchmark
- Get the five databases and arrange them as described in [datasets/README.md](datasets/README.md).
- Run the whole pipeline:
```bash
PAD_DATA=/path/to/databases ./run_pipeline.sh
```
The script runs every stage in order and skips any step whose output already exists, so it can be stopped and restarted. Results go to `results/` and logs to `logs/`. `WORKERS` sets the number of parallel training jobs (default 4).

The stages are:
1. split manifests and YuNet face crops;
2. LBP, CTA, WLD and the WLD variants;
3. SVMs and the OULU-NPU protocols;
4. MLP and CNN;
5. leave-one-database-out;
6. per-frame cost and the illumination sweep;
7. `results/analysis.json` and the LaTeX tables.

### Rebuild the paper's tables
To rebuild only the tables, using the result files in `published/`:
```bash
python3 -I paper/make_tables.py        # -> paper/generated/*.tex
```

## Pretrained models
Download them with `bash pretrained_models/download_models.sh [lbp] [cta] [wld]`. Each model is saved to `pretrained_models/oulu_<descriptor>.npz`.

| File | Descriptor | Dim. | Support vectors | OULU-NPU test HTER (%) | AUC |
|---|---|---|---|---|---|
| `oulu_lbp.npz` | uniform (u2) LBP, P=8, R=1, on 3×3 blocks of the gray crop | 531 | 552 | 7.59 | 0.978 |
| `oulu_cta.npz` | the same LBP on Y, Cb, Cr, H, S and V | 3,186 | 666 | 2.59 | 0.998 |
| `oulu_wld.npz` | WLD on Y, Cb and Cr (M = 6, T = 8, 3×3 neighbourhood) | 144 | 477 | 11.94 | 0.947 |

- **Training data:** all three were trained on the OULU-NPU training users (1–20), using the 64×64 face crop.
- **What each file holds:** the standardization (`mean`, `scale`), the RBF SVM (`support_vectors`, `dual_coef`, `intercept`, `gamma`) and the `threshold` fixed on the development users (21–35). They are plain NumPy arrays, not pickles. `predict.py` shows how the decision function uses them.
- **Terms of use:** the models were trained on OULU-NPU; use them under the same terms as that database.

## Datasets
The databases are not redistributed. [datasets/README.md](datasets/README.md) gives:
- where to request each one;
- how it is split;
- the expected folder layout;
- a BibTeX entry for each database paper.

The exact image and frame lists used in the paper are in [`splits/`](splits).

## Repository layout
```
benchmark/            the pipeline, one script per stage (see the docstring at the top of each file)
  common.py             paths, database names, random seed
  manifest.py           subject-disjoint splits, bona fide : attack = 1:3
  cache.py              YuNet face detection, 64x64 and 112x112 crops
  features.py           LBP, CTA and WLD descriptors
  wld_extractor.py      the WLD implementation
  features_rgb.py       WLD-RGB, WLD-Yrg and gray-world WLD
  train_eval.py         SVM / MLP training, dev-EER threshold, scoring, leave-one-out
  run_all.py            runs the SVM and MLP grid in parallel
  cnn.py                MobileNetV3-Small baseline
  illum.py              illumination sweep on the OULU-NPU test split
  illum_variants.py     the same sweep for the WLD variants
  timing.py             per-frame cost on one CPU thread
  analysis.py           bootstrap CIs and paired tests -> results/analysis.json
  metrics.py            EER, APCER / BPCER / HTER, AUC
predict.py            score images with the pretrained models
run_pipeline.sh       the whole benchmark in order
paper/make_tables.py  the LaTeX tables of the paper
published/            result files behind the numbers in the paper
splits/               exact train / dev / test lists
datasets/             where to get each database, folder layout, BibTeX
models/               YuNet download script
pretrained_models/    pretrained model download script and checksums
imgs/                 figures used in this README
```

## Evaluation protocol
- Label 1 is bona fide and 0 is attack. A higher score means more likely bona fide.
- The threshold is the equal-error-rate point on the development split of the training database. It is then kept fixed for every test set, including other databases.
- FAR is the APCER pooled over attack types, FRR is the BPCER, and HTER is their mean. ACER is reported for the OULU-NPU protocols.
- Confidence intervals and paired tests use a subject-level bootstrap with 2,000 resamples, because frames of the same person are not independent.

## Citation
If you use this code for your research, please cite the paper:
```bibtex
@article{pratama2026wld,
  title  = {Weber Local Descriptor for face presentation attack detection: An intra-dataset, cross-dataset, and illumination benchmark},
  author = {Pratama, M. Haswin Anugrah and Rizal, Achmad and Irawati, Indrarini Dyah and Wijayanto, Inung},
  year   = {2026},
  note   = {Manuscript}
}
```
The journal reference will be added once the paper is published. Please also cite the databases you use ([BibTeX](datasets/bibtex)).

## Acknowledgments
- The WLD descriptor was introduced by J. Chen, S. Shan, C. He, G. Zhao, M. Pietikäinen, X. Chen and W. Gao ("WLD: A Robust Local Image Descriptor", IEEE TPAMI, 2010).
- Face detection uses [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) from the OpenCV Zoo (MIT licence).
- We thank the owners of OULU-NPU, MSU-MFSD, Replay-Attack, CelebA-Spoof and CASIA-HiFiMask for making their databases available for research.
- The code is built on NumPy, SciPy, OpenCV, scikit-learn, scikit-image and PyTorch.

## License
The code is released under the [MIT licence](LICENSE). The databases, and the models trained on them, are subject to the databases' own licences.
