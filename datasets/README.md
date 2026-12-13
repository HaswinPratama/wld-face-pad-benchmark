# Datasets

The five databases are not redistributed in this repository. Request each one from its owner, accept its licence, and place it under one folder that `PAD_DATA` points to. Many of these databases were collected by other researchers: please cite their papers if you use the data.

| Database | Download | How it is split here | Citation |
|---|---|---|---|
| OULU-NPU | [project page](https://sites.google.com/site/oulunpudatabase/) | Official users 1–20 / 21–35 / 36–55, one frame per video. The main benchmark uses a bona fide : attack = 1:3 subset; all videos are used for Protocols 1–4. | [bib](bibtex/oulu_npu.bib) |
| MSU-MFSD | [dataset page](https://sites.google.com/site/huhanhomepage/datasetcode) | Official 15 training / 20 test subjects; 5 of the training subjects form the development split. 30 evenly spaced frames per video. | [bib](bibtex/msu_mfsd.bib) |
| Replay-Attack | [Idiap](https://www.idiap.ch/en/dataset/replay-attack) | Official train / devel / test clients. Per client, 4 bona fide videos and 12 of the 20 attack videos (6 per lighting condition), 30 evenly spaced frames per video. | [bib](bibtex/replay_attack.bib) |
| CelebA-Spoof | [GitHub](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) | Subjects split 70 / 15 / 15 % (seed 13), majority class subsampled to 1:3, training set capped at 24,000 images. | [bib](bibtex/celeba_spoof.bib) |
| CASIA-HiFiMask | [challenge page](https://sites.google.com/view/face-anti-spoofing-challenge/dataset-download/casia-surf-hifimaskiccv2021) | Protocol 1 subjects (45 train / 6 dev / 24 test); training set: a random 24,000 images (6,000 bona fide, 18,000 mask). | [bib](bibtex/casia_hifimask.bib) |

Every split is subject-disjoint and every database has the same 1:3 ratio of bona fide to attack samples. The exact lists (image or frame, split, label, subject, attack type) are in [`../splits`](../splits).

## Folder layout

```
$PAD_DATA/
├── oulu-npu/raw-images/<split>/<class>/<phone>_<session>_<user>_<file>_frame.jpg
├── oulu-npu/ratio-1-3/raw-images/...          the 1:3 subset (file list in splits/oulu.csv.gz)
├── msu-mfsd/raw-images/<split>/<class>/<video>_frame_<n>.jpg
├── replay-attack/raw-videos/{train,devel,test}/{real,attack/fixed,attack/hand}/*.mov
├── celeba-spoof/raw-images/<split>/<class>/*.jpg
└── casia-hifimask/raw-images/
    ├── {valid,test}/{real,spoof}/*.png        valid = 24 test subjects, test = 6 dev subjects
    └── train/{real,spoof}/*.png               or point HIFI_TRAIN to another folder
```

OULU-NPU and MSU-MFSD are read as frames extracted from the original videos; Replay-Attack frames are read directly from the `.mov` files. `benchmark/manifest.py` rebuilds the split lists from these folders. Compare its output with `splits/` to check that your copy matches ours.
