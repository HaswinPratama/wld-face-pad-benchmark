#!/usr/bin/env bash
# Downloads the RBF-SVM models trained on OULU-NPU face crops.
#   bash pretrained_models/download_models.sh            # all three (LBP, CTA, WLD)
#   bash pretrained_models/download_models.sh wld        # one descriptor
set -euo pipefail
cd "$(dirname "$0")"
BASE=https://github.com/HaswinPratama/wld-face-pad-benchmark/releases/download/v1.0
names=("$@"); [[ ${#names[@]} -eq 0 ]] && names=(lbp cta wld)
for name in "${names[@]}"; do
  curl -fL -o "oulu_${name}.npz" "$BASE/oulu_${name}.npz"
  grep " oulu_${name}.npz\$" SHA256SUMS | shasum -a 256 -c -
done
