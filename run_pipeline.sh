#!/usr/bin/env bash
# Full benchmark, in the order used for the paper: split manifests -> face crops -> descriptors ->
# SVM / MLP / CNN training -> leave-one-database-out -> illumination sweep and cost ->
# results/analysis.json -> paper/generated/*.tex.
#
#   PAD_DATA=/path/to/databases ./run_pipeline.sh
#
# Optional environment: PY (interpreter, default python3), WORKERS (parallel training jobs,
# default 4), HIFI_TRAIN (CASIA-HiFiMask training images, see README.md).
# Each step is skipped when its output already exists, so the script can be stopped and restarted.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
WORKERS=${WORKERS:-4}
DBS=(oulu msu celeba hifi replay)
mkdir -p logs

# step <output> <script> [args...]: run benchmark/<script> unless <output> exists
step() {
  local out=$1 script=$2; shift 2
  [[ -e $out ]] && return 0
  local log="logs/${script%.py}"; [[ $# -gt 0 ]] && log="${log}_$(IFS=_; echo "$*")"
  echo "$(date +%T)  $script $*"
  "$PY" -I "benchmark/$script" "$@" > "$log.log" 2>&1 || { echo "failed, see $log.log"; exit 1; }
}

# 1. subject-disjoint 1:3 splits and face crops (YuNet)
step manifests/hifi.csv manifest.py
for ds in "${DBS[@]}"; do step "cache/${ds}.npz" cache.py "$ds"; done

# 2. LBP, CTA, WLD (face crop and whole frame) and the three gain-invariant WLD variants
for ds in "${DBS[@]}"; do
  step "features/${ds}_crop_wldc.npy" features.py "$ds"
  step "features/parts/${ds}_local.npz" features_rgb.py "$ds"
  step "features/${ds}_crop_wldgw.npy" features_rgb.py assemble "$ds"
done

# 3. RBF-SVM for every descriptor and training database, OULU-NPU Protocols 1-4
"$PY" -I benchmark/run_all.py svm "$WORKERS"
"$PY" -I benchmark/run_all.py protocols "$WORKERS"
for d in wldy wldc wldrgb wldyrg wldgw; do
  for ds in "${DBS[@]}"; do step "results/svm/${ds}_crop_${d}.json" train_eval.py svm "$ds" "$d" crop; done
done
for v in wldrgb wldyrg wldgw; do step "results/protocols/svm_crop_${v}.json" train_eval.py oulu_protocols "$v" crop svm; done
"$PY" -I benchmark/train_eval.py rescore > logs/svm_rescore.log 2>&1

# 4. MLP (5 seeds) and the MobileNetV3-Small baseline (5 seeds on OULU-NPU, 3 elsewhere)
"$PY" -I benchmark/run_all.py mlp "$WORKERS"
for ds in "${DBS[@]}"; do
  n=3; [[ $ds == oulu ]] && n=5
  for ((s = 0; s < n; s++)); do step "results/cnn/${ds}_crop_cnn_s${s}.json" cnn.py run "$ds" "$s"; done
done
step results/protocols/cnn_crop_cnn_s0.json cnn.py oulu_protocols 0
"$PY" -I benchmark/cnn.py rescore > logs/cnn_rescore.log 2>&1

# 5. multi-source leave-one-database-out
for held in "${DBS[@]}"; do
  for d in lbp cta wld wldyrg; do step "results/loo/${held}_crop_${d}.json" train_eval.py loo "$held" "$d" crop; done
  for s in 0 1 2; do step "results/loo/${held}_crop_cnn_s${s}.json" cnn.py loo "$held" "$s"; done
done

# 6. per-frame cost, illumination sweep
step results/timing.json timing.py
step results/illum.json illum.py
step results/illum_variants.json illum_variants.py

# 7. aggregate (confidence intervals, paired tests) and write the LaTeX tables
"$PY" -I benchmark/analysis.py > logs/analysis.log 2>&1
"$PY" -I paper/make_tables.py
echo "done: results/analysis.json, paper/generated/"
