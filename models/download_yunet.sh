#!/usr/bin/env bash
# Downloads the YuNet face detector (OpenCV Zoo, MIT licence) used for every face crop.
set -euo pipefail
cd "$(dirname "$0")"
URL=https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -fL -o face_detection_yunet_2023mar.onnx "$URL"
echo "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx" | shasum -a 256 -c -
