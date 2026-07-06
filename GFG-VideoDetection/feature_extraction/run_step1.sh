#!/usr/bin/env bash
# Step 1 (all in one): extract the GFG kinetic feature F_kin from video frames.
#   1a. frames            -> delta_pred / delta_obs        (SD v1.5 tangent projection)
#   1b. first-order       -> delta2_pred / delta2_obs      (second-order difference)
#   1c. second-order      -> kinetic_feature              (Eq. 54)
#
# Run from the repo root (GFG-VideoDetection/):
#   bash feature_extraction/run_step1.sh
#
# Override any path/param via environment variables, e.g.:
#   FRAMES_DIR=./data/video_frames DATA_ROOT=./data GPUS=0,1,2,3 \
#   bash feature_extraction/run_step1.sh
set -euo pipefail

# ---- configurable paths / params (env overrides) ----
FRAMES_DIR="${FRAMES_DIR:-./data/video_frames}"          # input: extracted frames
DATA_ROOT="${DATA_ROOT:-./data}"                         # output root for all features
SD_MODEL="${SD_MODEL:-./checkpoint/stable-diffusion-v1-5}"
GPUS="${GPUS:-0,1,2,3}"
FRAMES="${FRAMES:-8}"
LOADER_BS="${LOADER_BS:-8}"
GPU_BS="${GPU_BS:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==== Step 1a: frames -> first-order deltas ===="
python "${HERE}/extract_first_order.py" \
  "${FRAMES_DIR}" "${DATA_ROOT}" \
  --model "${SD_MODEL}" \
  --gpus "${GPUS}" \
  --loader-batch-size "${LOADER_BS}" \
  --gpu-batch-size "${GPU_BS}" \
  --num-workers "${NUM_WORKERS}" \
  --frames "${FRAMES}"

echo "==== Step 1b: first-order -> second-order deltas ===="
python "${HERE}/compute_second_order.py" \
  --src-root "${DATA_ROOT}/delta_pred" --dst-root "${DATA_ROOT}/delta2_pred"
python "${HERE}/compute_second_order.py" \
  --src-root "${DATA_ROOT}/delta_obs"  --dst-root "${DATA_ROOT}/delta2_obs"

echo "==== Step 1c: second-order -> kinetic feature (Eq. 54) ===="
python "${HERE}/compute_kinetic_feature.py" \
  --pred-root "${DATA_ROOT}/delta2_pred" \
  --obs-root  "${DATA_ROOT}/delta2_obs" \
  --out-root  "${DATA_ROOT}/kinetic_feature"

echo "==== Step 1 done. Kinetic feature at: ${DATA_ROOT}/kinetic_feature ===="
