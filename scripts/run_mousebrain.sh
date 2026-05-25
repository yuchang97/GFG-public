#!/bin/bash
# Run GFG on MouseBrain dataset
# Usage: bash scripts/run_mousebrain.sh [cuda:0]

set -e

DEVICE="${1:-cuda:0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== GFG: MouseBrain Dataset ==="
echo "Device: $DEVICE"
echo "Data path: ./data/"
echo "Output: ./results/mousebrain/"
echo ""

python3 -u src/train.py \
    --dataset MouseBrain \
    --data_path ./data \
    --out_dir ./results/mousebrain \
    --seed 0 \
    --device "$DEVICE" \
    --draw

echo ""
echo "=== Training complete ==="
echo "Results saved to: ./results/mousebrain/"
