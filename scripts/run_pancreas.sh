#!/bin/bash
# Run GFG on Pancreas dataset
# Usage: bash scripts/run_pancreas.sh [cuda:0]

set -e

DEVICE="${1:-cuda:0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== GFG: Pancreas Dataset ==="
echo "Device: $DEVICE"
echo "Data path: ./data/"
echo "Output: ./results/pancreas/"
echo ""

python3 -u src/train.py \
    --dataset Pancreas \
    --data_path ./data \
    --out_dir ./results/pancreas \
    --seed 0 \
    --device "$DEVICE" \
    --draw

echo ""
echo "=== Training complete ==="
echo "Results saved to: ./results/pancreas/"
