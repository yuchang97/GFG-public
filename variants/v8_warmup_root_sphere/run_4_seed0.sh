#!/bin/bash
# Run v8_warmup_root_sphere on the 4 reproduction datasets with seed=0
set -e
DEVICE="${1:-cuda:0}"
PY=/yuchang/yuqing/env/bin/python
cd /yuchang/GFG-public/variants/v8_warmup_root_sphere

DATA_DIR=/yuchang/GFG-public/data   # already patched
mkdir -p results_repro4/_log

for ds in MouseBrain DentateGyrus retina erythroid_lineage; do
    echo "=================================================="
    echo "=== v8: $ds (seed=0) ==="
    echo "=================================================="
    date
    LOG=results_repro4/_log/${ds}.log
    OUT=results_repro4/${ds}_seed0
    $PY -u train.py \
        --dataset "$ds" \
        --data_path "$DATA_DIR" \
        --out_dir "$OUT" \
        --seed 0 \
        --device "$DEVICE" 2>&1 | tee "$LOG"
    echo "--- $ds metrics ---"
    cat "$OUT/metrics.json" 2>/dev/null || echo "no metrics.json"
    echo
done

echo "=================================================="
echo "=== v8 Summary ==="
echo "=================================================="
for ds in MouseBrain DentateGyrus retina erythroid_lineage; do
    echo "## $ds"
    cat results_repro4/${ds}_seed0/metrics.json 2>/dev/null
    echo
done
