#!/bin/bash
# Run v7_warmup_root variant on MouseBrain with 5 random seeds.
# Mirrors run_retina_erythroid.sh conventions.

cd /yuchang/GFG-public/variants/v7_warmup_root
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GFG_BATCH_SIZE=64

DATASET=MouseBrain
DATAPATH=/yuchang/yuqing/GFG/velo_data/MouseBrain.h5ad
OUTROOT=results_MB

LOG=run_mousebrain_5seeds.log
: > "$LOG"

for s in 0 1 42 123 2024; do
    OUTDIR=$OUTROOT/seed_$s
    rm -rf "$OUTDIR" && mkdir -p "$OUTDIR"
    echo "=== ${DATASET} seed $s START $(date) ===" | tee -a "$LOG"
    /yuchang/yuqing/env/bin/python -u train.py \
        --dataset $DATASET \
        --data_path $DATAPATH \
        --out_dir $OUTDIR \
        --seed $s --skip_preprocess --device cuda:0 \
        > "$OUTROOT/seed_$s.log" 2>&1
    rc=$?
    echo "=== ${DATASET} seed $s END   rc=$rc $(date) ===" | tee -a "$LOG"
    sleep 5
done

echo "=== ALL DONE $(date) ===" | tee -a "$LOG"
