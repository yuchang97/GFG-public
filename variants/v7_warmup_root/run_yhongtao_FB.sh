#!/bin/bash
# Run v7_warmup_root variant on yhongtao_FB.h5ad.
# 396k cells × 3000 HVGs; uses pluripotency_tier for CBDir.

cd /yuchang/GFG-public/variants/v7_warmup_root
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GFG_BATCH_SIZE=${GFG_BATCH_SIZE:-256}

DATASET=yhongtao_FB
DATAPATH=/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k.h5ad
OUTROOT=results_yhongtao_FB
mkdir -p $OUTROOT
LOG=run_yhongtao_FB.log

SEEDS=${SEEDS:-"0"}

for s in $SEEDS; do
    OUTDIR=$OUTROOT/seed_$s
    rm -rf "$OUTDIR" && mkdir -p "$OUTDIR"
    echo "=== ${DATASET} seed $s batch_size=$GFG_BATCH_SIZE START $(date) ===" | tee -a "$LOG"
    /yuchang/yuqing/env/bin/python -u train.py \
        --dataset $DATASET \
        --data_path $DATAPATH \
        --out_dir $OUTDIR \
        --seed $s --skip_preprocess --device cuda:0 \
        --cluster_key pluripotency_tier \
        > "$OUTROOT/seed_$s.log" 2>&1
    rc=$?
    echo "=== ${DATASET} seed $s END rc=$rc $(date) ===" | tee -a "$LOG"
    sleep 5
done

echo "=== DONE $(date) ===" | tee -a "$LOG"
