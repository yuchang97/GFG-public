#!/bin/bash
cd /yuchang/GFG-public/variants/v7_warmup_root
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GFG_BATCH_SIZE=64

run_one() {
    local dataset=$1
    local datapath=$2
    local outroot=$3
    local s=$4
    rm -rf $outroot/seed_$s && mkdir -p $outroot/seed_$s
    echo "=== $dataset seed $s $(date) ===" >> run.log
    /yuchang/yuqing/env/bin/python -u train.py \
        --dataset $dataset \
        --data_path $datapath \
        --out_dir $outroot/seed_$s \
        --seed $s --skip_preprocess --device cuda:0 > $outroot/seed_$s.log 2>&1
    sleep 20  # give driver time to GC any leaked context
}

for s in 0 1 42 123 2024; do
    run_one Retina /yuchang/yuqing/GFG/velo_data/retina.h5ad results_retina $s
done

for s in 0 1 42 123 2024; do
    run_one Erythroid /yuchang/yuqing/GFG/velo_data/erythroid_lineage.h5ad results_erythroid $s
done
echo "=== ALL DONE $(date) ===" >> run.log
