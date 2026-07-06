#!/bin/bash
set -euo pipefail

python Numerical-Experiments/Circle_h5ad.py \
    --data_path ../../data/circle_nonuniform_ang120_240_n200.h5ad \
    --train_frac 0.6 \
    --irk_stages 6 \
    --method fixed-point \
    --epochs 1000 \
    --iters 3 \
    --lr_coefs 1e-3 \
    --thresh 0.5 \
    --alpha 0.5 \
    --rlr 0.8
