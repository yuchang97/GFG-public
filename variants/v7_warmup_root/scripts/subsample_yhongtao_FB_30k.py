#!/usr/bin/env python
"""Stratified subsample yhongtao_FB_2k.h5ad → 30k cells for 5-seed GFG runs.

Stratify by (pluripotency_tier, sample) to keep both tier balance (for CBDir)
and per-sample batch composition. Rebuild kNN on X_scVI and recompute Ms/Mu
since the graph changes with fewer cells.
"""
import os, time
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scvelo as scv

IN_H5  = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k.h5ad"
OUT_H5 = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k_30k.h5ad"
TARGET_N = 30000
SEED = 42
N_NEIGHBORS = 30


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


log(f"Loading {IN_H5} ...")
a = ad.read_h5ad(IN_H5)
log(f"  shape: {a.shape}")

# stratified proportional sampling by (tier, sample)
log(f"Stratified sampling → target N={TARGET_N} (seed={SEED}) ...")
rng = np.random.default_rng(SEED)

tier = a.obs['pluripotency_tier'].astype(str).values  # 'nan' for NaN cells
samp = a.obs['sample'].astype(str).values
strata = pd.Series([f"{t}|{s}" for t, s in zip(tier, samp)], index=a.obs_names)

# proportional rate
rate = TARGET_N / a.n_obs
keep_idx = []
for key, group in strata.groupby(strata):
    n_strata = len(group)
    n_take = int(round(n_strata * rate))
    n_take = min(max(n_take, 1), n_strata)  # ≥1 per strata, ≤ available
    idx = rng.choice(group.index.values, size=n_take, replace=False)
    keep_idx.extend(idx)

keep_idx = np.array(keep_idx)
log(f"  selected {len(keep_idx)} cells across {strata.nunique()} strata")

a_sub = a[keep_idx].copy()
del a
log(f"  subset shape: {a_sub.shape}")

# tier distribution after sampling
print("Tier × n cells after sampling:")
print(a_sub.obs['pluripotency_tier'].value_counts(dropna=False).to_string())

# Rebuild kNN on X_scVI (neighbors changed with cell removal)
log("Building kNN graph on X_scVI (subset) ...")
sc.pp.neighbors(a_sub, n_neighbors=N_NEIGHBORS, use_rep='X_scVI', random_state=0)

log("Recomputing Ms / Mu ...")
scv.pp.moments(a_sub, n_pcs=None, n_neighbors=None)
log(f"  Ms {a_sub.layers['Ms'].shape}, Mu {a_sub.layers['Mu'].shape}")

log(f"Saving → {OUT_H5}")
a_sub.write_h5ad(OUT_H5, compression='gzip')
log("Done.")
