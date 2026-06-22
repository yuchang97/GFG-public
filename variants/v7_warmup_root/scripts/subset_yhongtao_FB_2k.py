#!/usr/bin/env python
"""Subset yhongtao_FB.h5ad to top 2000 most variable genes for GFG memory budget.

Ranks by scanpy.pp.highly_variable_genes on X (log-normalized spliced).
Keeps obs/obsm intact; recomputes Ms/Mu on the subset.
"""
import os, time
import numpy as np
import anndata as ad
import scanpy as sc
import scvelo as scv

IN_H5  = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB.h5ad"
OUT_H5 = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k.h5ad"
N_TOP = 2000


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


log(f"Loading {IN_H5} ...")
a = ad.read_h5ad(IN_H5)
log(f"  shape: {a.shape}; layers: {list(a.layers)}")

log(f"Selecting top {N_TOP} highly variable genes (log1p then seurat) ...")
# X is normalize_per_cell-d but not log-transformed → HVG needs log space.
# log1p mutates X; restore from layers['spliced'] afterwards.
sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=N_TOP, flavor='seurat', subset=False)
keep = a.var['highly_variable'].values
log(f"  kept {keep.sum()} genes")

a = a[:, keep].copy()
log(f"  subset shape: {a.shape}")

# Restore X to normalized (pre-log1p) spliced — matches what the build script saved.
a.X = a.layers['spliced'].copy()
# Drop the log1p uns marker so scvelo doesn't get confused
a.uns.pop('log1p', None)

log("Re-normalizing per-cell on subset (spliced/unspliced separately) ...")
scv.pp.normalize_per_cell(a, layers='all', counts_per_cell_after=None)

log("Recomputing Ms / Mu on the subset (uses existing neighbors) ...")
scv.pp.moments(a, n_pcs=None, n_neighbors=None)
log(f"  Ms {a.layers['Ms'].shape}, Mu {a.layers['Mu'].shape}")

log(f"Saving → {OUT_H5}")
a.write_h5ad(OUT_H5, compression='gzip')
log("Done.")
