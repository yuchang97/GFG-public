#!/usr/bin/env python
"""Render UMAP for yhongtao_FB_2k_30k.h5ad with palette matching original scVI plots.

Replicates the palette construction from:
  /yuchang/chaohan/simpleaf/USAquant/yuhongtao/gpu_umap_scvi_quality.py
  /yuchang/chaohan/simpleaf/USAquant/yuhongtao/annotate_scvi_clusters.py

so subset plots are color-comparable with:
  /yuchang/chaohan/simpleaf/USAquant/yuhongtao/umap_results_scvi_quality/umap_scvi_by_*.png
"""
import os, time
import numpy as np
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IN_H5  = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k_30k.h5ad"
OUT_DIR = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/yhongtao_FB_2k_30k_umap"


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def make_palette(n):
    """Original logic from annotate_scvi_clusters.py:174-180."""
    base = (list(plt.cm.tab20.colors)
            + list(plt.cm.tab20b.colors)
            + list(plt.cm.tab20c.colors))
    if n <= len(base):
        return base[:n]
    return [plt.cm.gist_ncar(i / max(1, n - 1)) for i in range(n)]


def scatter_by_cat(ax, embed, labels, palette, *, title,
                   legend_size=8, legend_ncol=1, marker_size=1, alpha=0.5):
    """Original logic from gpu_umap_scvi_quality.py:219-231."""
    for c, color in palette.items():
        mask = (labels == c).values if hasattr(labels, "values") else (labels == c)
        if mask.sum() == 0:
            continue
        ax.scatter(embed[mask, 0], embed[mask, 1],
                   s=marker_size, alpha=alpha, label=str(c),
                   color=color, rasterized=True)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2"); ax.set_title(title)
    ax.legend(markerscale=10, frameon=False, fontsize=legend_size,
              ncol=legend_ncol, loc="best")


os.makedirs(OUT_DIR, exist_ok=True)
log(f"Loading {IN_H5} ...")
a = ad.read_h5ad(IN_H5)
log(f"  shape: {a.shape}")

emb = a.obsm["X_umap"]
n_sub = a.n_obs
suffix = f" (subset n={n_sub})"

# ── cell_type ────────────────────────────────────────────────────────
log("Plot: cell_type ...")
ct_series = a.obs["cell_type"]
ct_cats = list(ct_series.cat.categories)
palette_ct = dict(zip(ct_cats, make_palette(len(ct_cats))))
fig, ax = plt.subplots(figsize=(14, 10))
scatter_by_cat(ax, emb, ct_series, palette_ct,
               title=f"scVI UMAP — coloured by cell_type{suffix}",
               legend_size=8, legend_ncol=1)
# labelled centroids by leiden cluster id (matches annotate_scvi script style)
for cid in sorted(a.obs["leiden"].unique(), key=lambda x: int(x) if str(x).isdigit() else 999):
    mask = (a.obs["leiden"] == cid).values
    if mask.sum() == 0:
        continue
    cx, cy = emb[mask, 0].mean(), emb[mask, 1].mean()
    ax.text(cx, cy, str(cid), fontsize=8, weight="bold",
            ha="center", va="center",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none",
                      boxstyle="round,pad=0.15"))
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/umap_celltype.png", dpi=200)
fig.savefig(f"{OUT_DIR}/umap_celltype.pdf")
plt.close(fig)

# ── sample ────────────────────────────────────────────────────────────
log("Plot: sample ...")
sample_cats = list(a.obs["sample"].cat.categories)
palette_sample = {c: plt.cm.gist_ncar(i / max(1, len(sample_cats) - 1))
                  for i, c in enumerate(sample_cats)}
fig, ax = plt.subplots(figsize=(11, 9))
scatter_by_cat(ax, emb, a.obs["sample"], palette_sample,
               title=f"scVI UMAP — coloured by sample{suffix}",
               legend_size=6, legend_ncol=2)
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/umap_sample.png", dpi=200)
plt.close(fig)

# ── leiden cluster ────────────────────────────────────────────────────
log("Plot: leiden ...")
leiden_cats = sorted(a.obs["leiden"].unique(), key=lambda x: int(x) if str(x).isdigit() else 999)
cmap_c = (plt.cm.tab20 if len(leiden_cats) <= 20 else plt.cm.gist_ncar)(
    np.linspace(0, 1, len(leiden_cats)))
palette_cluster = {c: cmap_c[i] for i, c in enumerate(leiden_cats)}
fig, ax = plt.subplots(figsize=(10, 8))
scatter_by_cat(ax, emb, a.obs["leiden"], palette_cluster,
               title=f"scVI UMAP — Leiden clusters{suffix}",
               legend_size=8, legend_ncol=2)
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/umap_leiden.png", dpi=200)
plt.close(fig)

# ── quality ───────────────────────────────────────────────────────────
log("Plot: quality ...")
palette_q = {"high": "#2ca02c", "low": "#d62728"}
fig, ax = plt.subplots(figsize=(10, 8))
scatter_by_cat(ax, emb, a.obs["quality"], palette_q,
               title=f"scVI UMAP — sample quality{suffix}",
               legend_size=10)
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/umap_quality.png", dpi=200)
plt.close(fig)

# ── pluripotency_tier (new) ───────────────────────────────────────────
log("Plot: pluripotency_tier ...")
palette_tier = {"high": "#d62728", "medium": "#ff7f0e", "low": "#2ca02c"}
# convert NaN to a string for plotting
tier_series = a.obs["pluripotency_tier"].astype(object).fillna("NaN").astype(str)
palette_tier_full = {**palette_tier, "NaN": "#cccccc"}
fig, ax = plt.subplots(figsize=(10, 8))
# draw NaN first so they sit underneath
for c in ["NaN", "low", "medium", "high"]:
    mask = (tier_series == c).values
    if mask.sum() == 0:
        continue
    ax.scatter(emb[mask, 0], emb[mask, 1], s=1, alpha=0.5,
               label=c, color=palette_tier_full[c], rasterized=True)
ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
ax.set_title(f"scVI UMAP — pluripotency_tier{suffix}")
ax.legend(markerscale=10, frameon=False, fontsize=10, loc="best")
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/umap_tier.png", dpi=200)
plt.close(fig)

log("Done.")
