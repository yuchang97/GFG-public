#!/usr/bin/env python
"""
Build yhongtao_FB.h5ad from alevin-fry USA-mode outputs (39 GW samples).

Decisions:
  - A merge: spliced = S + A   (scVelo / cellranger convention)
  - Cells: all scVI-annotated cells, EXCLUDING leiden cluster 28 (contamination)
  - Genes: scVI's 3000 highly_variable (ENSG IDs)
  - Normalize: per-cell median-UMI on spliced and unspliced SEPARATELY
  - kNN for Ms/Mu: built on X_scVI (already batch-corrected)
  - Diagnostic: per-sample U-fraction stats
  - obs['pluripotency_tier']: high/medium/low (Cycling + non-neural → NaN)
"""
import os, sys, time, gc
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import scvelo as scv

GW_DIR  = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/GW"
SCVI_H5 = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao/umap_results_scvi_quality/combined_adata_scvi_annotated.h5ad"
OUT_DIR = "/yuchang/chaohan/simpleaf/USAquant/yuhongtao"
OUT_H5  = os.path.join(OUT_DIR, "yhongtao_FB.h5ad")
EXCLUDE_LEIDEN = {"28"}
N_NEIGHBORS = 30


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_one_sample(sample, hvg_ensg, want_barcodes_set, hvg_pos):
    """Read one af_quant. Return (barcodes, spliced, unspliced) aligned to hvg_ensg order."""
    af = f"{GW_DIR}/{sample}/af_quant/alevin"
    cols_path = f"{af}/quants_mat_cols.txt"
    rows_path = f"{af}/quants_mat_rows.txt"
    mtx_path  = f"{af}/quants_mat.mtx"

    if not os.path.isfile(mtx_path):
        log(f"  [skip] {sample}: no mtx")
        return None

    cols = pd.read_csv(cols_path, header=None, names=['col'])['col'].values
    rows = pd.read_csv(rows_path, header=None, names=['bc'])['bc'].values
    gene_ids = np.array([c[:-2] for c in cols])
    suffixes = np.array([c[-1]  for c in cols])

    # build (src, dst) index lists for S, U, A — only for HVG genes
    s_src, s_dst, u_src, u_dst, a_src, a_dst = [], [], [], [], [], []
    for i, (g, suf) in enumerate(zip(gene_ids, suffixes)):
        pos = hvg_pos.get(g)
        if pos is None:
            continue
        if suf == 'S':   s_src.append(i); s_dst.append(pos)
        elif suf == 'U': u_src.append(i); u_dst.append(pos)
        else:            a_src.append(i); a_dst.append(pos)  # 'A'

    # filter cells first to keep memory small
    bc_prefixed = np.array([f"{sample}_{b}" for b in rows])
    keep_cells = np.fromiter((b in want_barcodes_set for b in bc_prefixed),
                              dtype=bool, count=len(bc_prefixed))
    if not keep_cells.any():
        log(f"  [skip] {sample}: no scVI-annotated overlap")
        return None

    # read full mtx, immediately filter rows
    M = scipy.io.mmread(mtx_path).tocsr()
    M = M[keep_cells].astype(np.float32)
    n_cells, n_hvg = M.shape[0], len(hvg_ensg)

    def to_dst_csr(src_idx, dst_idx):
        sub = M[:, src_idx].tocoo()
        new_col = np.asarray(dst_idx, dtype=np.int32)[sub.col]
        out = sp.csr_matrix((sub.data, (sub.row, new_col)), shape=(n_cells, n_hvg))
        out.sum_duplicates()
        return out

    spliced   = to_dst_csr(s_src, s_dst) if s_src else sp.csr_matrix((n_cells, n_hvg), dtype=np.float32)
    unspliced = to_dst_csr(u_src, u_dst) if u_src else sp.csr_matrix((n_cells, n_hvg), dtype=np.float32)
    if a_src:
        spliced = spliced + to_dst_csr(a_src, a_dst)  # A merged into spliced

    return bc_prefixed[keep_cells], spliced.tocsr(), unspliced.tocsr()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    log("Loading scVI-annotated AnnData (backed) ...")
    a_scvi = ad.read_h5ad(SCVI_H5, backed='r')

    # ---- 1. cell selection: scVI obs minus leiden cluster 28 ----
    leiden_str = a_scvi.obs['leiden'].astype(str)
    keep_mask  = ~leiden_str.isin(EXCLUDE_LEIDEN)
    n_drop = (~keep_mask).sum()
    log(f"  scVI cells total: {a_scvi.n_obs}; dropping leiden={EXCLUDE_LEIDEN}: {n_drop} → keeping {keep_mask.sum()}")

    obs_keep = a_scvi.obs.loc[keep_mask].copy()
    # cache per-sample membership for fast lookup
    samples = obs_keep['sample'].astype(str)
    barcodes_set_global = set(obs_keep.index)
    # X_scVI subset (load fully, only ~95 MB)
    X_scvi_keep = a_scvi.obsm['X_scVI'][keep_mask.values].astype(np.float32)
    X_umap_keep = a_scvi.obsm['X_umap'][keep_mask.values].astype(np.float32) if 'X_umap' in a_scvi.obsm else None

    # ---- 2. HVG list (ENSG IDs) ----
    hvg_mask = a_scvi.var['highly_variable'].values.astype(bool)
    hvg_ensg = a_scvi.var.index[hvg_mask].tolist()
    hvg_name = a_scvi.var['gene_name'][hvg_mask].astype(str).tolist() if 'gene_name' in a_scvi.var else hvg_ensg
    hvg_pos  = {g: i for i, g in enumerate(hvg_ensg)}
    log(f"  HVG count (reused from scVI run): {len(hvg_ensg)}")

    var_df = pd.DataFrame({'gene_name': hvg_name}, index=hvg_ensg)

    # ---- 3. per-sample extraction ----
    sample_list = sorted(os.listdir(GW_DIR))
    log(f"  samples to read: {len(sample_list)}")

    pieces = []  # (barcodes_arr, spliced_csr, unspliced_csr)
    for s in sample_list:
        t0 = time.time()
        # restrict want-set to this sample's expected barcodes (subset of global)
        bc_in_sample = obs_keep.index[samples == s]
        if len(bc_in_sample) == 0:
            log(f"  [skip] {s}: no cells in scVI annotation")
            continue
        want_set = set(bc_in_sample)
        out = load_one_sample(s, hvg_ensg, want_set, hvg_pos)
        if out is None:
            continue
        bcs, S_, U_ = out
        pieces.append((bcs, S_, U_))
        log(f"  {s}: kept {len(bcs):>6d} cells   ({time.time()-t0:.1f}s)")

    log(f"Concatenating {len(pieces)} samples ...")
    all_bcs = np.concatenate([p[0] for p in pieces])
    S_all   = sp.vstack([p[1] for p in pieces]).tocsr()
    U_all   = sp.vstack([p[2] for p in pieces]).tocsr()
    log(f"  raw concatenated: {S_all.shape}")
    del pieces; gc.collect()

    # ---- 4. align to scVI obs_keep order (so X_scVI rows match) ----
    log("Aligning to scVI cell order ...")
    bc_to_idx = pd.Series(np.arange(len(all_bcs)), index=all_bcs)
    target_idx = bc_to_idx.reindex(obs_keep.index)
    matched = target_idx.notna()
    if not matched.all():
        n_missing = (~matched).sum()
        log(f"  WARN: {n_missing} scVI cells had no raw mtx match — dropping them")
        obs_keep    = obs_keep.loc[matched]
        X_scvi_keep = X_scvi_keep[matched.values]
        if X_umap_keep is not None:
            X_umap_keep = X_umap_keep[matched.values]
        target_idx  = target_idx.loc[matched]
    perm = target_idx.values.astype(np.int64)
    S_all = S_all[perm]
    U_all = U_all[perm]
    log(f"  aligned: {S_all.shape}; X_scVI {X_scvi_keep.shape}")

    # ---- 5. assemble AnnData ----
    log("Assembling AnnData ...")
    keep_obs_cols = ['sample', 'quality', 'leiden', 'cell_type', 'cluster_celltype',
                     'n_genes_by_counts', 'total_counts', 'pct_counts_mt']
    keep_obs_cols = [c for c in keep_obs_cols if c in obs_keep.columns]
    obs_df = obs_keep[keep_obs_cols].copy()
    obs_df.index = obs_keep.index

    # initial X = spliced (will be log-normalized after scvelo)
    adata = ad.AnnData(
        X=S_all.copy(),
        obs=obs_df,
        var=var_df,
        layers={'spliced': S_all, 'unspliced': U_all},
        obsm={'X_scVI': X_scvi_keep, **({'X_umap': X_umap_keep} if X_umap_keep is not None else {})}
    )
    log(f"  AnnData {adata.shape}; layers={list(adata.layers)}; obsm={list(adata.obsm)}")

    # ---- 6. pre-normalization U-fraction diagnostic ----
    u_sum = np.asarray(adata.layers['unspliced'].sum(axis=1)).flatten()
    s_sum = np.asarray(adata.layers['spliced'].sum(axis=1)).flatten()
    u_frac = u_sum / np.maximum(u_sum + s_sum, 1.0)
    adata.obs['u_frac_raw'] = u_frac
    log("U-fraction by sample (raw):")
    by_sample = adata.obs.groupby('sample', observed=True)['u_frac_raw'].agg(['mean', 'std', 'median'])
    print(by_sample.to_string())

    # ---- 7. normalize spliced and unspliced separately ----
    log("Per-cell normalization (spliced and unspliced separately) ...")
    scv.pp.normalize_per_cell(adata, layers='all', counts_per_cell_after=None)

    # ---- 8. moments via kNN on X_scVI ----
    log("Building kNN graph on X_scVI ...")
    sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, use_rep='X_scVI', random_state=0)

    log("Computing Ms / Mu via scvelo.pp.moments (reuses existing neighbors) ...")
    scv.pp.moments(adata, n_pcs=None, n_neighbors=None)
    log(f"  Ms shape={adata.layers['Ms'].shape}, Mu shape={adata.layers['Mu'].shape}")

    # ---- 9. add pluripotency tier ----
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tool.utils import add_pluripotency_tier
    add_pluripotency_tier(adata)

    # ---- 10. save ----
    log(f"Saving → {OUT_H5}")
    adata.write_h5ad(OUT_H5, compression='gzip')
    log("Done.")


if __name__ == '__main__':
    main()
