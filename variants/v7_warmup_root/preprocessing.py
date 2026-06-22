import scanpy as sc
import scvelo as scv
import numpy as np
import anndata as ad

def load_data(path):
    adata = sc.read(path, cache=True)

    print(f"Data loaded:")
    print(f"  Number of cells: {adata.n_obs}")
    print(f"  Number of genes: {adata.n_vars}")

    adata = check_layers(adata)
    return adata

def clean_nan_inf(adata: ad.AnnData) -> ad.AnnData:
    # ---- Clean .X ----
    data = adata.X
    if hasattr(data, "toarray"):
        data = data.toarray()
    adata.X = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    print("[clean_nan_inf] Cleaned: X")

    # ---- Clean all layers ----
    for layer_name, layer_data in adata.layers.items():
        if hasattr(layer_data, "toarray"):
            layer_data = layer_data.toarray()
        adata.layers[layer_name] = np.nan_to_num(layer_data, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"[clean_nan_inf] Cleaned: {layer_name}")

    return adata

def build_neighbor_indices(adata, n_neighbors=30, n_pcs=30):
    neighbors = adata.uns.setdefault("neighbors", {})
    existing_indices = neighbors.get("indices")
    if existing_indices is not None:
        return adata

    distances = adata.obsp["distances"].tocsr()
    indices = []

    for i in range(adata.n_obs):
        row_start, row_end = distances.indptr[i], distances.indptr[i + 1]
        row_indices = distances.indices[row_start:row_end]
        row_distances = distances.data[row_start:row_end]

        order = np.argsort(row_distances)
        row_indices = row_indices[order]
        row_indices = row_indices[row_indices != i][:n_neighbors]
        indices.append(row_indices.astype(np.int64, copy=False))

    row_lengths = {len(row) for row in indices}
    if len(row_lengths) == 1:
        neighbors["indices"] = np.vstack(indices)
    else:
        neighbors["indices"] = np.array(indices, dtype=object)
    return adata

def check_layers(adata):
    layers = adata.layers.keys()

    # If no 'spliced' but has labeled/unlabeled, merge them
    if 'spliced' not in layers:
        if 'labeled_spliced' in layers and 'unlabeled_spliced' in layers:
            adata.layers['spliced'] = adata.layers['labeled_spliced'] + adata.layers['unlabeled_spliced']
            print("Built 'spliced' layer (labeled + unlabeled spliced)")
    if 'unspliced' not in layers:
        if 'labeled_unspliced' in layers and 'unlabeled_unspliced' in layers:
            adata.layers['unspliced'] = adata.layers['labeled_unspliced'] + adata.layers['unlabeled_unspliced']
            print("Built 'unspliced' layer (labeled + unlabeled unspliced)")

    return adata

def add_root_mask(adata, root_cluster='NMP', cluster_key='cluster'):
    """
    Automatically mark root cells in adata.obs['is_root'] and return mask.
    """
    mask = adata.obs[cluster_key].astype(str) == str(root_cluster)
    if mask.sum() > 0:
        adata.obs['is_root'] = mask
        print(f"Found {mask.sum()} root cells: {cluster_key} == '{root_cluster}'")
        return adata, mask.values

    # Fallback: use top 50 cells with highest unspliced ratio
    u = adata.layers['unspliced'].sum(1)
    s = adata.layers['spliced'].sum(1)
    ratio = u / (u + s + 1e-8)
    if hasattr(ratio, 'A1'):
        ratio = ratio.A1
    top_idx = ratio.argsort()[-50:][::-1]
    mask = np.zeros(adata.n_obs, dtype=bool)
    mask[top_idx] = True

    adata.obs['is_root'] = mask
    print("No cluster name matched, used top-50 highest u/(u+s) cells as root")
    return adata, mask

def is_preprocessed(adata):
    """Check if adata already contains preprocessed moments and embeddings."""
    has_moments = 'Mu' in adata.layers and 'Ms' in adata.layers
    has_neighbors = 'neighbors' in adata.uns and 'connectivities' in adata.obsp
    has_umap = 'X_umap' in adata.obsm
    return has_moments and has_neighbors and has_umap


def preprocess_data_scv(adata, n_top_genes: int = 1000, n_neighbors=30, seed=42):
    """
    Standard scVelo preprocessing pipeline.

    If the data already contains moments (Mu, Ms), neighbors, and UMAP,
    preprocessing is skipped and only neighbor indices are rebuilt.

    Parameters:
        adata: AnnData object with spliced/unspliced layers
        n_top_genes: number of top genes to keep
        n_neighbors: number of neighbors for KNN graph
        seed: random seed for reproducibility

    Returns:
        adata: preprocessed AnnData object
    """
    if is_preprocessed(adata):
        print("Data already preprocessed (Mu/Ms/neighbors/UMAP found). Skipping re-preprocessing.")
        adata = build_neighbor_indices(adata, n_neighbors=n_neighbors)
        return adata

    scv.pp.filter_and_normalize(adata, min_shared_counts=20)
    if adata.n_vars > n_top_genes:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, subset=True)

    sc.tl.pca(adata, n_comps=30, random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=30)
    scv.pp.moments(adata)
    sc.tl.umap(adata, random_state=seed)

    adata = build_neighbor_indices(adata, n_neighbors=n_neighbors)

    return adata
