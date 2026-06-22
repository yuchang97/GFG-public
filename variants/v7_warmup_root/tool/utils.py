import numpy as np
import torch
from sklearn.decomposition import PCA
import os
import scvelo as scv

def z_score(x, mean, std):
    if isinstance(mean, np.ndarray):
        mean = torch.tensor(mean, dtype=x.dtype, device=x.device if isinstance(x, torch.Tensor) else None)
    if isinstance(std, np.ndarray):
        std = torch.tensor(std, dtype=x.dtype, device=x.device if isinstance(x, torch.Tensor) else None)
    return (x - mean) / std

def re_z_score(x, mean, std):
    if isinstance(mean, np.ndarray):
        mean = torch.tensor(mean, dtype=x.dtype, device=x.device if isinstance(x, torch.Tensor) else None)
    if isinstance(std, np.ndarray):
        std = torch.tensor(std, dtype=x.dtype, device=x.device if isinstance(x, torch.Tensor) else None)
    return x * std + mean

def compute_pred(adata, dataloader, model, device='cuda'):
    u_preds, s_preds, tv_u_preds, tv_s_preds, v_u_preds, v_s_preds = [], [], [], [], [], []

    for i, batch in enumerate(dataloader):
        # batch is (inputs, is_root) tuple, consistent with training
        if isinstance(batch, (list, tuple)):
            batch_inputs, is_root = batch
        else:
            batch_inputs = batch
            is_root = None

        x_hat, tv = model.predict(batch_inputs, device=device)
        # Split back to unspliced / spliced
        u_pred, s_pred = x_hat[:, :model.G], x_hat[:, model.G:]
        tv_u, tv_s = tv[:, :model.G], tv[:, model.G:]
        u_preds.append(u_pred.detach().cpu())
        s_preds.append(s_pred.detach().cpu())
        tv_u_preds.append(tv_u.detach().cpu())
        tv_s_preds.append(tv_s.detach().cpu())

    u_preds = torch.cat(u_preds, dim=0)
    s_preds = torch.cat(s_preds, dim=0)
    tv_u_preds = torch.cat(tv_u_preds, dim=0)
    tv_s_preds = torch.cat(tv_s_preds, dim=0)

    # Store in adata
    adata.obsm["u_pred"] = u_preds.numpy()
    adata.obsm["s_pred"] = s_preds.numpy()
    adata.obsm["v_u_pred"] = tv_u_preds.numpy()
    adata.obsm["v_s_pred"] = tv_s_preds.numpy()
    adata.layers["velocity"] = tv_s_preds.numpy()  # (N_cells, N_genes)

    scv.tl.velocity_graph(adata, vkey="velocity")

    return adata

def compute_latent(adata, dataloader, model, device='cuda'):
    import scanpy as sc
    """
    Compute model latent space latent_z, and store latent_presentation and latent_umap.

    Parameters:
        adata: AnnData object
        dataloader: DataLoader for the dataset
        model: trained VeloModel
        device: 'cuda' or 'cpu'
    """
    latent_name = "latent_presentation"
    umap_name = "latent_umap"
    pca_name = "latent_pca"

    n_neighbors = model.config.config["data"]['num_neighbor']

    latent_z_list = []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if isinstance(batch, (list, tuple)):
                batch_inputs, is_root = batch
            else:
                batch_inputs = batch
                is_root = None

            latent_z = model.get_latent(batch_inputs, device=device)  # (B, G * D)
            latent_z_list.append(latent_z.cpu())

    # Concatenate all batches
    latent_z = torch.cat(latent_z_list, dim=0)  # (N, G * D)

    pca = PCA(n_components=30, random_state=0)
    adata.obsm[latent_name] = pca.fit_transform(latent_z.cpu().numpy())

    # Compute PCA using latent representation
    tmp_adata = sc.AnnData(adata.obsm[latent_name])
    sc.tl.pca(tmp_adata, n_comps=2, random_state=42)
    adata.obsm[pca_name] = tmp_adata.obsm['X_pca']

    # Compute UMAP using latent representation
    tmp_adata = sc.AnnData(adata.obsm[latent_name])
    sc.pp.neighbors(tmp_adata, n_neighbors=n_neighbors, use_rep='X')
    sc.tl.umap(tmp_adata, n_components=2, min_dist=2, spread=6.0, random_state=42)
    adata.obsm[umap_name] = tmp_adata.obsm['X_umap']

    adata.obsm["X_ours"] = adata.obsm[umap_name]

    print(f"Latent representation saved to adata.obsm['{latent_name}'], UMAP saved to adata.obsm['{umap_name}']")
    return adata

def overlap_name(train_data, pred_data, ignore=True):
    """
    Return filtered train_data and pred_data containing the same intersection of genes (in consistent order).
    Optionally case-insensitive.
    """
    # Get gene name sets
    if ignore:
        genes_train = set(train_data.var.index.str.upper())
        genes_pred = set(pred_data.var.index.str.upper())
    else:
        genes_train = set(train_data.var.index)
        genes_pred = set(pred_data.var.index)

    # Compute intersection preserving train_data order
    if ignore:
        common_genes = [gene for gene in train_data.var.index if gene.upper() in genes_pred]
    else:
        common_genes = [gene for gene in train_data.var.index if gene in genes_pred]

    if len(common_genes) == 0:
        raise ValueError("No common genes between train_data and pred_data. Check gene naming (case, symbols, etc.).")
    else:
        print(f"Number of intersection genes: {len(common_genes)}")

    # Filter pred_data by intersection genes
    if ignore:
        upper_to_original_pred = {g.upper(): g for g in pred_data.var.index}
        upper_to_original_train = {g.upper(): g for g in train_data.var.index}

        matched_genes_pred = [upper_to_original_pred[g.upper()] for g in common_genes if g.upper() in upper_to_original_pred]
        matched_genes_train = [upper_to_original_train[g.upper()] for g in common_genes if g.upper() in upper_to_original_train]
    else:
        matched_genes_pred = common_genes
        matched_genes_train = common_genes

    # Ensure consistent gene order in both AnnData objects
    train_filtered = train_data[:, matched_genes_train].copy()
    pred_filtered = pred_data[:, matched_genes_pred].copy()

    return train_filtered, pred_filtered

def load_model(model, model_path, device='cuda'):
    """
    Load saved model parameters into a VeloModel instance.

    Parameters:
        model: VeloModel instance (unloaded)
        model_path: str, path to saved model parameters (.pth file)
        device: str, device ('cuda' or 'cpu')

    Returns:
        model: VeloModel instance with loaded parameters
    """
    print("Loading model")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_path} does not exist")

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"Model parameters loaded from {model_path}")
    return model

def find_cluster_key(adata, cluster_key=None):
    if cluster_key is None:
        cluster_label = ['cell_type', 'celltype', 'Celltype', 'Annotation', 'ClusterName', 'clusters', 'Clusters', 'cluster', 'Cluster', 'phase']
        cluster_key = next((s for s in cluster_label if s in adata.obs), None)
    if cluster_key is None:
        print("No cluster label found. Available:", adata.obs.columns.tolist())
        return None, None

    cluster_labels = adata.obs[cluster_key].astype('category').cat.codes.values
    cluster_labels = torch.tensor(cluster_labels, dtype=torch.long)
    print(f"Found {len(adata.obs[cluster_key].unique())} {cluster_key} labels: {adata.obs[cluster_key].unique()}")
    return cluster_key, cluster_labels

def concatenate_adata(adata1, adata2, ignore_case=True):
    """
    Concatenate two adata objects, keeping only unspliced, spliced and cluster information.

    Parameters:
        adata1: AnnData object, reference dataset
        adata2: AnnData object, dataset to concatenate
        ignore_case: bool, whether to ignore case when computing gene intersection

    Returns:
        combined_adata: concatenated AnnData object
    """
    from scipy import sparse
    import scanpy as sc
    # Get gene intersection
    adata1_common, adata2_common = overlap_name(adata1, adata2, ignore=ignore_case)

    cluster_key1, _ = find_cluster_key(adata1)
    cluster_key2, _ = find_cluster_key(adata2)

    # Extract required data
    def extract_data(adata, common_genes_idx, cluster_key):
        unspliced = adata.layers['unspliced'][:, common_genes_idx]
        spliced = adata.layers['spliced'][:, common_genes_idx]
        clusters = adata.obs[cluster_key].values
        X = spliced.copy()
        return unspliced, spliced, X, clusters

    # Get common gene indices
    common_genes = adata1_common.var.index.tolist()
    idx1 = [adata1.var.index.get_loc(gene) for gene in common_genes]
    idx2 = [adata2.var.index.get_loc(gene) for gene in common_genes]

    # Extract data
    unspliced1, spliced1, X1, clusters1 = extract_data(adata1, idx1, cluster_key1)
    unspliced2, spliced2, X2, clusters2 = extract_data(adata2, idx2, cluster_key2)

    # Create new AnnData object
    var_df = adata1_common.var.copy()

    obs_dict = {
        'dataset': ['dataset1'] * adata1.n_obs + ['dataset2'] * adata2.n_obs,
        cluster_key1: np.concatenate([clusters1, clusters2])
    }

    combined_adata = sc.AnnData(
        X=sparse.vstack([X1, X2]),
        obs=obs_dict,
        var=var_df
    )

    combined_adata.layers['unspliced'] = sparse.vstack([unspliced1, unspliced2])
    combined_adata.layers['spliced'] = sparse.vstack([spliced1, spliced2])

    print(f"Concatenation complete!")
    print(f"  Dataset 1 cells: {adata1.n_obs}")
    print(f"  Dataset 2 cells: {adata2.n_obs}")
    print(f"  Common genes: {len(common_genes)}")
    print(f"  Total cells: {combined_adata.n_obs}")
    print(f"  Cluster key: {cluster_key1}")
    print(f"  Number of clusters: {len(np.unique(combined_adata.obs[cluster_key1]))}")

    return combined_adata


def add_pluripotency_tier(adata, cell_type_key='cell_type', out_key='pluripotency_tier'):
    """Tag each cell with a 3-level pluripotency tier (high/medium/low) used by CBDir.

    Cells in 'Cycling proliferating progenitor' and non-neural lineages
    (Fibroblast, Vascular mural cell, Myeloid cell) get NaN — CBDir's
    `keep_type` returns no boundary nodes for NaN cluster labels, so they
    are silently excluded.

    Returns the (in-place updated) adata for chaining. Prints a summary count.
    """
    import pandas as pd
    from const.cluster_edges import PLURIPOTENCY_TIERS

    ct = adata.obs[cell_type_key].astype(str)
    tier = pd.Series(pd.NA, index=adata.obs_names, dtype='object')
    for t in ('high', 'medium', 'low'):
        tier[ct.isin(PLURIPOTENCY_TIERS[t])] = t

    adata.obs[out_key] = pd.Categorical(tier, categories=['high', 'medium', 'low'])

    counts = adata.obs[out_key].value_counts(dropna=False)
    print(f"[pluripotency_tier] {dict(counts)}")
    unmapped = ct[adata.obs[out_key].isna()].value_counts()
    if len(unmapped):
        print(f"[pluripotency_tier] unmapped (kept NaN): {dict(unmapped)}")
    return adata
