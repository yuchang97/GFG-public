import numpy as np
import torch
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
from sklearn.svm import SVC

def evaluate_coherence(adata, vkey="velocity", eps=1e-9):
    """
    Compute velocity coherence for each cell using cosine similarity matrix + KNN graph.
    """
    # Get velocity matrix
    V = adata.layers[vkey]
    if isinstance(V, np.ndarray):
        V = torch.tensor(V, dtype=torch.float32)
    elif torch.is_tensor(V):
        pass
    else:
        V = torch.tensor(V.toarray(), dtype=torch.float32)

    if V.dim() == 3:
        V = V.squeeze(-1)

    V_norm = V / (V.norm(dim=1, keepdim=True) + eps)

    cos_sim_matrix = V_norm @ V_norm.T

    G = adata.obsp["connectivities"]
    if not isinstance(G, torch.Tensor):
        G = torch.tensor(G.toarray(), dtype=torch.float32)

    G = G / (G.sum(dim=1, keepdim=True) + eps)
    coherence = (G * cos_sim_matrix).sum(dim=1)
    adata.obs["velocity_coherence"] = coherence.numpy().flatten()
    return coherence

def evaluate_state_prediction(adata, label_key, latent):
    if label_key not in adata.obs:
        print(f"'{label_key}' not found in adata.obs. Available keys: {adata.obs.columns.tolist()}")
        return None

    labels = adata.obs[label_key].astype(str).values
    X_train, X_test, y_train, y_test = train_test_split(latent, labels, test_size=0.2, random_state=42)

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy of predicting '{label_key}' using latent representation: {acc:.4f}")
    return acc

def evaluate_state_prediction_nonlinear(adata, label_key, latent):
    """
    Evaluate latent representation classification capability using nonlinear classifier (SVM RBF).
    """
    if label_key not in adata.obs:
        print(f"'{label_key}' not found in adata.obs. Available keys: {adata.obs.columns.tolist()}")
        return None

    labels = adata.obs[label_key].astype(str).values
    X_train, X_test, y_train, y_test = train_test_split(latent, labels, test_size=0.2, random_state=42)

    # Nonlinear classifier - RBF SVM
    clf = SVC(kernel="rbf", C=10, gamma="scale")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"[Nonlinear SVM-RBF] Accuracy of predicting '{label_key}' using latent representation: {acc:.4f}")
    return acc

def inter_intra_class_distance_ratio(adata, label_key, latent):
    from itertools import combinations
    if label_key not in adata.obs:
        print(f"'{label_key}' not found in adata.obs. Available keys: {adata.obs.columns.tolist()}")
        return None

    labels = adata.obs[label_key].astype(str).values
    unique_labels = np.unique(labels)

    # Compute class centers
    class_means = {}
    intra_distances = []

    for lab in unique_labels:
        z_c = latent[labels == lab]
        mu_c = z_c.mean(axis=0)
        class_means[lab] = mu_c

        # Intra-class distance
        intra = np.mean(np.sum((z_c - mu_c) ** 2, axis=1))
        intra_distances.append(intra)

    D_intra = np.mean(intra_distances)

    # Inter-class distance
    inter_distances = []
    for lab1, lab2 in combinations(unique_labels, 2):
        mu1 = class_means[lab1]
        mu2 = class_means[lab2]
        inter = np.sum((mu1 - mu2) ** 2)
        inter_distances.append(inter)

    D_inter = np.mean(inter_distances)

    ratio = D_inter / (D_intra + 1e-8)

    print(f"Intra-class distance: {D_intra:.4f}")
    print(f"Inter-class distance: {D_inter:.4f}")
    print(f"Inter/Intra distance ratio: {ratio:.4f}")

    return {
        "intra_class_distance": D_intra,
        "inter_class_distance": D_inter,
        "ratio": ratio
    }

def get_neighbors_from_adata(adata):
    """Extract neighbor indices from adata.obsp['distances']."""
    dists = adata.obsp["distances"]
    if not sp.isspmatrix_csr(dists):
        dists = sp.csr_matrix(dists)

    n_neighbors = adata.uns["neighbors"]["params"]["n_neighbors"]

    indices = []
    for i in range(dists.shape[0]):
        row = dists[i].toarray().ravel()
        # argsort to get top n_neighbors+1 (including self)
        neighbors = np.argsort(row)[:n_neighbors+1]
        indices.append(neighbors)
    return np.array(indices)

def evaluate_ICCoh(adata, cluster_key="clusters", velocity_key="velocity"):
    """
    Compute Inter-cluster coherence (ICCoh).

    Parameters
    ----------
    adata : AnnData
        AnnData object containing embedding and velocity.
    cluster_key : str
        Key for cluster labels in obs.
    velocity_key : str
        Key for velocity in adata.layers.

    Returns
    -------
    iccoh_score : float
        ICCoh score (0~1).
    """
    import itertools

    print("Computing ICCoh")
    if velocity_key not in adata.layers:
        raise ValueError(f"{velocity_key} not found in adata.layers")
    if cluster_key not in adata.obs:
        raise ValueError(f"{cluster_key} not found in adata.obs")

    V = adata.layers[velocity_key]  # (n_cells, n_features)
    if isinstance(V, np.ndarray):
        velocities = V
    else:
        velocities = V.toarray() if sp.issparse(V) else np.array(V)

    labels = adata.obs[cluster_key].astype("category").cat.codes.values
    unique_labels = np.unique(labels)

    cluster_scores = []
    cluster_sizes = []

    for ul in unique_labels:
        idx = np.where(labels == ul)[0]
        if len(idx) < 2:
            continue  # Need at least 2 cells for cosine similarity

        v_cluster = velocities[idx]
        # Normalize velocity vectors
        norms = np.linalg.norm(v_cluster, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1e-9
        v_unit = v_cluster / norms

        # Pairwise cosine similarity average
        sims = []
        for i, j in itertools.combinations(range(len(idx)), 2):
            cos_sim = np.dot(v_unit[i], v_unit[j])
            sims.append(cos_sim)
        cluster_score = np.mean(sims)
        cluster_scores.append(cluster_score)
        cluster_sizes.append(len(idx))

    if len(cluster_scores) == 0:
        print("No clusters available for ICCoh computation")
        return 0.0

    # Weighted average
    cluster_sizes = np.array(cluster_sizes)
    iccoh_score = np.average(cluster_scores, weights=cluster_sizes)
    print(f"ICCoh score: {iccoh_score:.4f}")
    return iccoh_score

def evaluate_ICCoh_local(adata, cluster_key="clusters", velocity_key="velocity", n_neighbors=None):
    """
    Compute local neighbor-based intra-cluster velocity direction coherence (Local ICCoh).
    """
    print("Computing Local ICCoh (neighbor-based)")

    if velocity_key not in adata.layers:
        raise ValueError(f"{velocity_key} not found in adata.layers")
    if cluster_key not in adata.obs:
        raise ValueError(f"{cluster_key} not found in adata.obs")

    # Get velocity
    V = adata.layers[velocity_key]
    velocities = V.toarray() if sp.issparse(V) else V.copy()

    labels = adata.obs[cluster_key].values
    unique_labels = np.unique(labels)

    # Get neighbor indices
    indices = get_neighbors_from_adata(adata)  # shape: (n_cells, n_neighbors+1)
    if n_neighbors is None:
        n_neighbors = indices.shape[1] - 1

    local_sims = []

    for i in range(adata.n_obs):
        ci = labels[i]
        neighbor_idx = indices[i][1:]  # k neighbors (excluding self)

        # Filter same-cluster neighbors
        same_cluster_mask = (labels[neighbor_idx] == ci)
        neighbor_in_cluster = neighbor_idx[same_cluster_mask]

        if len(neighbor_in_cluster) == 0:
            continue

        vi = velocities[i]
        vj_batch = velocities[neighbor_in_cluster]

        # Normalize
        vi_norm = np.linalg.norm(vi)
        vj_norms = np.linalg.norm(vj_batch, axis=1)

        if vi_norm < 1e-9 or np.any(vj_norms < 1e-9):
            continue

        vi_unit = vi / vi_norm
        vj_unit = vj_batch / vj_norms[:, None]

        # Compute cosine similarity between current cell and each same-cluster neighbor
        sims = np.dot(vj_unit, vi_unit)
        local_sims.append(np.mean(sims))

    if len(local_sims) == 0:
        print("Not enough local same-cluster neighbors for Local ICCoh computation")
        return 0.0

    local_iccoh = np.mean(local_sims)
    print(f"Local ICCoh score: {local_iccoh:.4f} (based on {len(local_sims)} cells)")
    return local_iccoh


import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse

def evaluate_CBDir2(adata, cluster_key, velocity_key, cluster_edges, return_raw=False, x_emb="X_umap"):
    def keep_type(adata, nodes, target, cluster_key):
        return nodes[adata.obs[cluster_key].iloc[nodes].values == target]
    scores = {}
    all_scores = {}

    if x_emb == "X_umap":
        v_emb = adata.obsm['{}_umap'.format(velocity_key)]
    else:
        v_emb = adata.obsm[[key for key in adata.obsm if key.startswith(velocity_key)][0]]

    x_emb = adata.obsm[x_emb]

    for u, v in cluster_edges:
        sel = adata.obs[cluster_key] == u
        nbs = adata.uns['neighbors']['indices'][sel]

        boundary_nodes = map(lambda nodes: keep_type(adata, nodes, v, cluster_key), nbs)
        x_points = x_emb[sel]
        x_velocities = v_emb[sel]

        type_score = []
        for x_pos, x_vel, nodes in zip(x_points, x_velocities, boundary_nodes):
            if len(nodes) == 0:
                continue

            position_dif = x_emb[nodes] - x_pos
            dir_scores = cosine_similarity(position_dif, x_vel.reshape(1, -1)).flatten()
            type_score.append(np.mean(dir_scores))

        scores[(u, v)] = np.mean(type_score)
        all_scores[(u, v)] = type_score

    if return_raw:
        return all_scores

    return scores, np.mean([sc for sc in scores.values() if not np.isnan(sc)])

def evaluate_CBDir3(adata, cluster_key, velocity_key, cluster_edges, return_raw=False, x_emb="X_umap"):
    def keep_type(adata, nodes, target, cluster_key):
        """Only keep neighbor nodes belonging to the target cluster."""
        return nodes[adata.obs[cluster_key].iloc[nodes].values == target]

    scores = {}
    all_scores = {}

    # Get velocity embedding
    if x_emb == "X_umap":
        v_emb = adata.obsm['{}_umap'.format(velocity_key)]
    else:
        v_emb = adata.obsm[[key for key in adata.obsm if key.startswith(velocity_key)][0]]

    # Get coordinate embedding
    x_emb = adata.obsm[x_emb]

    # Get velocity graph
    vg = adata.uns['velocity_graph']  # csr_matrix
    n_cells = adata.n_obs

    for u, v in cluster_edges:
        # Boolean index to NumPy array
        sel = np.array(adata.obs[cluster_key] == u)

        # Select corresponding rows
        sel_rows = vg[sel]  # csr_matrix of selected cells

        # Non-zero columns per row as neighbors
        nbs_list = [row.indices for row in sel_rows]

        # boundary_nodes: only keep neighbors belonging to target cluster v
        boundary_nodes = map(lambda nodes: keep_type(adata, nodes, v, cluster_key), nbs_list)

        x_points = x_emb[sel]
        x_velocities = v_emb[sel]

        type_score = []
        for x_pos, x_vel, nodes in zip(x_points, x_velocities, boundary_nodes):
            if len(nodes) == 0:
                continue

            position_dif = x_emb[nodes] - x_pos
            dir_scores = cosine_similarity(position_dif, x_vel.reshape(1, -1)).flatten()
            type_score.append(np.mean(dir_scores))

        # Average direction consistency score
        scores[(u, v)] = np.mean(type_score) if len(type_score) > 0 else np.nan
        all_scores[(u, v)] = type_score

    if return_raw:
        return all_scores

    # Return per-edge scores + mean of all non-NaN scores
    avg_score = np.mean([sc for sc in scores.values() if not np.isnan(sc)])
    return scores, avg_score


def compute_velocity_from_graph(
    adata,
    embedding="umap",
    new_key="velocity"
):
    """
    Compute velocity vectors in low-dimensional embedding space from velocity_graph.

    Parameters
    ----------
    adata : AnnData
        Must contain adata.uns['velocity_graph'] and adata.obsm['X_{embedding}'].
    embedding : str
        Name of the low-dimensional embedding (e.g. 'umap').
    new_key : str
        Key for storing the resulting velocity vectors in adata.obsm.

    Returns
    -------
    adata : AnnData
    """

    if 'velocity_graph' not in adata.uns:
        raise ValueError("'velocity_graph' not found in adata.uns")

    embedding_key = f"X_{embedding}"
    if embedding_key not in adata.obsm:
        raise ValueError(f"'{embedding_key}' not found in adata.obsm")

    vg = adata.uns['velocity_graph']          # sparse matrix (n_cells, n_cells)
    x_emb = adata.obsm[embedding_key]         # (n_cells, dim)

    n_cells, dim = x_emb.shape
    velocities = np.zeros((n_cells, dim))

    for i in range(n_cells):
        row = vg[i]
        neighbors = row.indices
        weights = row.data

        if len(neighbors) == 0 or weights.sum() == 0:
            continue

        directions = x_emb[neighbors] - x_emb[i]
        velocities[i] = (directions * weights[:, None]).sum(axis=0) / weights.sum()

    adata.obsm[new_key] = velocities
    return adata
