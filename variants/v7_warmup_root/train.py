'''
Usage:
    python -m src.train --dataset Pancreas --draw
    python -m src.train --dataset MouseBrain --seed 42 --device cuda:0
    python -m src.train --data_path ./data/MyData.h5ad --draw
'''

# Import modules
from model.model import VeloModel
from model.config import Config
from model.dataset import Data
from tool.utils import *
from tool.plot import *
from tool.evaluate import *
from preprocessing import *
import torch, os, argparse, json
from torch.utils.data import DataLoader, Dataset
from const.cluster_edges import all_edges
import random

import scvelo as scv


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.layer_states = dataset.layer_states

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, root = self.dataset[idx]
        return x, root, idx


# Dataset name to index mapping
DATASET_INDEX = {
    "DentateGyrus": 0,
    "Pancreas": 1,
    "MouseBrain": 2,
    "endocrinogenesis_day15": 3,
    "Hindbrain_GABA_Glio": 4,
    "erythroid_lineage": 5,
    "organoids": 6,
    "retina": 7,
    "reprogramming": 8,
}

DATASET_FILES = [
    "DentateGyrus.h5ad",
    "Pancreas.h5ad",
    "MouseBrain.h5ad",
    "endocrinogenesis_day15.h5ad",
    "Hindbrain_GABA_Glio.h5ad",
    "erythroid_lineage.h5ad",
    "organoids.h5ad",
    "retina.h5ad",
    "reprogramming.h5ad",
]


def parse_args():
    parser = argparse.ArgumentParser(description="GFG: RNA velocity model training")
    parser.add_argument("--draw", action="store_true", help="Plot figures after training")
    parser.add_argument("--load_model_path", type=str, default=None, help="Path to a saved model to load")
    parser.add_argument(
        "--skip_preprocess",
        action="store_true",
        help="Skip preprocessing (use when loading already-preprocessed .h5ad files).",
    )
    parser.add_argument("--dataset", type=str, default="Pancreas",
                        help="Dataset name (e.g., Pancreas, MouseBrain, DentateGyrus). "
                             f"Available: {list(DATASET_INDEX.keys())}")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to data directory or .h5ad file. Default: ./data/")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory (default: ./results/<dataset_name>)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility. If not set, a random seed is used.")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (default: cuda:0)")
    parser.add_argument("--graph_batching", action="store_true",
                        help="Use BFS-graph partition batching + precomputed sub-adjacency matrices "
                             "(skips per-batch sparse slicing and gives graph losses real signal).")
    parser.add_argument("--cluster_key", type=str, default=None,
                        help="obs column for ICCoh / CBDir cluster_key. If unset, auto-detect "
                             "(cell_type / celltype / clusters / ...).")
    args = parser.parse_args()
    return args


def train(args=None):
    if args is None:
        args = parse_args()

    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else 'cpu'

    # Resolve dataset index from name
    if args.dataset in DATASET_INDEX:
        data_index = DATASET_INDEX[args.dataset]
    else:
        print(f"Warning: Unknown dataset '{args.dataset}'. Defaulting to Pancreas.")
        data_index = 1

    data_dir = args.data_path or "./data/"
    if os.path.isdir(data_dir):
        default_raw_path = os.path.join(data_dir, DATASET_FILES[data_index])
        default_preprocessed_path = os.path.join(data_dir, "preprocessed", DATASET_FILES[data_index])
        data_path = default_preprocessed_path if args.skip_preprocess else default_raw_path
    else:
        data_path = data_dir
    dataset_key = os.path.basename(data_path)
    dataset_stem = os.path.splitext(dataset_key)[0]
    out_dir = args.out_dir or os.path.join("./results/", dataset_stem)
    figure_dir = os.path.join(out_dir, "figures")
    checkpoint_dir = os.path.join(out_dir, "checkpoint")
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    cluster_edges = all_edges.get(dataset_key)
    print("data_index:", data_index)
    print("data_path:", data_path)
    print("dataset_key:", dataset_key)
    print("out_dir:", out_dir)

    # Resolve seed
    seed = args.seed if args.seed is not None else random.randint(0, 10000)

    adata = load_data(data_path)
    config = Config(adata, seed=seed)

    if not args.skip_preprocess:
        adata = preprocess_data_scv(adata, n_top_genes=config.config["data"]["num_top_gene"], n_neighbors=config.config["data"]["num_neighbor"], seed=seed)
        config.update(adata)

    cluster_key, cluster_labels = find_cluster_key(adata, cluster_key=args.cluster_key)

    batch_size = config.config["train"]["batch_size"]

    base_dataset = Data(adata, spliced_key="Ms", unspliced_key="Mu")
    train_dataset = IndexedDataset(base_dataset)
    full_adj = adata.obsp["connectivities"].tocsr()
    num_cells, num_genes = adata.shape

    adjacency_matrices = None
    if args.graph_batching:
        from tool.graph_batching import bfs_partition, build_adjacency_matrices, measure_density
        print(f"[graph_batching] partitioning {num_cells} cells into batches of ~{batch_size}")
        batch_lists = bfs_partition(full_adj, batch_size, seed=seed)
        stats = measure_density(full_adj, batch_lists)
        print(f"[graph_batching] num_batches={len(batch_lists)} "
              f"density mean={stats['mean']:.5f} std={stats['std']:.5f} "
              f"range=[{stats['min']:.5f},{stats['max']:.5f}] empty_frac={stats['empty_frac']:.3f}")
        adjacency_matrices = build_adjacency_matrices(full_adj, batch_lists)
        if device.startswith("cuda"):
            adjacency_matrices = [m.to(device) for m in adjacency_matrices]
        batch_sampler = [b.tolist() for b in batch_lists]
        dataloader = DataLoader(train_dataset, batch_sampler=batch_sampler)
    else:
        dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = VeloModel(dataloader=dataloader, config=config, device=device, cluster_edge=None)

    # Load model if path specified
    if args.load_model_path:
        model = load_model(model, args.load_model_path, device=device)
    else:
        print("Starting training")
        if args.graph_batching:
            model.fit(adjacency_matrices=adjacency_matrices, device=device, save_path=checkpoint_dir)
        else:
            model.fit(adjacency_matrix=full_adj, device=device, save_path=checkpoint_dir)

    # Prediction
    print("Starting prediction")
    dataloader = DataLoader(base_dataset, batch_size=batch_size, shuffle=False)
    adata = compute_pred(adata, dataloader, model, device=device)
    adata = compute_latent(adata, dataloader, model, device=device)

    print("Computing velocity embedding in UMAP space")
    # DG h5ad has no pre-computed X_umap; alias from compute_latent's X_ours so scvelo can find it
    if "X_umap" not in adata.obsm:
        adata.obsm["X_umap"] = adata.obsm["X_ours"]
    scv.tl.velocity_embedding(adata, basis="umap", vkey="velocity")
    scv.tl.velocity_confidence(adata)

    velocity_consistency_score = adata.obs['velocity_confidence'].mean()
    print(f"Velocity confidence score: {velocity_consistency_score:.4f}")

    velocity_coherence_score = evaluate_coherence(adata, vkey="velocity").mean()
    print(f"Velocity coherence score: {velocity_coherence_score:.4f}")
    iccoh_score = None
    cbdir = None
    if cluster_key is not None:
        latent_z = adata.obsm["latent_presentation"]
        pca = PCA(n_components=10)
        latent_z = pca.fit_transform(latent_z)
        iccoh_score = evaluate_ICCoh(adata, cluster_key=cluster_key, velocity_key='velocity')

        if cluster_edges is not None:
            _, cbdir = evaluate_CBDir2(
                adata,
                cluster_key=cluster_key,
                velocity_key="velocity",
                cluster_edges=cluster_edges,
            )
            print(f"CBdir(without graph): {cbdir:.4f}")

    metrics = {
        "dataset": dataset_key,
        "data_path": data_path,
        "cluster_key": cluster_key,
        "velocity_confidence_mean": float(velocity_consistency_score),
        "velocity_coherence_mean": float(velocity_coherence_score),
        "ICCoh_mean": None if iccoh_score is None else float(iccoh_score),
        "CBDir_mean": None if cbdir is None else float(cbdir),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if args.draw:
        plot_velocity_stream(
            adata,
            vkey="velocity",
            basis="pca",
            cluster_key=cluster_key,
            save_path=os.path.join(figure_dir, "velocity_stream.png"),
        )
        plot_s_v_distribution(
            adata,
            save_path=os.path.join(figure_dir, "s_v.png"),
            quantile=0.975,
        )
        plot_loss_curves(
            model.config.history,
            save_path=os.path.join(figure_dir, "loss_curve.png"),
        )
        plot_paga(
            adata,
            cluster_key=cluster_key,
            basis="latent_umap",
            title="Umap PAGA(latent)",
            save_path=os.path.join(figure_dir, "PAGA_latent.png"),
        )
        if cluster_key is not None:
            plot_latent(
                adata.obsm["latent_umap"],
                cluster_labels,
                save_path=os.path.join(figure_dir, "latent.png"),
            )

    return adata


if __name__ == "__main__":
    train()
