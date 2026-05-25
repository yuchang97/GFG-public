# GFG: Gene Flow Graph for RNA Velocity Estimation

GFG is a deep learning framework for RNA velocity estimation in single-cell transcriptomics. It introduces a dual-branch architecture that separately encodes cell state (manifold) and velocity information into disentangled latent spaces, discretizes them through soft vector quantization codebooks, and computes observation-space velocities via a Neural Tangent Probability Layer (NTPL). An ODE minimum residual constraint enforces consistency with the classical RNA splicing kinetics model, while graph-based smoothness and alignment losses leverage the cell neighborhood graph to produce spatially coherent velocity fields.

---

## Architecture Overview

GFG consists of four major components:

1. **Dual-Branch Encoder.** Two independent MLP-Transformer encoders map each cell's concatenated unspliced/spliced expression vector into per-gene latent codes: a *manifold encoder* for cell state and a *velocity encoder* for velocity direction. Each encoder applies gene-wise z-score normalization, passes the (u, s) pair per gene through shared hidden layers with GELU activations, and refines the gene-level representations with a single-layer Transformer self-attention block so that genes can exchange information.

2. **Soft Vector Quantization (VQ) Codebook.** Each branch has its own learnable codebook of K codewords. Rather than hard assignment, GFG uses softmax over negative distances (Euclidean or cosine) to produce soft mixture weights, yielding a quantized latent vector per gene. The codebook loss combines a commitment term (MSE between encoder output and quantized vector) and an entropy regularization term that encourages uniform codebook utilization.

3. **Neural Tangent Probability Layer (NTPL).** Instead of decoding velocity with a separate network, GFG computes the observation-space velocity as the Jacobian-vector product (JVP) of the state decoder with respect to the velocity latent code: `v_x = J_g(z_s) * z_v`. This ensures that velocity lies in the tangent space of the learned manifold. The JVP is computed efficiently via `torch.autograd.functional.jvp`.

4. **ODE Minimum Residual Constraint.** GFG enforces the classical RNA splicing ODE `du/dt = alpha - beta * u`, `ds/dt = beta * u - gamma * s` without explicitly learning rate parameters. Instead, it solves a per-gene ridge regression for (alpha, beta, gamma) in closed form and penalizes the residual between predicted and ODE-projected velocities, with an optional non-negativity penalty on the rate parameters.

**Graph Regularization.** Two losses operate on the cell kNN adjacency graph:
- *Smoothness loss*: encourages neighboring cells to have similar velocity directions (cosine similarity).
- *Alignment loss*: encourages each cell's velocity to point toward its neighbors' expression values, computed in a PCA-projected space for numerical stability.

---

## Code Structure

```
GFG_publish/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── setup.py                            # Package installation
├── run_mousebrain.sh                   # One-click entry point (delegates to scripts/)
├── .gitignore
│
├── configs/                            # YAML configuration files
│   ├── default.yaml                    #   Default hyperparameters
│   ├── mousebrain.yaml                 #   MouseBrain-specific config
│   └── pancreas.yaml                   #   Pancreas-specific config
│
├── scripts/                            # Shell scripts for each dataset
│   ├── run_mousebrain.sh
│   └── run_pancreas.sh
│
├── data/                               # Place .h5ad files here
│
├── results/                            # Training outputs (auto-created)
│
├── src/
│   ├── train.py                        # Main training entry point & CLI
│   ├── preprocessing.py                # Data loading, scVelo preprocessing pipeline
│   │
│   ├── model/
│   │   ├── model.py                    #   VeloModel: full model, training loop, prediction
│   │   ├── encoder.py                  #   MLP + Transformer encoder (shared by both branches)
│   │   ├── decoder.py                  #   State decoder (BaseDecoder), NTPL (JVP), ODE loss
│   │   ├── codebook.py                 #   SoftVectorQuantizer module
│   │   ├── config.py                   #   Config class: hyperparameters, seed, loss history
│   │   └── dataset.py                  #   PyTorch Dataset wrapper for AnnData
│   │
│   ├── tool/
│   │   ├── loss.py                     #   Loss functions (smooth, align, align_pca, prediction)
│   │   ├── evaluate.py                 #   Evaluation metrics (coherence, ICCoh, CBDir)
│   │   ├── utils.py                    #   Utilities (predict, latent computation, model I/O)
│   │   └── plot.py                     #   Visualization (stream plots, loss curves, PAGA, etc.)
│   │
│   └── const/
│       └── cluster_edges.py            #   Ground-truth cell-type transition edges per dataset
│
└── examples/                           # (Placeholder for notebooks or example scripts)
```

---

## Installation

### Option A: Conda environment (recommended)

```bash
conda create -n gfg python=3.9 -y
conda activate gfg

# Install PyTorch (adjust for your CUDA version; see https://pytorch.org)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install remaining dependencies
pip install -r requirements.txt
```

### Option B: pip only

```bash
pip install -r requirements.txt
```

### Option C: editable install

```bash
pip install -e .
```

### Dependencies

| Package | Minimum Version |
|---------|----------------|
| torch | >= 1.10.0 |
| scanpy | >= 1.9.0 |
| scvelo | >= 0.2.4 |
| anndata | >= 0.8.0 |
| numpy | >= 1.20.0 |
| scipy | >= 1.7.0 |
| scikit-learn | >= 1.0.0 |
| matplotlib | >= 3.5.0 |
| seaborn | >= 0.11.0 |
| pandas | >= 1.3.0 |
| adjustText | >= 0.7.3 |
| pyyaml | >= 5.4 |
| thop | >= 0.1.1 |

Python >= 3.8 is required.

---

## Data Preparation

### Supported Datasets

GFG supports 9 single-cell RNA velocity benchmark datasets. Place each `.h5ad` file in the `data/` directory.

| Dataset | File Name | Biological System | Known Transition Edges |
|---------|-----------|--------------------|----------------------|
| MouseBrain | `MouseBrain.h5ad` | Neurogenesis | 5 |
| Pancreas | `Pancreas.h5ad` | Endocrine development | 7 |
| DentateGyrus | `DentateGyrus.h5ad` | Dentate gyrus neurogenesis | 4 |
| endocrinogenesis_day15 | `endocrinogenesis_day15.h5ad` | Endocrinogenesis (day 15) | 7 |
| Hindbrain_GABA_Glio | `Hindbrain_GABA_Glio.h5ad` | Hindbrain GABA/gliogenesis | 5 |
| erythroid_lineage | `erythroid_lineage.h5ad` | Erythroid differentiation | 4 |
| organoids | `organoids.h5ad` | Intestinal organoids | 2 |
| retina | `retina.h5ad` | Retinal development | 4 |
| reprogramming | `reprogramming.h5ad` | Cell reprogramming | 10 |

### Data format

Each `.h5ad` file (AnnData) must contain at minimum:
- **Layers**: `spliced` and `unspliced` count matrices. If only `labeled_spliced` / `unlabeled_spliced` (and their unspliced counterparts) are present, the preprocessing step will merge them automatically.
- **Observations**: a cluster annotation column (auto-detected from common names such as `cell_type`, `clusters`, `cluster`, `celltype`, etc.).

Place data files in the project root `data/` directory:

```
data/
├── MouseBrain.h5ad
├── Pancreas.h5ad
└── ...
```

---

## Quick Start

### One-click MouseBrain example

```bash
bash run_mousebrain.sh
```

This runs the full pipeline -- preprocessing, training (10 epochs), prediction, evaluation, and figure generation -- with seed 42 on `cuda:0`. Results are saved to `results/mousebrain/`.

### Run Pancreas

```bash
bash scripts/run_pancreas.sh
```

---

## Training and Evaluation

### Command-line interface

```bash
python src/train.py [OPTIONS]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dataset` | str | `Pancreas` | Dataset name. One of: `DentateGyrus`, `Pancreas`, `MouseBrain`, `endocrinogenesis_day15`, `Hindbrain_GABA_Glio`, `erythroid_lineage`, `organoids`, `retina`, `reprogramming`. |
| `--data_path` | str | `./data/` | Path to the data directory or a specific `.h5ad` file. |
| `--out_dir` | str | `./results/<dataset>` | Output directory for metrics, figures, and checkpoints. |
| `--seed` | int | random | Random seed for reproducibility. If not set, a random seed is sampled. |
| `--device` | str | `cuda:0` | Compute device (`cuda:0`, `cuda:1`, `cpu`, etc.). Falls back to CPU if CUDA is unavailable. |
| `--draw` | flag | off | Generate figures (velocity stream plot, spliced/velocity distributions, loss curves, PAGA, latent UMAP). |
| `--load_model_path` | str | None | Path to a saved `.pth` checkpoint. If provided, training is skipped and the model is loaded directly for prediction. |
| `--notpreprocess` | flag | off | Skip online preprocessing and read from `data/preprocessed/` instead. By default, the scVelo preprocessing pipeline runs on the raw `.h5ad`. |

### Examples

```bash
# MouseBrain with seed 42, generate plots
python src/train.py --dataset MouseBrain --data_path ./data --seed 42 --draw

# Pancreas on a specific GPU
python src/train.py --dataset Pancreas --device cuda:1 --seed 0

# Load a pre-trained model for inference only
python src/train.py --dataset MouseBrain --load_model_path ./results/mousebrain/checkpoint/final.pth --draw

# Use a custom .h5ad file
python src/train.py --data_path ./data/MyCustomData.h5ad --draw
```

### Default Hyperparameters

These defaults are defined in `src/model/config.py` and can be referenced in `configs/default.yaml`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `n_top_genes` | 2000 | Number of highly variable genes after filtering |
| `n_neighbors` | 20 | kNN graph neighborhood size |
| `gene_dim` | 8 | Per-gene latent dimensionality |
| `codebook_size` | 32 | Number of VQ codewords per codebook |
| `hidden_state` | (256, 512, 512, 256) | Encoder/decoder hidden layer sizes |
| `num_epochs` | 10 | Training epochs |
| `batch_size` | 128 | Mini-batch size |
| `learning_rate` | 1e-3 | Adam learning rate (codebook LR = 5x) |
| `loss_ode` | 20 | ODE residual loss weight |
| `loss_s` | 2.5 | Spliced reconstruction loss weight |
| `loss_u` | 7.5 | Unspliced reconstruction loss weight |
| `loss_smooth` | 300 | Velocity smoothness loss weight |
| `loss_align` | 300 | Velocity alignment loss weight |

---

## Output Description

After training, the output directory (`--out_dir`, default `./results/<dataset>/`) contains:

```
results/<dataset>/
├── metrics.json              # Quantitative evaluation metrics
├── figures/                  # Generated plots (if --draw is set)
│   ├── velocity_stream.png   #   Velocity stream plot on UMAP
│   ├── s_v.png               #   Spliced vs. predicted distribution & velocity distribution
│   ├── loss_curve.png        #   Per-component training loss curves
│   ├── PAGA_latent.png       #   PAGA graph on latent UMAP
│   └── latent.png            #   Latent space visualization colored by cluster
└── checkpoint/
    └── final.pth             #   Model parameters (state_dict)
```

### metrics.json

The metrics file records the following evaluation scores:

| Metric | Description |
|--------|-------------|
| `velocity_confidence_mean` | Mean velocity confidence across all cells (scVelo built-in). |
| `velocity_coherence_mean` | Mean cosine similarity of each cell's velocity with its kNN neighbors' velocities. |
| `ICCoh_mean` | Intra-Cluster Coherence: weighted average of pairwise velocity cosine similarity within each cluster. |
| `CBDir_mean` | Cross-Boundary Directional consistency: average cosine similarity between a cell's velocity and the direction toward neighboring cells of the expected downstream cluster. Only computed when ground-truth transition edges are available. |

---

## Reproducibility

- **Seed control.** Pass `--seed <int>` to fix all random number generators (Python, NumPy, PyTorch CPU/CUDA, cuDNN). When a seed is set, `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` are enforced.
- **Expected variability.** Even with a fixed seed, minor floating-point non-determinism across GPU architectures may cause small metric fluctuations (typically < 0.01 in coherence/CBDir scores).
- **Reference configuration.** The YAML files in `configs/` (e.g., `mousebrain.yaml`, `pancreas.yaml`) record the exact hyperparameters used for the results reported in the paper.

---

## Citation

If you use GFG in your research, please cite:

```bibtex
@article{gfg2025,
  title     = {GFG: Gene Flow Graph for RNA Velocity Estimation},
  author    = {TODO},
  journal   = {TODO},
  year      = {2025},
}
```

---

## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).

---

## Pre-Publish Checklist

- [ ] Remove any hardcoded absolute paths (all current paths are relative).
- [ ] Verify all 9 dataset `.h5ad` files can be loaded and preprocessed without error.
- [ ] Run end-to-end training on at least MouseBrain and Pancreas; confirm metrics match expected ranges.
- [ ] Ensure `requirements.txt` pins versions that reproduce results on the target environment.
- [ ] Fill in the BibTeX citation with final publication details.
- [ ] Choose and attach a LICENSE file.
- [ ] Add example notebooks or scripts to `examples/` if desired.
- [ ] Clear any cached files (`__pycache__/`, `.pyc`, `*.npy`, `*.pkl`) before release.
- [ ] Confirm `.gitignore` excludes data files (`data/*.h5ad`), results, and caches.
- [ ] Tag a release version (e.g., `v1.0.0`) matching `setup.py`.
