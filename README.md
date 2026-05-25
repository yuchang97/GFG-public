# GFG: Geometric Flow Grounding

Official implementation of **"Geometric Flow Grounding: A Unified Manifold Decoupling Framework for Dynamics Discovery and Verification"**.

GFG decouples cell state and velocity into disentangled latent spaces via dual-branch encoders with soft vector quantization, computes observation-space velocities through a Neural Tangent Probability Layer (NTPL), and enforces RNA splicing kinetics via an ODE minimum residual constraint.

## Installation

```bash
conda create -n gfg python=3.9 -y
conda activate gfg
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

## Quick Start

Place your `.h5ad` file in `data/`, then:

```bash
# MouseBrain (one-click)
bash run_mousebrain.sh

# Or manually
python3 src/train.py --dataset MouseBrain --data_path ./data --seed 0 --draw
```

## Usage

```bash
python3 src/train.py [OPTIONS]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `Pancreas` | Dataset name (`MouseBrain`, `Pancreas`, `DentateGyrus`, etc.) |
| `--data_path` | `./data/` | Path to data directory or `.h5ad` file |
| `--out_dir` | `./results/<dataset>` | Output directory |
| `--seed` | random | Random seed |
| `--device` | `cuda:0` | Compute device |
| `--draw` | off | Generate figures |
| `--load_model_path` | None | Load checkpoint, skip training |
| `--skip_preprocess` | off | Skip preprocessing for pre-processed data |

## Code Structure

```
src/
├── train.py              # Entry point
├── preprocessing.py      # Data loading & scVelo pipeline
├── model/
│   ├── model.py          # VeloModel (training loop, prediction)
│   ├── encoder.py        # MLP + Transformer encoder
│   ├── decoder.py        # State decoder, NTPL, ODE constraint
│   ├── codebook.py       # Soft Vector Quantizer
│   ├── config.py         # Hyperparameters
│   └── dataset.py        # PyTorch Dataset
├── tool/
│   ├── loss.py           # Loss functions
│   ├── evaluate.py       # Metrics (Coherence, ICCoh, CBDir)
│   ├── utils.py          # Utilities
│   └── plot.py           # Visualization
└── const/
    └── cluster_edges.py  # Ground-truth transition edges
```

## Output

Results are saved to `results/<dataset>/`:
- `metrics.json` -- Velocity Confidence, Coherence, ICCoh, CBDir
- `checkpoint/final.pth` -- Model weights
- `figures/` -- Velocity stream, loss curves, PAGA, latent space (with `--draw`)

## Supported Datasets

MouseBrain, Pancreas, DentateGyrus, endocrinogenesis_day15, Hindbrain_GABA_Glio, erythroid_lineage, organoids, retina, reprogramming.

Each `.h5ad` must contain `spliced` and `unspliced` layers and a cluster annotation column.

## Citation

```bibtex
@inproceedings{gfg2026icml,
  title     = {Geometric Flow Grounding: A Unified Manifold Decoupling Framework for Dynamics Discovery and Verification},
  author    = {TODO},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
}
```

## License

[MIT License](https://opensource.org/licenses/MIT)
