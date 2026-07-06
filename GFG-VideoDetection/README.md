# GFG — AI-Generated Video Detection (Case 3)

Case 3 (AI-generated video detection) of **Geometric Flow Grounding (GFG)**
(Yu, Luo et al., ICML 2026 · full code: https://github.com/yuchang97/GFG-public).

Real videos evolve along the tangent bundle of a pretrained generative manifold;
synthetic videos drift off it. GFG turns the **tangent projection residual** (via the
JVP of a Stable Diffusion v1.5 VAE decoder) into a **kinetic feature** `F_kin`, scores
it with a deep-MMD discriminator, and **fuses it (equal weight, α=0.5) with the NSG-VD
velocity stream**.

## Result (GenVideo test, 10 generators)

| Method | Recall | Acc | F1 | AUROC |
|---|---|---|---|---|
| NSG-VD | 88.0 | 91.5 | **90.9** | 96.1 |
| GFG (Ours) | 73.6 | 88.2 | 81.5 | 93.4 |
| **GFG + NSG-VD** | **93.2** | **92.2** | 88.9 | **96.3** |

Reproduced numbers: [`results/`](results/).

## Pipeline

```
                            ┌─ GFG kinetic stream (this repo, Steps 1–2) ─┐
frames ─(SD JVP)→ delta_pred/obs ─(2nd diff)→ delta2 ─(Eq.54)→ F_kin ─(dMMD)→ ckpt ┐
                                                                                   ├─ fuse
NSG-VD velocity features + official ckpt (external, Step 3) ───────────────────────┘  (Step 4)
```
Both streams must cover the same videos (`<id>` is the fusion join key).
Real = MSR-VTT; fake = GenVideo generators.

## Install

```bash
conda create -n gfg python=3.10 -y && conda activate gfg
pip install -r requirements.txt
```

## Layout

```
feature_extraction/   Step 1: F_kin  (sd_detector, extract_first_order,
                                       compute_second_order, compute_kinetic_feature)
train_mmd/            Step 2: train the kinetic deep-MMD discriminator
fusion/               Step 4: run_pipeline.py (scoring.py + evaluation.py) + configs/pipeline.yaml
models/  utils/       shared: deep-MMD kernel + Swin discriminator
checkpoints/          gfg_kinetic_mmd.pth (ours) + nsg_vd_pika.pth (official NSG-VD)
results/              reference numbers
data/                 user-provided features (git-ignored)
```

---

## Data preparation

All data lives under `data/` (git-ignored). Following NSG-VD: **train** = Kinetics-400
(real) + Pika (fake); **val/test** = MSR-VTT (real) + unseen generators (zero-shot).

Download GenVideo (`cccnju/Gen-Video`) and extract frames into:
```
data/video_frames/<label>/<gen>/<mode>/<video_id>/frame_00.jpg ...
    label ∈ {real, fake}   mode ∈ {train, val, test}
```

> **Already have extracted features?** Skip Steps 1 & 3 and just symlink them in
> (no config edits needed), then jump to Step 4:
> ```bash
> mkdir -p data
> ln -s /abs/path/to/kinetic_feature  data/kinetic_feature   # F_kin
> ln -s /abs/path/to/nsg_velocity     data/nsg_velocity      # NSG velocity
> ```

---

## Step 1 — GFG kinetic feature `F_kin`

Needs Stable Diffusion v1.5 (diffusers format) at `./checkpoint/stable-diffusion-v1-5`:
```bash
huggingface-cli download runwayml/stable-diffusion-v1-5 \
  --local-dir ./checkpoint/stable-diffusion-v1-5
```

Run the whole chain (1a → 1b → 1c) with one command:
```bash
bash feature_extraction/run_step1.sh          # → data/kinetic_feature/<label>/<gen>/<mode>/<id>.npy
```
<details><summary>The three sub-steps it runs</summary>

```bash
# 1a. frames → first-order deltas (SD v1.5 tangent projection, VAE-decoder JVP)
python feature_extraction/extract_first_order.py ./data/video_frames ./data \
  --model ./checkpoint/stable-diffusion-v1-5 --gpus 0,1,2,3 --frames 8
#    → data/delta_pred/... , data/delta_obs/...   (T-1,3,224,224)

# 1b. first-order → second-order deltas
python feature_extraction/compute_second_order.py --src-root ./data/delta_pred --dst-root ./data/delta2_pred
python feature_extraction/compute_second_order.py --src-root ./data/delta_obs  --dst-root ./data/delta2_obs

# 1c. second-order → kinetic feature, F = (Δpred−Δobs)²/(Δobs²+η)  (Eq. 54)
python feature_extraction/compute_kinetic_feature.py \
  --pred-root ./data/delta2_pred --obs-root ./data/delta2_obs --out-root ./data/kinetic_feature
```
</details>

## Step 2 — Train the kinetic discriminator

```bash
nohup torchrun --standalone --nproc_per_node=1 \
  train_mmd/train_mmd.py --config train_mmd/configs/kinetic_mmd.yaml \
  > train_mmd/train_mmd.log 2>&1 &
```
Long-tailed `F_kin` uses `sign·log1p` + median/MAD robust normalization
(`norm_mode: log_robust`). Output → `train_mmd/checkpoints/best.pth`.
**Skippable** — a trained copy ships at `checkpoints/gfg_kinetic_mmd.pth`.

## Step 3 — NSG-VD velocity stream (external)

The velocity features and discriminator come from the upstream **NSG-VD** repo
(Zhang et al., 2025); this repo does not extract them.
1. Extract NSG velocity features with the upstream repo and place/symlink them at:
   ```
   data/nsg_velocity/<label>/<gen>/<mode>/input/nsg_<id>.npy    # (8,3,224,224)
   ```
   `<id>` must match the kinetic stream (same videos).
2. Weights: the official checkpoint ships at `checkpoints/nsg_vd_pika.pth` — use it
   directly, or retrain upstream and update `nsg.ckpt_path` in `pipeline.yaml`.

> NSG preprocessing (preset in `pipeline.yaml`): first/last frames ×100, no L2 norm.

## Step 4 — Score both streams + fuse

```bash
python fusion/run_pipeline.py --config fusion/configs/pipeline.yaml
```
Scores the NSG-VD and GFG streams, joins by `video_id`, z-scores each (μ/σ from the
real reference set), equal-weight fuses, and writes `fusion/results_test/`.
Partial runs: `--only-scoring` (scores only) / `--skip-scoring` (reuse npz, fuse only).

**Which kinetic checkpoint Step 4 uses** — the one field that changes,
`kinetic.ckpt_path` in `fusion/configs/pipeline.yaml`:

| Case | `kinetic.ckpt_path` |
|---|---|
| Use shipped ckpt (default, no training) | `./checkpoints/gfg_kinetic_mmd.pth` |
| Use your Step-2 output | `./train_mmd/checkpoints/best.pth` |

`nsg.ckpt_path` never changes (official NSG-VD weight).

Paper-style table (optional):
```bash
python fusion/format_table.py \
  --input fusion/results_test/fusion_metrics_full.csv \
  --output fusion/results_test/fusion_table_tau1.csv
```

## Outputs

| Path | Step | Contents |
|---|---|---|
| `data/kinetic_feature/` | 1 | GFG kinetic feature `F_kin` |
| `train_mmd/checkpoints/best.pth` | 2 | trained kinetic discriminator |
| `data/nsg_velocity/` | 3 | NSG-VD velocity features (external) |
| `fusion/scores_test/*.npz` | 4 | per-video MMD scores (both streams) |
| `fusion/results_test/` | 4 | fused metrics + per-generator tables |

---

## Citation

```bibtex
@inproceedings{yu2026gfg,
  title     = {Geometric Flow Grounding: A Unified Manifold Decoupling Framework
               for Dynamics Discovery and Verification},
  author    = {Yu, Chang and Luo, Yuxuan and Du, Yixuan and Zhou, Yuqing and Li, Siyuan
               and Zhou, Jingbo and Jiang, Jiawei and Lei, Zhen and Li, Stan Z.},
  booktitle = {ICML},
  year      = {2026}
}
```

Acknowledgements: NSG-VD (Zhang et al., 2025; velocity stream + official weight, not
redistributed here), GenVideo (`cccnju/Gen-Video`), Stable Diffusion v1.5.
