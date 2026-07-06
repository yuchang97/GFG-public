"""Evaluation stage (module): merge the NSG-VD and GFG-kinetic npz scores and report
per-generator detection metrics for each variant.

This is imported by run_pipeline.py; it has no CLI of its own. The public entry point is
`run_evaluation(cfg, ...)`.

Design:
  1. Cross-stream join by video_id, so each fused score pairs the two streams' scores
     for the same video.
  2. Per-stream z-score standardization (the two MMD scores live on different scales).
     The mean/std are estimated on the real reference set only, avoiding leakage.
  3. Reported variants: NSG-VD, GFG (kinetic), and GFG+NSG-VD equal-weight fusion
     (alpha=0.5), the paper's headline fusion. All fake generators are evaluated at a
     fixed decision threshold tau=1.0 (Recall/Accuracy/F1/AUROC).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score,
)
from tabulate import tabulate


# Variant keys used throughout (internal key -> display label).
VARIANTS = ["NSG", "GFG", "Equal"]
VARIANT_LABEL = {"NSG": "NSG-VD", "GFG": "GFG (Ours)", "Equal": "GFG + NSG-VD (α=0.5)"}


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {
        "video_ids": np.asarray(z["video_ids"], dtype=str),
        "scores": np.asarray(z["scores"], dtype=np.float32),
        "label": str(z["label"]),
        "generator": str(z["generator"]),
    }


def _join_two(
    nsg: Dict[str, np.ndarray],
    kin: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect by video_id; return (ids, nsg_scores, kinetic_scores)."""
    n_map = dict(zip(nsg["video_ids"], nsg["scores"]))
    k_map = dict(zip(kin["video_ids"], kin["scores"]))
    common = sorted(set(n_map.keys()) & set(k_map.keys()))
    ids = np.asarray(common)
    n_arr = np.asarray([n_map[i] for i in common], dtype=np.float32)
    k_arr = np.asarray([k_map[i] for i in common], dtype=np.float32)
    return ids, n_arr, k_arr


def _zscore(x: np.ndarray, ref_mean: float, ref_std: float) -> np.ndarray:
    return (x - ref_mean) / (ref_std + 1e-12)


def _auc(real_scores: np.ndarray, fake_scores: np.ndarray) -> float:
    if len(real_scores) == 0 or len(fake_scores) == 0:
        return float("nan")
    y = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    s = np.concatenate([real_scores, fake_scores])
    s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def _metrics_at_threshold(real_scores: np.ndarray, fake_scores: np.ndarray, thr: float) -> Dict[str, float]:
    """AUC / ACC / Precision / Recall / F1 at a given threshold (score > thr => fake)."""
    y = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    s = np.concatenate([real_scores, fake_scores])
    s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    pred = (s > thr).astype(int)
    return {
        "AUC": _auc(real_scores, fake_scores),
        "ACC": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
    }


def run_evaluation(cfg: dict) -> Path:
    """Fuse the two streams' scores and report metrics. Returns the output directory."""
    nsg_dir = Path(cfg["nsg_scores_dir"])
    # kinetic stream = GFG feature (accept legacy "score2_*" keys for compatibility)
    kin_dir = Path(cfg.get("kinetic_scores_dir", cfg.get("score2_scores_dir")))
    nsg_tag = cfg.get("nsg_tag", "nsg")
    kin_tag = cfg.get("kinetic_tag", cfg.get("score2_tag", "gfg"))
    real_gen = cfg["real_generator"]                # e.g. "MSR-VTT"
    fake_gens = cfg["fake_generators"]              # list; all evaluated
    out_dir = Path(cfg.get("output_dir", "fusion/results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. load & join real ----
    nsg_real = _load_npz(nsg_dir / f"{nsg_tag}_{real_gen}.npz")
    kin_real = _load_npz(kin_dir / f"{kin_tag}_{real_gen}.npz")
    real_ids, n_real, k_real = _join_two(nsg_real, kin_real)
    print(f"📊 real/{real_gen}: NSG={len(nsg_real['scores'])} | GFG={len(kin_real['scores'])} | join={len(real_ids)}")

    # ---- 2. z-score mean/std from the real REFERENCE set (no leakage) ----
    nsg_ref_path = nsg_dir / f"{nsg_tag}_{real_gen}_ref.npz"
    kin_ref_path = kin_dir / f"{kin_tag}_{real_gen}_ref.npz"
    if nsg_ref_path.exists() and kin_ref_path.exists():
        _, n_ref, k_ref = _join_two(_load_npz(nsg_ref_path), _load_npz(kin_ref_path))
        n_mu, n_sd = float(n_ref.mean()), float(n_ref.std())
        k_mu, k_sd = float(k_ref.mean()), float(k_ref.std())
        print(f"   ✅ μ/σ from REF ({len(n_ref)} samples)")
    else:
        print(f"   ⚠️ ref npz not found, falling back to eval real for μ/σ (less rigorous)")
        n_mu, n_sd = float(n_real.mean()), float(n_real.std())
        k_mu, k_sd = float(k_real.mean()), float(k_real.std())
    print(f"   NSG: mean={n_mu:.6e}  std={n_sd:.6e}")
    print(f"   GFG: mean={k_mu:.6e}  std={k_sd:.6e}")

    n_real_z = _zscore(n_real, n_mu, n_sd)
    k_real_z = _zscore(k_real, k_mu, k_sd)

    # ---- 3. load fake ----
    fake_data: Dict[str, Dict[str, np.ndarray]] = {}
    for gen in fake_gens:
        nf = _load_npz(nsg_dir / f"{nsg_tag}_{gen}.npz")
        kf = _load_npz(kin_dir / f"{kin_tag}_{gen}.npz")
        ids, n_arr, k_arr = _join_two(nf, kf)
        fake_data[gen] = {
            "ids": ids,
            "n": n_arr, "k": k_arr,
            "n_z": _zscore(n_arr, n_mu, n_sd), "k_z": _zscore(k_arr, k_mu, k_sd),
        }
        print(f"📊 fake/{gen}: NSG={len(nf['scores'])} | GFG={len(kf['scores'])} | join={len(ids)}")

    eval_gens = list(fake_gens)

    def variant_pair(real_n, real_k, real_nz, real_kz, fake_n, fake_k, fake_nz, fake_kz):
        # Single streams use raw scores (natural scale); Equal uses z-scored average.
        return {
            "NSG":   (real_n, fake_n),
            "GFG":   (real_k, fake_k),
            "Equal": (0.5 * real_nz + 0.5 * real_kz, 0.5 * fake_nz + 0.5 * fake_kz),
        }

    # ---- 4. metrics at fixed threshold tau=1.0 (NSG-VD decision rule) ----
    metric_names = ["AUC", "ACC", "Precision", "Recall", "F1"]
    metrics: Dict[str, Dict[str, Dict[str, float]]] = {}   # gen -> variant -> metrics
    for gen in eval_gens:
        d = fake_data[gen]
        pairs = variant_pair(n_real, k_real, n_real_z, k_real_z,
                             d["n"], d["k"], d["n_z"], d["k_z"])
        metrics[gen] = {v: _metrics_at_threshold(r, f, 1.0) for v, (r, f) in pairs.items()}

    def variant_avg(v: str) -> Dict[str, float]:
        return {k: float(np.nanmean([metrics[g][v][k] for g in eval_gens])) for k in metric_names}

    # ---- 5. print: one clean table per variant ----
    for v in VARIANTS:
        rows = [[g] + [metrics[g][v][k] for k in metric_names] for g in eval_gens]
        rows.append(["AVG"] + [variant_avg(v)[k] for k in metric_names])
        print(f"\n### {VARIANT_LABEL[v]}")
        print(tabulate(rows, headers=["Generator"] + metric_names,
                       tablefmt="github", floatfmt=".4f"))

    # ---- 6. dump ----
    summary = {"real_generator": real_gen, "fusion": "equal_weight_alpha_0.5", "threshold": 1.0}
    summary["per_generator"] = {g: {v: metrics[g][v] for v in VARIANTS} for g in eval_gens}
    summary["AVG"] = {v: variant_avg(v) for v in VARIANTS}

    metrics_csv = out_dir / "fusion_metrics_full.csv"
    with metrics_csv.open("w") as f:
        f.write("variant,generator," + ",".join(metric_names) + "\n")
        for v in VARIANTS:
            for gen in eval_gens:
                m = metrics[gen][v]
                f.write(f"{v},{gen}," + ",".join(f"{m[k]:.6f}" for k in metric_names) + "\n")
            avg = variant_avg(v)
            f.write(f"{v},AVG," + ",".join(f"{avg[k]:.6f}" for k in metric_names) + "\n")

    summary_path = out_dir / "fusion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\nsaved {metrics_csv}")
    print(f"saved {summary_path}")
    return out_dir
