"""Step 1c: compute the GFG kinetic feature F_kin from second-order deltas.

Paper Case 3, Eq. (54):

    F = (Delta_pred - Delta_obs)^2 / (Delta_obs^2 + eta)

where Delta_pred / Delta_obs are the *second-order* temporal differences produced by
compute_second_order.py (i.e. delta2_pred / delta2_obs). The feature isolates the
high-order discrepancy between the manifold-predicted motion (via the VAE-decoder JVP)
and the observed motion, normalized by the observed acceleration energy.

The scanner is recursive and mirrors the input directory tree, so the standard
detection layout is preserved:

    <pred_root>/<label>/<gen>/<mode>/<id>.npy   ->   <out_root>/<label>/<gen>/<mode>/<id>.npy

Run (from the repo root GFG-VideoDetection/):
    python feature_extraction/compute_kinetic_feature.py \
        --pred-root ./data/delta2_pred \
        --obs-root  ./data/delta2_obs \
        --out-root  ./data/kinetic_feature
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

SAVE_DTYPE = "float32"          # "float16" | "float32"
EPS = 1e-8                      # eta in Eq. (54)
INDEX_CSV_NAME = "index.csv"


@dataclass
class Result:
    video: str
    rel_path: str
    out_path: Optional[str]
    t_len: int
    status: str
    error: str = ""


def compute_one(*, pred_path: str, obs_path: str, out_path: str,
                save_dtype: str, overwrite: bool) -> tuple[int, str]:
    if (not overwrite) and os.path.exists(out_path):
        try:
            arr = np.load(out_path, mmap_mode="r")
            return int(arr.shape[0]), "skipped_exists"
        except Exception:
            pass  # corrupt -> recompute

    pred = np.load(pred_path)
    obs = np.load(obs_path)
    if pred.shape != obs.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs obs {obs.shape}")
    if pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError(f"Expected (T,3,H,W), got {pred.shape}")

    pred_t = torch.from_numpy(pred).float()
    obs_t = torch.from_numpy(obs).float()

    # Eq. (54): F = (pred - obs)^2 / (obs^2 + eta)
    num = (pred_t - obs_t) ** 2
    den = (obs_t ** 2) + EPS
    out = (num / den).numpy()

    if save_dtype == "float16":
        out = out.astype(np.float16, copy=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, out)
    return int(out.shape[0]), "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GFG kinetic feature F_kin (Eq. 54).")
    parser.add_argument("--pred-root", type=Path, required=True,
                        help="second-order predicted deltas root (delta2_pred)")
    parser.add_argument("--obs-root", type=Path, required=True,
                        help="second-order observed deltas root (delta2_obs)")
    parser.add_argument("--out-root", type=Path, required=True,
                        help="output root for the kinetic feature")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    pred_root, obs_root, out_root = args.pred_root, args.obs_root, args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {pred_root} recursively...")
    pred_files = sorted(pred_root.rglob("*.npy"))
    print(f"Found {len(pred_files)} files.")

    results: list[Result] = []
    for pred_path_obj in tqdm(pred_files, desc="kinetic feature", unit="vid"):
        rel = pred_path_obj.relative_to(pred_root)
        obs_path_obj = obs_root / rel
        out_path_obj = out_root / rel

        if not obs_path_obj.exists():
            results.append(Result(pred_path_obj.name, str(rel), None, 0,
                                   "missing_obs", "obs file not found"))
            continue
        try:
            t_len, status = compute_one(
                pred_path=str(pred_path_obj), obs_path=str(obs_path_obj),
                out_path=str(out_path_obj), save_dtype=SAVE_DTYPE,
                overwrite=args.overwrite,
            )
            results.append(Result(pred_path_obj.name, str(rel), str(out_path_obj), t_len, status))
        except Exception as e:
            results.append(Result(pred_path_obj.name, str(rel), None, 0, "failed", str(e)))

    index_path = out_root / INDEX_CSV_NAME
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "rel_path", "out_path", "t_len", "status", "error"])
        w.writeheader()
        for r in results:
            w.writerow({"video": r.video, "rel_path": r.rel_path, "out_path": r.out_path or "",
                        "t_len": r.t_len, "status": r.status, "error": r.error})

    ok = sum(1 for r in results if r.status == "ok")
    skipped = sum(1 for r in results if r.status.startswith("skipped"))
    failed = len(results) - ok - skipped
    print(f"\nDone. ok={ok}, skipped={skipped}, failed={failed}")
    print(f"Index: {index_path}")
    print(f"Output: {out_root}")


if __name__ == "__main__":
    main()
