"""DDP multi-GPU training of the deep-MMD discriminator on the GFG kinetic feature.

This trains the kinetic stream of paper Case 3 (AI-generated video detection). The
input is the GFG kinetic feature F_kin (tangent-projection residual, Step 1 output).

Key design:
  1. Normalization: replace global L2 with sign*log1p + robust (median/MAD) standardize.
     F_kin spans ~9 orders of magnitude and its L2 norm is dominated by a few huge
     pixels; log1p compresses the dynamic range and MAD rescales it, so the long tail
     no longer flattens the discriminative signal (`norm_mode: log_robust`).
  2. Cosine LR schedule.
  3. Defaults: AdamW, lr 2e-4, sigma 50 (features are ~O(1) after normalization).

Data layout: <data_root>/<label>/<gen>/<mode>/<id>.npy
  with label in {real, fake}, mode in {train, val, test}.

Run (from the repo root GFG-VideoDetection/):
  nohup torchrun --standalone --nproc_per_node=2 train_mmd/train_mmd.py \
    --config train_mmd/configs/kinetic_mmd.yaml \
    > train_mmd/train_mmd.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tabulate import tabulate
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.deep_mmd import deep_MMD
from models.tall import SingleSwinBlockDiscriminator
from utils.mmd_utils import MMD_batch2


def _npy_sort_key(p):
    stem = Path(p).stem
    m = re.search(r'(\d+)', stem)
    return int(m.group(1)) if m else stem


# ------------------------------ DDP ------------------------------

def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()

def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0

def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1

def is_rank0() -> bool:
    return get_rank() == 0

def ddp_print(msg: str) -> None:
    if is_rank0():
        print(msg)

def setup_distributed() -> Tuple[torch.device, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if world_size > 1:
        backend = "nccl" if (use_cuda and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")

    return device, local_rank


# ------------------------------ Per-sample normalization ------------------------------

def _robust_standardize(x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
    flat = x.flatten()
    med = flat.median()
    mad = (flat - med).abs().median() + 1e-6
    out = (x - med) / (1.4826 * mad)
    if clip is not None and clip > 0:
        out = out.clamp(-clip, clip)
    return out


def _normalize(x: torch.Tensor, cfg_pre: dict) -> torch.Tensor:
    """Kinetic-feature normalization; defaults to log_robust."""
    mode = cfg_pre.get("norm_mode", "log_robust")
    if mode == "none":
        return x
    if mode == "log_robust":
        x = torch.sign(x) * torch.log1p(x.abs())
        clip = float(cfg_pre.get("clip", 5.0))
        return _robust_standardize(x, clip=clip)
    if mode == "robust":
        clip = float(cfg_pre.get("clip", 5.0))
        return _robust_standardize(x, clip=clip)
    if mode == "l2":
        flat = x.flatten()
        return x / (flat.norm(p=2) + 1e-12)
    raise ValueError(f"Unknown norm_mode: {mode}")


# ------------------------------ Data utils ------------------------------

def _safe_load_npy(path: str) -> Optional[torch.Tensor]:
    try:
        arr = np.load(path).astype(np.float32)
        return torch.from_numpy(arr)
    except Exception as e:
        if is_rank0():
            print(f"❌ Error loading {path}: {e}")
        return None


def _align_t(tensor: torch.Tensor, t_target: int) -> torch.Tensor:
    t = tensor.shape[0]
    if t == 0:
        return torch.zeros((t_target, *tensor.shape[1:]))
    if t > t_target:
        return tensor[:t_target]
    if t < t_target:
        pad = torch.zeros((t_target - t, *tensor.shape[1:]))
        return torch.cat([tensor, pad], dim=0)
    return tensor


def load_and_process_npy(path: str, cfg_pre: dict) -> torch.Tensor:
    t_target = int(cfg_pre.get("t_len", 6))
    in_chans = int(cfg_pre.get("in_chans", 3))
    filter_frames = bool(cfg_pre.get("filter_frames", False))

    tensor = _safe_load_npy(path)
    if tensor is None:
        return torch.zeros((t_target, in_chans, 224, 224))

    first_last_scale = float(cfg_pre.get("first_last_scale", 1.0))
    if tensor.shape[0] >= 2 and not filter_frames and first_last_scale != 1.0:
        tensor[0]  = tensor[0]  * first_last_scale
        tensor[-1] = tensor[-1] * first_last_scale

    tensor = _align_t(tensor, t_target)

    target_res = cfg_pre.get("resolution")
    if target_res is not None and tensor.ndim == 4:
        h, w = tensor.shape[-2], tensor.shape[-1]
        th, tw = tuple(target_res)
        if (h, w) != (th, tw):
            tensor = F.interpolate(tensor, size=(th, tw), mode="bilinear", align_corners=False)

    tensor = _normalize(tensor, cfg_pre)
    return tensor


def scan_dir(
    data_root: Path,
    generators: Dict[str, List[str]],
    mode: str = "train",
    slice_range: Optional[Tuple[int, int]] = None,
    real_start_idx: int = 0,
    subdir: str = "",
    glob_pattern: str = "*.npy",
) -> Tuple[List[str], List[str]]:
    real_paths: List[str] = []
    fake_paths: List[str] = []

    for label in ["real", "fake"]:
        for gen_name in generators.get(label, []):
            search_dir = data_root / label / gen_name / mode
            if subdir:
                search_dir = search_dir / subdir
            if not search_dir.exists():
                ddp_print(f"⚠️ Directory not found: {search_dir}")
                continue
            files = sorted(search_dir.glob(glob_pattern), key=_npy_sort_key)
            paths = [str(p) for p in files]
            if slice_range:
                paths = paths[slice_range[0]:slice_range[1]]
            elif label == "real" and real_start_idx > 0:
                paths = paths[real_start_idx:]
            (real_paths if label == "real" else fake_paths).extend(paths)
            ddp_print(f"   📂 {label}/{gen_name}/{mode}: {len(paths)} files")

    return real_paths, fake_paths


def scan_validation_groups(
    data_root: Path,
    generators: Dict[str, List[str]],
    mode: str = "val",
    max_per_group: Optional[int] = None,
    subdir: str = "",
    glob_pattern: str = "*.npy",
) -> Tuple[List[str], Dict[str, List[str]]]:
    real_val_paths: List[str] = []
    fake_groups: Dict[str, List[str]] = defaultdict(list)

    for label in ["real", "fake"]:
        for gen_name in generators.get(label, []):
            search_dir = data_root / label / gen_name / mode
            if subdir:
                search_dir = search_dir / subdir
            if not search_dir.exists():
                continue
            files = sorted(search_dir.glob(glob_pattern), key=_npy_sort_key)
            paths = [str(p) for p in files]
            if max_per_group is not None and len(paths) > max_per_group:
                paths = paths[:max_per_group]
            if label == "real":
                real_val_paths.extend(paths)
            else:
                fake_groups[gen_name] = paths
            ddp_print(f"   📂 {label}/{gen_name}/{mode}: {len(paths)} files")

    return real_val_paths, dict(fake_groups)


class NpyDataset(Dataset):
    def __init__(self, file_paths: List[str], cfg_pre: dict):
        self.file_paths = list(file_paths)
        self.cfg_pre = cfg_pre

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return load_and_process_npy(self.file_paths[idx], self.cfg_pre)


def compute_val_scores(
    loader: DataLoader,
    model: deep_MMD,
    ref_features: torch.Tensor,
    ref_data: torch.Tensor,
    kernel_params: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    is_smooth: bool = True,
) -> np.ndarray:
    scores: List[float] = []
    sig, sig0, ep = kernel_params

    with torch.no_grad():
        for feat_batch in loader:
            feat_batch = feat_batch.to(device)
            _, feat_mapped = model.net(feat_batch, out_feature=True)

            for i in range(feat_batch.shape[0]):
                curr_feat = feat_mapped[i : i + 1]
                curr_data = feat_batch[i : i + 1]
                org = torch.cat([ref_data, curr_data], dim=0).view(ref_data.shape[0] + 1, -1)
                mmd_val = MMD_batch2(
                    torch.cat([ref_features, curr_feat]),
                    ref_features.shape[0],
                    org,
                    sigma=sig, sigma0=sig0, epsilon=ep,
                    is_smooth=is_smooth,
                ).item()
                scores.append(mmd_val)
    return np.asarray(scores, dtype=np.float32)


def reduce_scalar_mean(x: float, device: torch.device) -> float:
    if not is_distributed():
        return float(x)
    t = torch.tensor([float(x)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= float(get_world_size())
    return float(t.item())


# ------------------------------ Main ------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_mmd/configs/kinetic_mmd.yaml")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device, local_rank = setup_distributed()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_seed = int(cfg.get("train", {}).get("seed", 42))
    torch.manual_seed(base_seed + get_rank())
    np.random.seed(base_seed + get_rank())

    log_dir = cfg["data"].get("log_dir", "./logs/single_v2")
    writer = SummaryWriter(log_dir) if is_rank0() else None

    data_root = Path(cfg["data"]["data_root"])
    preprocess_cfg = dict(cfg.get("preprocess", {}))
    scan_subdir = cfg["data"].get("subdir", "")
    scan_glob = cfg["data"].get("glob_pattern", "*.npy")

    in_chans = int(cfg["model"].get("in_chans", 3))
    preprocess_cfg["in_chans"] = in_chans

    ddp_print("=" * 60)
    ddp_print(f"📂 Data Root: {data_root}")
    ddp_print(f"🌐 WorldSize={get_world_size()} | LocalRank={local_rank}")
    ddp_print(f"🔧 norm_mode={preprocess_cfg.get('norm_mode','log_robust')} clip={preprocess_cfg.get('clip',5.0)}")
    ddp_print("=" * 60)

    # ============ Train ============
    ddp_print("\n🔍 Loading Training Data...")
    train_cfg = cfg["data"]["train"]
    real_start_idx = int(train_cfg.get("real_start_idx", 0))
    tr_real_p, tr_fake_p = scan_dir(
        data_root,
        {"fake": train_cfg.get("fake", []), "real": train_cfg.get("real", [])},
        mode="train",
        real_start_idx=real_start_idx,
        subdir=scan_subdir,
        glob_pattern=scan_glob,
    )
    ddp_print(f"📊 Train: Real={len(tr_real_p)}, Fake={len(tr_fake_p)}")
    if len(tr_real_p) == 0 or len(tr_fake_p) == 0:
        raise RuntimeError(f"Empty train data: real={len(tr_real_p)} fake={len(tr_fake_p)}")

    real_ds = NpyDataset(tr_real_p, preprocess_cfg)
    fake_ds = NpyDataset(tr_fake_p, preprocess_cfg)

    real_sampler = DistributedSampler(real_ds, shuffle=True, drop_last=True) if is_distributed() else None
    fake_sampler = DistributedSampler(fake_ds, shuffle=True, drop_last=True) if is_distributed() else None

    bs = int(cfg["train"]["batch_size"])

    real_loader = DataLoader(
        real_ds, batch_size=bs, shuffle=(real_sampler is None),
        sampler=real_sampler, drop_last=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0),
    )
    fake_loader = DataLoader(
        fake_ds, batch_size=bs, shuffle=(fake_sampler is None),
        sampler=fake_sampler, drop_last=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0),
    )

    # ============ Model ============
    is_yy_zero = bool(cfg["model"].get("is_yy_zero", False))

    phi = SingleSwinBlockDiscriminator(
        num_features=cfg["model"]["feature_dim"],
        duration=int(preprocess_cfg.get("t_len", 6)),
        in_chans=in_chans,
    ).to(device)

    current_img_size = preprocess_cfg.get("resolution", [224])[0] if preprocess_cfg.get("resolution") else 224
    model = deep_MMD(
        discriminator=phi,
        sigma=cfg["model"]["sigma"],
        sigma0=cfg["model"]["sigma0"],
        epsilon=cfg["model"]["epsilon"],
        img_size=current_img_size,
        is_smooth=cfg["model"].get("is_smooth", True),
        is_yy_zero=is_yy_zero,
    ).to(device)

    if is_distributed():
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    find_unused_parameters=True)

    weight_decay = float(cfg["train"].get("weight_decay", 0.01))
    opt_name = cfg["train"].get("optimizer", "adamw").lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=weight_decay)

    epochs = int(cfg["train"]["epochs"])

    use_amp = bool(cfg["train"].get("amp", False))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ============ Validation/Reference (rank0 only) ============
    ref_data = None
    real_val_p: List[str] = []
    fake_groups: Dict[str, List[str]] = {}

    if is_rank0():
        ddp_print("\n🔍 Loading Reference Set...")
        ref_cfg = cfg["data"].get("ref", {})
        ref_mode = ref_cfg.get("mode", "val")
        ref_load_len = int(ref_cfg.get("load_len", 100))
        ref_slice = ref_cfg.get("slice", [0, ref_load_len])
        ref_real_p, _ = scan_dir(
            data_root,
            {"real": ref_cfg.get("real", []), "fake": []},
            mode=ref_mode,
            slice_range=tuple(ref_slice),
            subdir=scan_subdir,
            glob_pattern=scan_glob,
        )
        ref_real_p = ref_real_p[:ref_load_len]
        ddp_print(f"📊 Reference: {len(ref_real_p)} files")

        if ref_real_p:
            ref_ds = NpyDataset(ref_real_p, preprocess_cfg)
            ref_data = torch.stack([ref_ds[i] for i in range(len(ref_ds))]).to(device)

        ddp_print("\n🔍 Loading Validation Set...")
        val_cfg = cfg["data"].get("val", {})
        val_real_slice = val_cfg.get("real_slice", [100, 200])
        real_val_p, _ = scan_dir(
            data_root,
            {"real": val_cfg.get("real", []), "fake": []},
            mode="val",
            slice_range=tuple(val_real_slice),
            subdir=scan_subdir,
            glob_pattern=scan_glob,
        )
        val_load_len = int(val_cfg.get("load_len", 100))
        _, fake_groups = scan_validation_groups(
            data_root,
            {"fake": val_cfg.get("fake", []), "real": []},
            mode="val",
            max_per_group=val_load_len,
            subdir=scan_subdir,
            glob_pattern=scan_glob,
        )
        ddp_print(f"📊 Validation: Real={len(real_val_p)}, Fake Groups={len(fake_groups)}")

    sched_cfg = cfg["train"].get("scheduler", {})
    sched_name = sched_cfg.get("name", "none").lower()
    if sched_name == "cosine":
        eta_min = float(sched_cfg.get("eta_min", cfg["train"]["lr"] * 0.01))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    else:
        scheduler = None

    best_macro_auc = 0.0
    ckpt_path = cfg["data"]["ckpt_save_path"]
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)) or ".", exist_ok=True)

    for epoch in range(epochs):
        if is_distributed():
            real_sampler.set_epoch(epoch)
            fake_sampler.set_epoch(epoch)

        model.train()
        train_loss_sum = 0.0
        steps = 0

        it = zip(real_loader, fake_loader)
        if is_rank0():
            it = tqdm(it, desc=f"Ep {epoch}", total=min(len(real_loader), len(fake_loader)))

        for real_feat, fake_feat in it:
            real_feat = real_feat.to(device, non_blocking=True)
            fake_feat = fake_feat.to(device, non_blocking=True)
            batch = torch.cat([real_feat, fake_feat], dim=0)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                temp, ep, sig, sig0 = model(batch, input_shape=real_feat.shape[0])

            mmd_value_temp = -1 * (temp[0])
            mmd_std_temp = torch.sqrt(temp[1] + 10 ** (-8))
            loss = torch.div(mmd_value_temp, mmd_std_temp)

            if torch.isnan(loss) or torch.isinf(loss):
                if is_rank0():
                    print(f"❌ Loss nan/inf at ep{epoch} step{steps}: temp[0]={temp[0].item():.4f} temp[1]={temp[1].item():.4f}")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            base = model.module if isinstance(model, DDP) else model
            base.set_info(mmd_value_temp.item(), ep, sig, sig0, loss.item())

            train_loss_sum += float(loss.item())
            steps += 1

        avg_loss = reduce_scalar_mean(train_loss_sum / max(1, steps), device)

        if scheduler is not None:
            scheduler.step()

        if writer is not None:
            writer.add_scalar("Loss/train", avg_loss, epoch)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        if is_rank0() and ref_data is not None and len(real_val_p) > 0:
            model.eval()
            base_model = model.module if isinstance(model, DDP) else model

            with torch.no_grad():
                _, ref_features = base_model.net(ref_data, out_feature=True)
                kernel_params = (base_model.sigma, base_model.sigma0_u, base_model.ep)
                _is_smooth = base_model.is_smooth

                real_val_loader = DataLoader(
                    NpyDataset(real_val_p, preprocess_cfg),
                    batch_size=1, shuffle=False, num_workers=0,
                )
                real_scores = compute_val_scores(
                    real_val_loader, base_model, ref_features, ref_data,
                    kernel_params, device, is_smooth=_is_smooth,
                )

                table_data = []
                auc_list: List[float] = []

                for gen_name, gen_paths in fake_groups.items():
                    val_fake_loader = DataLoader(
                        NpyDataset(gen_paths, preprocess_cfg),
                        batch_size=1, shuffle=False, num_workers=0,
                    )
                    fake_scores = compute_val_scores(
                        val_fake_loader, base_model, ref_features, ref_data,
                        kernel_params, device, is_smooth=_is_smooth,
                    )

                    y_true = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
                    y_scores = np.concatenate([real_scores, fake_scores])
                    y_scores = np.nan_to_num(y_scores, nan=0.0, posinf=1e6, neginf=-1e6)
                    auc = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) >= 2 else 0.5
                    auc_list.append(auc)
                    table_data.append([gen_name, auc])

                current_macro_auc = float(np.mean(auc_list) if auc_list else 0.0)
                table_data.append(["AVERAGE", current_macro_auc])

                lr_now = optimizer.param_groups[0]["lr"]
                print(f"\n✅ Epoch {epoch} | Loss={avg_loss:.4f} | LR={lr_now:.2e}")
                print(tabulate(table_data, headers=["Generator", "AUROC"], tablefmt="presto", floatfmt=".4f"))

                if writer is not None:
                    writer.add_scalar("AUC/Macro_Avg", current_macro_auc, epoch)

                if current_macro_auc > best_macro_auc:
                    best_macro_auc = current_macro_auc
                    torch.save(base_model.state_dict(), ckpt_path)
                    print(f"⭐ New Best (Macro AUC={best_macro_auc:.4f}) Saved!")

                latest_path = ckpt_path.replace(".pth", "_latest.pth")
                torch.save(base_model.state_dict(), latest_path)

        if is_distributed():
            dist.barrier()

    if writer is not None:
        writer.close()
    if is_distributed():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
