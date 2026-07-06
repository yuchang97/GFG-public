"""Scoring stage (module): run one dMMD discriminator over a split and return / save
per-video deep-MMD scores.

This is imported by run_pipeline.py; it has no CLI of its own. The public entry point is
`run_scoring(cfg, ...)`, which scores the reference set, the real evaluation set, and each
fake generator, writing `<output_dir>/<tag>_<gen>.npz` (+ `<tag>_<refgen>_ref.npz`).

Per-stream `cfg` keys: ckpt_path, data_root, layout ("nsg"|"score2"), mode, generators
{real, fake}, real_slice, fake_max_per_group, ref {real, mode, slice}, preprocess, model,
output_dir, tag.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.deep_mmd import deep_MMD
from models.tall import SingleSwinBlockDiscriminator
from utils.mmd_utils import MMD_batch2


# ------------------------------ Path resolution ------------------------------

def _video_id(path: str, layout: str) -> str:
    """Extract a stream-agnostic video_id (used to join the two streams).

    NSG layout:    .../<gen>/<mode>/input/nsg_<id>.npy   -> id
    score2 layout: .../<gen>/<mode>/<id>.npy             -> id
    """
    stem = Path(path).stem
    if layout == "nsg":
        stem = re.sub(r"^nsg_", "", stem)
    return stem


def _scan(
    data_root: Path,
    label: str,
    gen: str,
    mode: str,
    layout: str,
    slice_range: Optional[Tuple[int, int]] = None,
) -> List[str]:
    if layout == "nsg":
        search_dir = data_root / label / gen / mode / "input"
        pattern = "nsg_*.npy"
    elif layout == "score2":
        search_dir = data_root / label / gen / mode
        pattern = "*.npy"
    else:
        raise ValueError(f"Unknown layout: {layout}")

    if not search_dir.exists():
        print(f"⚠️ Directory not found: {search_dir}")
        return []
    files = sorted(search_dir.glob(pattern))
    paths = [str(p) for p in files]
    if slice_range:
        paths = paths[slice_range[0]:slice_range[1]]
    return paths


# ------------------------------ Preprocessing ------------------------------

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


def load_npy(path: str, cfg_pre: dict) -> torch.Tensor:
    """Shared preprocessing: NSG (first/last *100) vs kinetic (no *100), driven by yaml."""
    try:
        arr = np.load(path).astype(np.float32)
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        t_target = int(cfg_pre.get("t_len", 8))
        in_chans = int(cfg_pre.get("in_chans", 3))
        return torch.zeros((t_target, in_chans, 224, 224))

    tensor = torch.from_numpy(arr)

    # first/last frame scaling (NSG uses 100, kinetic uses 1.0)
    first_last_scale = float(cfg_pre.get("first_last_scale", 1.0))
    filter_frames = bool(cfg_pre.get("filter_frames", False))
    if tensor.shape[0] >= 2 and not filter_frames and first_last_scale != 1.0:
        tensor[0] = tensor[0] * first_last_scale
        scale_frames = cfg_pre.get("scale_frames", "both")
        if scale_frames == "both":
            tensor[-1] = tensor[-1] * first_last_scale

    t_target = int(cfg_pre.get("t_len", 8))
    tensor = _align_t(tensor, t_target)

    target_res = cfg_pre.get("resolution")
    if target_res is not None and tensor.ndim == 4:
        h, w = tensor.shape[-2], tensor.shape[-1]
        th, tw = tuple(target_res)
        if (h, w) != (th, tw):
            tensor = F.interpolate(tensor, size=(th, tw), mode="bilinear", align_corners=False)

    if bool(cfg_pre.get("normalize", True)):
        norm_mode = cfg_pre.get("norm_mode", "l2")
        if norm_mode in ("log_robust", "robust"):
            if norm_mode == "log_robust":
                tensor = torch.sign(tensor) * torch.log1p(tensor.abs())
            flat = tensor.flatten()
            med = flat.median()
            mad = (flat - med).abs().median() + 1e-6
            tensor = (tensor - med) / (1.4826 * mad)
            clip = float(cfg_pre.get("clip", 5.0))
            if clip > 0:
                tensor = tensor.clamp(-clip, clip)
        else:  # l2
            flat = tensor.view(-1)
            tensor = tensor / (flat.norm(p=2) + 1e-12)

    return tensor


class NpyDataset(Dataset):
    def __init__(self, paths: List[str], cfg_pre: dict):
        self.paths = paths
        self.cfg_pre = cfg_pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return load_npy(self.paths[idx], self.cfg_pre), self.paths[idx]


def _collate(batch):
    tensors = torch.stack([b[0] for b in batch])
    paths = [b[1] for b in batch]
    return tensors, paths


# ------------------------------ Model loading ------------------------------

def build_and_load_model(cfg: dict, device: torch.device) -> deep_MMD:
    model_cfg = cfg.get("model", {})
    pre = cfg.get("preprocess", {})

    discriminator = SingleSwinBlockDiscriminator(
        num_features=int(model_cfg.get("feature_dim", 300)),
        duration=int(pre.get("t_len", 8)),
        in_chans=int(model_cfg.get("in_chans", 3)),
    ).to(device)

    model = deep_MMD(
        discriminator=discriminator,
        sigma=float(model_cfg.get("sigma", 1000.0)),
        sigma0=float(model_cfg.get("sigma0", 0.1)),
        epsilon=float(model_cfg.get("epsilon", 10.0)),
        img_size=int(model_cfg.get("img_size", (pre.get("resolution", [224])[0] if pre.get("resolution") else 224))),
        is_smooth=bool(model_cfg.get("is_smooth", True)),
    ).to(device)

    state = torch.load(cfg["ckpt_path"], map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"⚠️ Missing keys: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"⚠️ Unexpected keys: {unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}")
    model.eval()
    return model


@torch.no_grad()
def get_kernel_params(model: deep_MMD, device: torch.device) -> Tuple[float, float, float]:
    """Read kernel params, preferring the ckpt buffers (model.ep / sigma / sigma0_u),
    matching NSG-VD's official test_dMMD.py. Falls back to recomputing from the OPT
    parameters if the buffers are missing or zero.
    """
    ep_buf = float(model.ep.item()) if hasattr(model, "ep") else 0.0
    sigma_buf = float(model.sigma.item()) if hasattr(model, "sigma") else 0.0
    sigma0_buf = float(model.sigma0_u.item()) if hasattr(model, "sigma0_u") else 0.0

    if ep_buf > 0 and sigma_buf > 0 and sigma0_buf > 0:
        return ep_buf, sigma_buf, sigma0_buf

    eps_opt = model.epsilonOPT.to(device)
    sigma_opt = model.sigmaOPT.to(device)
    sigma0_opt = model.sigma0OPT.to(device)
    ep = (torch.exp(eps_opt) / (1.0 + torch.exp(eps_opt))).item()
    sigma = (sigma_opt ** 2).item()
    sigma0 = (sigma0_opt ** 2).item()
    if hasattr(ep, "__len__"):
        ep = float(ep[0])
    return float(ep), float(sigma), float(sigma0)


# ------------------------------ Score computation ------------------------------

@torch.no_grad()
def compute_scores(
    model: deep_MMD,
    loader: DataLoader,
    ref_features: torch.Tensor,
    ref_data: torch.Tensor,
    kernel_params: Tuple[float, float, float],
    device: torch.device,
    layout: str,
) -> Tuple[List[str], np.ndarray]:
    ep, sigma, sigma0 = kernel_params
    ids: List[str] = []
    scores: List[float] = []

    for x_batch, path_batch in tqdm(loader, leave=False, desc="scoring"):
        x_batch = x_batch.to(device)
        if x_batch.shape[0] == 0:
            continue
        _, feat_batch = model.net(x_batch, out_feature=True)
        for i in range(x_batch.shape[0]):
            curr_feat = feat_batch[i:i+1]
            curr_data = x_batch[i:i+1]
            org = torch.cat([ref_data, curr_data], dim=0).view(ref_data.shape[0] + 1, -1)
            mmd = MMD_batch2(
                torch.cat([ref_features, curr_feat]),
                ref_features.shape[0],
                org,
                sigma=sigma, sigma0=sigma0, epsilon=ep,
                is_smooth=model.is_smooth,
            ).item()
            scores.append(mmd)
            ids.append(_video_id(path_batch[i], layout))

    return ids, np.asarray(scores, dtype=np.float32)


# ------------------------------ Public entry point ------------------------------

def run_scoring(cfg: dict, num_workers: int = 4, batch_size: int = 8,
                device: Optional[torch.device] = None) -> Path:
    """Score one stream end-to-end and write npz files. Returns the output directory."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(cfg["data_root"])
    layout = cfg["layout"]                     # "nsg" | "score2"
    mode = cfg.get("mode", "val")
    pre = cfg.get("preprocess", {})
    output_dir = Path(cfg.get("output_dir", "fusion/scores"))
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = cfg.get("tag", "model")

    print("=" * 60)
    print(f"📂 data_root={data_root} | layout={layout}")
    print(f"💾 output_dir={output_dir} | tag={tag}")
    print(f"🔧 ckpt={cfg['ckpt_path']}")
    print("=" * 60)

    model = build_and_load_model(cfg, device)
    kp = get_kernel_params(model, device)
    print(f"   Kernel params: ep={kp[0]:.6e}, sigma={kp[1]:.6e}, sigma0={kp[2]:.6e}")

    # Reference set
    ref_cfg = cfg.get("ref", {})
    ref_real_paths: List[str] = []
    for gen in ref_cfg.get("real", []):
        slice_range = tuple(ref_cfg.get("slice", [0, 100]))
        ref_real_paths.extend(_scan(data_root, "real", gen, ref_cfg.get("mode", "val"), layout, slice_range))
    print(f"📊 Reference: {len(ref_real_paths)} files")
    if not ref_real_paths:
        raise RuntimeError("Reference set empty.")

    ref_data = torch.stack([load_npy(p, pre) for p in ref_real_paths]).to(device)
    with torch.no_grad():
        _, ref_features = model.net(ref_data, out_feature=True)

    # The reference videos are also scored (for the z-score mean/std at fusion time).
    ref_loader = DataLoader(
        NpyDataset(ref_real_paths, pre),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate,
    )
    ref_ids, ref_scores = compute_scores(model, ref_loader, ref_features, ref_data, kp, device, layout)
    ref_gen_label = ref_cfg.get("real", ["UNKNOWN"])[0]
    ref_out = output_dir / f"{tag}_{ref_gen_label}_ref.npz"
    np.savez(ref_out, video_ids=np.asarray(ref_ids), scores=ref_scores, label="ref", generator=ref_gen_label)
    print(f"   💾 ref/{ref_gen_label}: {len(ref_ids)} samples -> {ref_out}")

    # Real evaluation set
    real_paths_per_gen: Dict[str, List[str]] = {}
    real_slice = tuple(cfg.get("real_slice", [100, 200])) if cfg.get("real_slice") else None
    for gen in cfg["generators"].get("real", []):
        paths = _scan(data_root, "real", gen, mode, layout, real_slice)
        real_paths_per_gen[gen] = paths
        print(f"📊 real/{gen}/{mode}: {len(paths)} files")

    # Fake evaluation set
    fake_paths_per_gen: Dict[str, List[str]] = {}
    fake_max = cfg.get("fake_max_per_group", None)
    for gen in cfg["generators"].get("fake", []):
        paths = _scan(data_root, "fake", gen, mode, layout)
        if fake_max is not None and len(paths) > fake_max:
            paths = paths[:fake_max]
        fake_paths_per_gen[gen] = paths
        print(f"📊 fake/{gen}/{mode}: {len(paths)} files")

    for gen, paths in list(real_paths_per_gen.items()) + list(fake_paths_per_gen.items()):
        if not paths:
            continue
        label = "real" if gen in real_paths_per_gen else "fake"
        loader = DataLoader(
            NpyDataset(paths, pre),
            batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate,
        )
        ids, scores = compute_scores(model, loader, ref_features, ref_data, kp, device, layout)
        out = output_dir / f"{tag}_{gen}.npz"
        np.savez(out, video_ids=np.asarray(ids), scores=scores, label=label, generator=gen)
        print(f"   💾 {label}/{gen}: {len(ids)} samples -> {out}")

    print(f"✅ Scoring done ({tag})")
    return output_dir
