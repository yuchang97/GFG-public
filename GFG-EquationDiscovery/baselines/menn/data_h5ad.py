from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scanpy as sc
import torch
from torch.utils.data import Dataset

from basis_torch import make_library


TRAIN_FRAC = 0.6


@dataclass(frozen=True)
class DataBundle:
    x: torch.Tensor
    t: torch.Tensor
    dt: torch.Tensor
    n_train: int
    rhs_name: str
    rhs_kwargs: dict[str, float]
    xi_true: np.ndarray
    feature_names: list[str]


def _to_float_dict(raw: Any) -> dict[str, float]:
    if raw is None:
        return {}
    return {str(key): float(value) for key, value in dict(raw).items()}


def _infer_rhs_name(path: str, system: str, dim: int) -> str:
    system_lower = system.lower()
    if "sphere_trig" in system_lower:
        return "sphere_trig"
    if "circle" in system_lower or dim == 2 or "circle" in Path(path).name.lower():
        return "circle"
    raise ValueError(f"Unable to infer rhs_name for path={path!r}, system={system!r}, dim={dim}")


def _to_numpy_x(adata) -> np.ndarray:
    matrix = adata.X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def load_h5ad(path: str) -> DataBundle:
    adata = sc.read_h5ad(path)

    x_np = _to_numpy_x(adata)
    t_np = adata.obs["t"].to_numpy().astype(np.float64, copy=False)
    if t_np.ndim != 1:
        raise ValueError(f"expected 1D time array, got shape {t_np.shape}")
    if len(t_np) != x_np.shape[0]:
        raise ValueError("time axis length does not match observation count")

    dt_np = np.diff(t_np)
    if dt_np.shape[0] != x_np.shape[0] - 1:
        raise ValueError("dt length mismatch")

    # Phase 1 contract: runtime RHS parameters come from h5ad uns["rhs_kwargs"], not the file path.
    raw_rhs_kwargs = adata.uns["rhs_kwargs"] if "rhs_kwargs" in adata.uns else None
    rhs_kwargs = _to_float_dict(raw_rhs_kwargs)
    system = str(adata.uns.get("system", ""))
    rhs_name = str(adata.uns.get("rhs_name") or _infer_rhs_name(path, system, x_np.shape[1]))

    level = "D" if rhs_name == "sphere_trig" else None
    library = make_library(rhs_name, level=level, **rhs_kwargs)
    xi_true = library.true_coefficients()

    n_train = int(TRAIN_FRAC * x_np.shape[0])
    return DataBundle(
        x=torch.from_numpy(x_np).to(dtype=torch.float64),
        t=torch.from_numpy(t_np).to(dtype=torch.float64),
        dt=torch.from_numpy(dt_np).to(dtype=torch.float64),
        n_train=n_train,
        rhs_name=rhs_name,
        rhs_kwargs=rhs_kwargs,
        xi_true=xi_true,
        feature_names=list(library.feature_names),
    )


class WindowedDataset(Dataset):
    def __init__(self, bundle: DataBundle, W: int, stride: int = 1):
        if W <= 0:
            raise ValueError("W must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")

        self.bundle = bundle
        self.W = int(W)
        self.stride = int(stride)
        max_start = bundle.n_train - self.W
        self.n_windows = max(0, (max_start // self.stride) + 1)
        self.starts = [index * self.stride for index in range(self.n_windows)]

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        stop = start + self.W
        x_window = self.bundle.x[start:stop]
        dt_window = self.bundle.dt[start : stop - 1]
        return x_window, dt_window
