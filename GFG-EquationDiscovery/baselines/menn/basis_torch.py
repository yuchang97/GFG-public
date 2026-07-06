from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch


def _validate_last_dim(x: np.ndarray | torch.Tensor, expected_dim: int, name: str) -> None:
    if x.shape[-1] != expected_dim:
        raise ValueError(f"{name} expects last dim {expected_dim}, got {x.shape[-1]}")


def _format_scalar(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _require_rhs_kwarg(rhs_name: str, rhs_kwargs: dict[str, float], key: str) -> float:
    if key not in rhs_kwargs:
        raise ValueError(f"Missing required rhs_kwargs['{key}'] for rhs_name='{rhs_name}'")
    return float(rhs_kwargs[key])


def _circle_rhs_np(x: np.ndarray, omega: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    _validate_last_dim(x, 2, "circle rhs")
    return np.stack([-omega * x[..., 1], omega * x[..., 0]], axis=-1)


def _sphere_trig_rhs_np(x: np.ndarray, A: float, B: float, kappa: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    _validate_last_dim(x, 3, "sphere_trig rhs")
    X = x[..., 0]
    Y = x[..., 1]
    Z = x[..., 2]
    dX = -B * kappa * Y * np.sin(kappa * Z)
    dY = -A * kappa * Z * np.sin(kappa * X) + B * kappa * X * np.sin(kappa * Z)
    dZ = A * kappa * Y * np.sin(kappa * X)
    return np.stack([dX, dY, dZ], axis=-1)


@dataclass(frozen=True)
class Polynomial2DNoConstant:
    omega: float = 1.0

    @property
    def feature_names(self) -> list[str]:
        return ["x1", "x2", "x1^2", "x1*x2", "x2^2"]

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        _validate_last_dim(x, 2, "Polynomial2DNoConstant")
        x1 = x[..., 0]
        x2 = x[..., 1]
        return np.stack([x1, x2, x1**2, x1 * x2, x2**2], axis=-1)

    def transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        _validate_last_dim(x, 2, "Polynomial2DNoConstant")
        x1 = x[..., 0]
        x2 = x[..., 1]
        return torch.stack([x1, x2, x1.square(), x1 * x2, x2.square()], dim=-1)

    def true_coefficients(self) -> np.ndarray:
        xi = np.zeros((5, 2), dtype=np.float64)
        xi[1, 0] = -self.omega
        xi[0, 1] = self.omega
        return xi


@dataclass(frozen=True)
class SphereTrigDLibrary:
    A: float = 1.0
    B: float = 1.0
    kappa: float = 6.0

    @property
    def feature_names(self) -> list[str]:
        k = _format_scalar(self.kappa)
        return [
            f"Y*sin({k}Z)",
            f"X*sin({k}Z)",
            f"Z*sin({k}X)",
            f"Y*sin({k}X)",
        ]

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        _validate_last_dim(x, 3, "SphereTrigDLibrary")
        X = x[..., 0]
        Y = x[..., 1]
        Z = x[..., 2]
        sin_kX = np.sin(self.kappa * X)
        sin_kZ = np.sin(self.kappa * Z)
        return np.stack([Y * sin_kZ, X * sin_kZ, Z * sin_kX, Y * sin_kX], axis=-1)

    def transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        _validate_last_dim(x, 3, "SphereTrigDLibrary")
        X = x[..., 0]
        Y = x[..., 1]
        Z = x[..., 2]
        sin_kX = torch.sin(self.kappa * X)
        sin_kZ = torch.sin(self.kappa * Z)
        return torch.stack([Y * sin_kZ, X * sin_kZ, Z * sin_kX, Y * sin_kX], dim=-1)

    def true_coefficients(self) -> np.ndarray:
        xi = np.zeros((4, 3), dtype=np.float64)
        xi[0, 0] = -self.B * self.kappa
        xi[1, 1] = self.B * self.kappa
        xi[2, 1] = -self.A * self.kappa
        xi[3, 2] = self.A * self.kappa
        return xi


def make_library(rhs_name: str, level: Optional[str] = None, **rhs_kwargs):
    rhs_name = rhs_name.lower()

    if rhs_name == "circle":
        if level not in (None, "", "poly2", "Polynomial2D-no-constant"):
            raise ValueError(f"circle library does not use level={level!r}")
        omega = _require_rhs_kwarg(rhs_name, rhs_kwargs, "omega")
        return Polynomial2DNoConstant(omega=omega)

    if rhs_name == "sphere_trig":
        if (level or "").upper() != "D":
            raise ValueError("sphere_trig requires level='D' in Phase 1")
        return SphereTrigDLibrary(
            A=_require_rhs_kwarg(rhs_name, rhs_kwargs, "A"),
            B=_require_rhs_kwarg(rhs_name, rhs_kwargs, "B"),
            kappa=_require_rhs_kwarg(rhs_name, rhs_kwargs, "kappa"),
        )

    raise ValueError(f"Unsupported rhs_name={rhs_name!r}")


def make_rhs_fn(rhs_name: str, **rhs_kwargs) -> Callable[[np.ndarray], np.ndarray]:
    rhs_name = rhs_name.lower()

    if rhs_name == "circle":
        omega = _require_rhs_kwarg(rhs_name, rhs_kwargs, "omega")

        def rhs_fn(x: np.ndarray) -> np.ndarray:
            return _circle_rhs_np(x, omega=omega)

        return rhs_fn

    if rhs_name == "sphere_trig":
        A = _require_rhs_kwarg(rhs_name, rhs_kwargs, "A")
        B = _require_rhs_kwarg(rhs_name, rhs_kwargs, "B")
        kappa = _require_rhs_kwarg(rhs_name, rhs_kwargs, "kappa")

        def rhs_fn(x: np.ndarray) -> np.ndarray:
            return _sphere_trig_rhs_np(x, A=A, B=B, kappa=kappa)

        return rhs_fn

    raise ValueError(f"Unsupported rhs_name={rhs_name!r}")
