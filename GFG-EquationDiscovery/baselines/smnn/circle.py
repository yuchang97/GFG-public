from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from data_h5ad import load_h5ad
from basis_torch import make_library

from smnn import ode_forward


import random

SEED = int(os.environ.get("SEED", "42"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


DATA_PATH = "../../data/circle_nonuniform_ang120_240_n200.h5ad"
TRAIN_FRAC = 0.6
N_STEPS_PER_BATCH = 20
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
MAX_ITER = int(os.environ.get("MAX_ITER", "10"))
N_EPOCH = int(os.environ.get("N_EPOCH", "400"))
THRESHOLD = float(os.environ.get("THRESHOLD", "0.1"))
DTYPE = torch.float64
DEVICE = torch.device("cuda:0")


class CircleDataset(Dataset):
    # v1: point-level split aligned with the user's CircleODE method, so the baseline only
    # sees the same n_train points (not n_train+W-1 points from window-level split).
    def __init__(self, bundle, split: str, n_steps_per_batch: int = N_STEPS_PER_BATCH):
        self.bundle = bundle
        self.n_steps_per_batch = int(n_steps_per_batch)
        n_total = bundle.x.size(0)
        n_train_pts = int(TRAIN_FRAC * n_total)
        if split == "train":
            last_start = n_train_pts - self.n_steps_per_batch
            self.starts = list(range(0, max(0, last_start + 1)))
        elif split == "test":
            last_start = n_total - self.n_steps_per_batch
            self.starts = list(range(n_train_pts, max(n_train_pts, last_start + 1)))
        else:
            raise ValueError(f"unsupported split {split!r}")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        stop = start + self.n_steps_per_batch
        return self.bundle.x[start:stop], self.bundle.dt[start : stop - 1]


class Model(nn.Module):
    # Reimplemented here because the Lorenz notebook Model is notebook-local and
    # hardcodes 3D polynomial Lorenz assumptions instead of 2D circle dynamics with irregular dt.
    def __init__(self, library, n_step_per_batch: int, device: torch.device):
        super().__init__()
        self.library = library
        self.n_ind_dim = 2
        self.n_step_per_batch = int(n_step_per_batch)
        self.device_ref = device

        self.coeffs = torch.zeros(1, self.n_ind_dim, 1, 1, 1, 3, dtype=DTYPE, device=device)
        self.coeffs[..., 1] = 1.0

        self.register_buffer("mask", torch.ones(1, len(library.feature_names), self.n_ind_dim, dtype=DTYPE, device=device))
        self.param_in = nn.Parameter(torch.randn(1, 64, dtype=DTYPE, device=device))
        self.param_net = nn.Sequential(
            nn.Linear(64, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, len(library.feature_names) * self.n_ind_dim),
            nn.Unflatten(dim=-1, unflattened_size=(len(library.feature_names), self.n_ind_dim)),
        )
        self.net = nn.Sequential(
            nn.Flatten(start_dim=-2, end_dim=-1),
            nn.Linear(self.n_step_per_batch * self.n_ind_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.n_step_per_batch * self.n_ind_dim),
            nn.Unflatten(dim=-1, unflattened_size=(self.n_step_per_batch, self.n_ind_dim)),
        )

    def update_mask(self, mask: torch.Tensor) -> None:
        self.mask *= mask.to(device=self.mask.device, dtype=self.mask.dtype)

    def reset_params(self) -> None:
        self.param_in.data.normal_()

    def get_xi(self) -> torch.Tensor:
        return self.param_net(self.param_in) * self.mask

    def forward(self, batch_in: torch.Tensor, dt_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        var = self.net(batch_in)
        rhs = self.library.transform_torch(var) @ self.get_xi()
        steps = dt_window.transpose(0, 1)[..., None]
        u = ode_forward(
            self.coeffs[None, :, :, 0],
            rhs.transpose(0, 1)[..., None],
            var[None, :, 0, :, None, None],
            steps,
            n_steps=batch_in.size(-2),
            is_step_dim_first=True,
            enable_central_smoothness=False,
            frozen_lhs_cache_version=0,
        )
        x0 = u[..., 0, 0].transpose(0, 1)
        return x0, var


def format_eqs(xi: np.ndarray, feature_names: list[str]) -> list[str]:
    # Reimplemented here because the Lorenz notebook print_eq helper assumes Lorenz basis names.
    eqs = []
    for dim in range(xi.shape[1]):
        pieces = []
        for feature_idx, feature_name in enumerate(feature_names):
            coef = float(xi[feature_idx, dim])
            if abs(coef) < 1e-12:
                continue
            pieces.append(f"{coef:+.6f}*{feature_name}")
        eqs.append("0" if not pieces else " ".join(pieces))
    return eqs


def optimize(model: Model, optimizer: torch.optim.Optimizer, train_loader: DataLoader, device: torch.device, nepoch: int) -> float:
    # Reimplemented here because the notebook optimize loop is notebook-local and closes over global state.
    model.train()
    last_loss = float("nan")
    for _ in range(nepoch):
        for batch_in, dt_window in train_loader:
            batch_in = batch_in.to(device=device, dtype=DTYPE)
            dt_window = dt_window.to(device=device, dtype=DTYPE)
            x0, var = model(batch_in, dt_window)
            x_loss = (x0 - batch_in).pow(2).mean()
            loss = x_loss + (var - batch_in).pow(2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss encountered during training")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
    return last_loss


def train(model: Model, optimizer: torch.optim.Optimizer, train_loader: DataLoader, device: torch.device) -> tuple[int, float]:
    # v1: do NOT reset_params between STLS rounds. Canonical SMNN Lorenz notebook only
    # accumulates the mask and continues optimization; resetting param_in throws away the
    # learned coefficients each round, which is mech-nn's behaviour, not SMNN's.
    rounds_completed = 0
    final_loss = float("nan")
    for step in range(MAX_ITER):
        if step > 0:
            xi = model.get_xi().detach()
            mask = (xi.abs() > THRESHOLD).to(dtype=DTYPE)
            model.update_mask(mask)
        final_loss = optimize(model, optimizer, train_loader, device, N_EPOCH)
        rounds_completed = step + 1
        try:
            xi_now = model.get_xi().detach()[0].cpu().numpy()
        except Exception:
            xi_now = None
        n_nonzero = int((abs(xi_now) > 1e-12).sum()) if xi_now is not None else -1
        print(f"[round {step+1}/{MAX_ITER}] loss={final_loss:.4e} "
              f"nonzero_xi={n_nonzero}", flush=True)
    return rounds_completed, final_loss


def one_step_predict(ode_func, X_true: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = len(X_true)
    X_pred = np.zeros((n - 1, 2))

    for i in range(n - 1):
        t_start, t_end = t[i], t[i + 1]
        dt = t_end - t_start
        if dt <= 0:
            X_pred[i] = X_true[i]
            continue
        try:
            sol = solve_ivp(
                ode_func,
                (t_start, t_end),
                X_true[i],
                method="RK45",
                t_eval=[t_end],
                max_step=dt / 10,
            )
            if sol.success:
                X_pred[i] = sol.y[:, -1]
            else:
                X_pred[i] = X_true[i]
        except Exception:
            X_pred[i] = X_true[i]

    return X_pred


def cumulative_rollout(ode_func, X_true: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = len(X_true)
    X_pred = np.zeros_like(X_true)
    X_pred[0] = X_true[0]

    current = X_true[0].copy()
    for i in range(n - 1):
        t_start, t_end = t[i], t[i + 1]
        dt = t_end - t_start
        if dt <= 0:
            X_pred[i + 1] = current
            continue
        try:
            sol = solve_ivp(
                ode_func,
                (t_start, t_end),
                current,
                method="RK45",
                t_eval=[t_end],
                max_step=dt / 10,
            )
            if sol.success:
                current = sol.y[:, -1]
        except Exception:
            pass
        X_pred[i + 1] = current

    return X_pred


def compute_metrics(ode_func, X_true: np.ndarray, t: np.ndarray, threshold: float = 0.1) -> dict[str, float]:
    X_onestep = one_step_predict(ode_func, X_true, t)
    onestep_l2 = np.linalg.norm(X_onestep - X_true[1:], axis=1)
    onestep_mse = np.mean(onestep_l2 ** 2)

    X_rollout = cumulative_rollout(ode_func, X_true, t)
    rollout_l2 = np.linalg.norm(X_rollout - X_true, axis=1)
    norms = np.linalg.norm(X_true, axis=1) + 1e-10
    rel_errors = rollout_l2 / norms

    vpt_time = t[-1] - t[0]
    for i, err in enumerate(rel_errors):
        if err > threshold:
            vpt_time = t[i] - t[0]
            break

    return {
        "onestep_mse": float(onestep_mse),
        "vpt_time": float(vpt_time),
    }


def main() -> int:
    set_seed(SEED)
    print(f"[seed={SEED}] MAX_ITER={MAX_ITER} N_EPOCH={N_EPOCH} "
          f"data={DATA_PATH}", flush=True)
    bundle = load_h5ad(DATA_PATH)
    library = make_library("circle", level=None, **bundle.rhs_kwargs)

    train_ds = CircleDataset(bundle, split="train")
    _gen = torch.Generator()
    _gen.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True, generator=_gen)

    device = DEVICE
    model = Model(library=library, n_step_per_batch=N_STEPS_PER_BATCH, device=device)
    model = model.to(device=device, dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train(model, optimizer, train_loader, device)

    xi_learned = model.get_xi().detach()[0]
    xi_np = xi_learned.cpu().numpy()
    equations = format_eqs(xi_np, list(library.feature_names))

    def learned_ode(_tt, y):
        y_arr = np.asarray(y, dtype=np.float64).reshape(1, -1)
        return (library.transform_np(y_arr) @ xi_np).reshape(-1)

    X_np = bundle.x.cpu().numpy()
    t_np = bundle.t.cpu().numpy()
    n_train = int(TRAIN_FRAC * X_np.shape[0])
    metrics = compute_metrics(learned_ode, X_np[n_train:], t_np[n_train:], threshold=0.1)

    print("Learned equations:")
    print("  dx1 =", equations[0])
    print("  dx2 =", equations[1])
    print(f"One-step MSE: {metrics['onestep_mse']:.6f}")
    print(f"VPT Time: {metrics['vpt_time']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
