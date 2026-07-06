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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import ODEConfig, SolverType

ODEConfig.linear_solver = SolverType.DENSE_CHOLESKY
from solver.ode_layer import ODEINDLayer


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
BATCH_SIZE = 8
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

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        stop = start + self.n_steps_per_batch
        return start, self.bundle.x[start:stop], self.bundle.dt[start : stop - 1]


class Model(nn.Module):
    # Reimplemented here because lorenz_ind.Model hardcodes Lorenz globals, 3D polynomial basis creation,
    # and constant steps, while this file must support 2D circle dynamics with irregular dt windows.
    def __init__(self, library, bs: int, n_step_per_batch: int, device: torch.device):
        super().__init__()
        self.library = library
        self.bs = int(bs)
        self.n_step_per_batch = int(n_step_per_batch)
        self.n_ind_dim = 2
        self.n_iv = 1
        self.device_ref = device

        self.mask = torch.ones(1, len(library.feature_names), self.n_ind_dim, dtype=DTYPE, device=device)
        self.xi = nn.Parameter(torch.randn(1, len(library.feature_names), self.n_ind_dim, dtype=DTYPE, device=device))

        self.net = nn.Sequential(
            nn.Linear(self.n_step_per_batch * self.n_ind_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.n_step_per_batch * self.n_ind_dim),
        )
        self.ode = ODEINDLayer(
            bs=self.bs,
            order=2,
            n_ind_dim=self.n_ind_dim,
            n_step=self.n_step_per_batch,
            n_iv=self.n_iv,
            n_iv_steps=1,
            gamma=0.3,
            alpha=1.0,
            solver_dbl=True,
        )

    def reset_params(self) -> None:
        self.xi.data = torch.randn_like(self.xi)

    def update_mask(self, mask: torch.Tensor) -> None:
        self.mask = self.mask * mask.to(device=self.mask.device, dtype=self.mask.dtype)

    def get_xi(self) -> torch.Tensor:
        return self.mask * self.xi

    def forward(self, index: torch.Tensor, batch_in: torch.Tensor, dt_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del index
        xi = self.get_xi().repeat(self.bs, 1, 1)
        var = self.net(batch_in.reshape(self.bs, -1)).reshape(self.bs, self.n_step_per_batch, self.n_ind_dim)
        rhs = self.library.transform_torch(var) @ xi
        rhs = rhs.permute(0, 2, 1).to(device=batch_in.device, dtype=DTYPE)

        z = torch.zeros(1, self.n_ind_dim, 1, 1, dtype=DTYPE, device=batch_in.device)
        o = torch.ones(1, self.n_ind_dim, 1, 1, dtype=DTYPE, device=batch_in.device)
        coeffs = torch.cat([z, o, z], dim=-1).repeat(self.bs, 1, self.n_step_per_batch, 1)
        init_iv = var[:, 0].to(device=batch_in.device, dtype=DTYPE)
        steps = dt_window[:, None, :].expand(self.bs, self.n_ind_dim, self.n_step_per_batch - 1).to(device=batch_in.device, dtype=DTYPE)

        x0, _, _, _, _ = self.ode(coeffs, rhs, init_iv, steps)
        x0 = x0.permute(0, 2, 1).to(device=batch_in.device, dtype=batch_in.dtype)
        return x0, var


def format_eqs(xi: np.ndarray, feature_names: list[str]) -> list[str]:
    # Reimplemented here because print_eq in lorenz_ind.py is Lorenz-specific.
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
    # Reimplemented here because optimize() in lorenz_ind.py closes over Lorenz globals.
    model.train()
    last_loss = float("nan")
    for _ in range(nepoch):
        for index, batch_in, dt_window in train_loader:
            index = index.to(device=device)
            batch_in = batch_in.to(device=device, dtype=DTYPE)
            dt_window = dt_window.to(device=device, dtype=DTYPE)
            x0, var = model(index, batch_in, dt_window)
            x_loss = (x0 - batch_in).pow(2).mean()
            loss = x_loss + (var - batch_in).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
    return last_loss


def train(model: Model, optimizer: torch.optim.Optimizer, train_loader: DataLoader, device: torch.device) -> tuple[int, float]:
    # Reimplemented here because train() in lorenz_ind.py is Lorenz-specific and not import-safe.
    model.reset_params()
    rounds_completed = 0
    final_loss = float("nan")
    for step in range(MAX_ITER):
        if step > 0:
            mask = (model.get_xi().detach().abs() > THRESHOLD).to(dtype=DTYPE)
            model.update_mask(mask)
            model.reset_params()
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
    model = Model(library=library, bs=BATCH_SIZE, n_step_per_batch=N_STEPS_PER_BATCH, device=device)
    model = model.to(device=device, dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rounds_completed, _ = train(model, optimizer, train_loader, device)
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
