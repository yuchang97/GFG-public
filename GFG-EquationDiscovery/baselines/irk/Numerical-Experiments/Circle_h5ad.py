#!/usr/bin/env python
# coding: utf-8
"""
Run IRK-SINDy on the 2D circle rotation ODE stored as AnnData (.h5ad).

Ground Truth dynamics:
    dx1/dt = -omega * x2
    dx2/dt =  omega * x1

Polynomial library (up to second order, without a constant term):
    [x1, x2, x1^2, x1*x2, x2^2]

The script prints the learned equations, one-step MSE, and VPT time.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.integrate import solve_ivp


def load_h5ad_ode(data_path: str) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    import anndata as ad

    adata = ad.read_h5ad(data_path)
    X = np.asarray(adata.X, dtype=float)
    if "t" in adata.obs:
        t = np.asarray(adata.obs["t"].values, dtype=float)
    else:
        dt = float(adata.uns.get("dt", 1.0))
        t0 = float(adata.uns.get("t0", 0.0))
        t = t0 + dt * np.arange(X.shape[0], dtype=float)
    dt = float(adata.uns.get("dt", np.mean(np.diff(t))))
    meta = dict(adata.uns)
    return X, t, dt, meta


def format_equations(xi: np.ndarray, names: List[str]) -> List[str]:
    """
    xi: (n_features, dim)
    """
    eqs: List[str] = []
    for j in range(xi.shape[1]):
        parts = []
        for i in range(xi.shape[0]):
            c = float(xi[i, j])
            if abs(c) > 1e-10:
                parts.append(f"{c:+.6f} {names[i]}")
        s = " ".join(parts).lstrip("+").strip()
        eqs.append(s if s else "0.000000")
    return eqs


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


def compute_metrics(ode_func, X_true: np.ndarray, t: np.ndarray, threshold: float = 0.1) -> Dict[str, float]:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--train_frac", type=float, default=0.6)
    ap.add_argument(
        "--normalize_library",
        action="store_true",
        help="Normalize feature columns by L2 norm computed on training segment.",
    )
    ap.add_argument("--irk_stages", type=int, default=4, help="IRK stages s (loads Butcher_IRK{s}.txt)")
    ap.add_argument("--method", type=str, default="fixed-point", choices=["fixed-point", "newton"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--lr_coefs", type=float, default=5e-1)
    ap.add_argument("--rlr", type=float, default=0.3, help="lr reduction factor per thresholding iter")
    ap.add_argument("--thresh", type=float, default=5e-1)
    ap.add_argument("--alpha", type=float, default=0.5, help="forward/backward loss mix")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Make relative paths in IRK-SINDy work
    IRK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(IRK_ROOT)
    if IRK_ROOT not in sys.path:
        sys.path.insert(0, IRK_ROOT)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from main.learning_utils import IRKSINDy, load_irk, train_irk_solve

    X, t, _dt, _meta = load_h5ad_ode(args.data_path)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"Expected X shape (T,2) for 2D circle, got {tuple(X.shape)}")

    dim = 2
    T = X.shape[0]
    train_frac = float(args.train_frac)
    if not (0.0 < train_frac <= 1.0):
        raise ValueError("--train_frac must be in (0, 1]")
    n_train = max(5, int(np.floor(train_frac * T)))
    n_train = min(n_train, T)

    # =========================================================================
    # Polynomial library up to second order, without a constant term:
    # [x1, x2, x1^2, x1*x2, x2^2]
    # =========================================================================
    class PolynomialLibrary2D:
        def __init__(self):
            self.n_input_features_ = 2
            self.n_output_features_ = 5
            self.feature_names_ = ["x1", "x2", "x1^2", "x1*x2", "x2^2"]
        
        def fit(self, X, y=None):
            return self
        
        def get_feature_names(self, input_features=None):
            return self.feature_names_
        
        def transform(self, X: np.ndarray) -> np.ndarray:
            x1 = X[:, 0:1]
            x2 = X[:, 1:2]
            return np.hstack([
                x1,             # x1
                x2,             # x2
                x1**2,          # x1^2
                x1 * x2,        # x1*x2
                x2**2,          # x2^2
            ])
        
        def transform_torch(self, X: torch.Tensor) -> torch.Tensor:
            x1 = X[:, 0:1]
            x2 = X[:, 1:2]
            return torch.cat([
                x1,             # x1
                x2,             # x2
                x1**2,          # x1^2
                x1 * x2,        # x1*x2
                x2**2,          # x2^2
            ], dim=1)

    phi = PolynomialLibrary2D()
    phi.fit(X)
    feature_names = phi.get_feature_names()

    scales = None
    if args.normalize_library:
        Phi_train = phi.transform(X[:n_train])
        scales = np.linalg.norm(Phi_train, axis=0).astype(float)
        scales[~np.isfinite(scales)] = 1.0
        scales[scales < 1e-12] = 1.0

        class NormalizedPhi:
            def __init__(self, base, scales_):
                self._base = base
                self._scales_np = np.asarray(scales_, dtype=float).reshape(1, -1)
                self.n_input_features_ = base.n_input_features_
                self.n_output_features_ = base.n_output_features_

            def fit(self, X, y=None):
                return self

            def transform(self, X):
                return self._base.transform(X) / self._scales_np

            def transform_torch(self, X: torch.Tensor) -> torch.Tensor:
                s = torch.tensor(self._scales_np, dtype=X.dtype, device=X.device)
                return self._base.transform_torch(X) / s

            def get_feature_names(self, input_features=None):
                return self._base.get_feature_names(input_features=input_features)

        phi_train = NormalizedPhi(phi, scales)
    else:
        phi_train = phi

    # IRK butcher tableau
    s = int(args.irk_stages)
    A, b, c = load_irk(s=s)
    butcher = {"A": A, "b": b.T, "c": c.T, "s": s}

    # Build dataloader: one trajectory (batch=1)
    X_train = X[:n_train].reshape(1, n_train, dim)
    t_train = t[:n_train].reshape(1, n_train, 1)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(t_train).float(),
    )
    dl = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    params = {
        "final-time": float(t_train.max()),
        "number-of-data": int(n_train),
        "dim": dim,
        "n-epochs": int(args.epochs),
        "n-iters": int(args.iters),
        "batch-size": 1,
        "thresh": float(args.thresh),
        "lr-coefs": float(args.lr_coefs),
        "rlr": float(args.rlr),
        "alpha": float(args.alpha),
    }

    model = IRKSINDy(phi_train.n_output_features_, dim, phi_train)
    with contextlib.redirect_stdout(io.StringIO()):
        xi, _loss_hist = train_irk_solve(model, dl, params, butcher, method=str(args.method))
    # xi: (n_features, dim)

    xi_norm = xi
    if args.normalize_library:
        assert scales is not None
        xi = xi_norm / scales.reshape(-1, 1)

    eqs = format_equations(xi, feature_names)

    def learned_ode(_tt, y):
        y_arr = np.asarray(y, dtype=np.float64).reshape(1, -1)
        return (phi.transform(y_arr) @ xi).reshape(-1)

    X_test = X[n_train:]
    t_test = t[n_train:]
    metrics = compute_metrics(learned_ode, X_test, t_test, threshold=0.1)

    print("Learned equations:")
    print("  dx1 =", eqs[0])
    print("  dx2 =", eqs[1])
    print(f"One-step MSE: {metrics['onestep_mse']:.6f}")
    print(f"VPT Time: {metrics['vpt_time']:.2f}")


if __name__ == "__main__":
    main()
