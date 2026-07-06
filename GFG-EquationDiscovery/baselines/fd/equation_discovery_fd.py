#!/usr/bin/env python
from __future__ import annotations

import numpy as np
import scanpy as sc
from scipy.integrate import solve_ivp


DATA_PATH = "../../data/circle_nonuniform_ang120_240_n200.h5ad"
TRAIN_FRAC = 0.6
SINDY_THRESHOLD = 0.1
VPT_THRESHOLD = 0.1


class PolynomialLibrary2D:
    def __init__(self):
        self.feature_names_ = ["x1", "x2", "x1^2", "x1*x2", "x2^2"]

    def fit(self, X, y=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        x1 = X[:, 0:1]
        x2 = X[:, 1:2]
        return np.hstack([x1, x2, x1**2, x1 * x2, x2**2])

    def get_feature_names(self, input_features=None):
        return self.feature_names_


def format_equation(xi: np.ndarray, names: list[str]) -> list[str]:
    eqs = []
    for j in range(xi.shape[1]):
        parts = []
        for i in range(xi.shape[0]):
            c = float(xi[i, j])
            if abs(c) > 1e-6:
                parts.append(f"{c:+.4f}*{names[i]}")
        eq = " ".join(parts).lstrip("+").strip()
        eqs.append(eq if eq else "0")
    return eqs


def stls(Phi: np.ndarray, V: np.ndarray, threshold: float = 0.1, max_iter: int = 10) -> np.ndarray:
    xi = np.linalg.lstsq(Phi, V, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(xi) < threshold
        xi[small_inds] = 0
        for j in range(V.shape[1]):
            big_inds = ~small_inds[:, j]
            if np.sum(big_inds) > 0:
                xi[big_inds, j] = np.linalg.lstsq(Phi[:, big_inds], V[:, j], rcond=None)[0]
    return xi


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
            X_pred[i] = sol.y[:, -1] if sol.success else X_true[i]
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
    onestep_mse = np.mean(onestep_l2**2)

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
    adata = sc.read_h5ad(DATA_PATH)
    X = np.asarray(adata.X, dtype=np.float64)
    t = adata.obs["t"].to_numpy().astype(np.float64)

    n_train = int(TRAIN_FRAC * adata.n_obs)
    dt = np.diff(t)
    X_fd = X[:-1]
    V_fd = (X[1:] - X[:-1]) / dt[:, None]
    n_train_fd = int(TRAIN_FRAC * len(X_fd))

    phi = PolynomialLibrary2D()
    phi.fit(X_fd)
    feature_names = phi.get_feature_names()

    Phi = phi.transform(X_fd)
    xi = stls(Phi[:n_train_fd], V_fd[:n_train_fd], threshold=SINDY_THRESHOLD)
    eqs = format_equation(xi, feature_names)

    def learned_ode(_tt, y):
        y_arr = np.asarray(y, dtype=np.float64).reshape(1, -1)
        return (phi.transform(y_arr) @ xi).reshape(-1)

    metrics = compute_metrics(learned_ode, X[n_train:], t[n_train:], threshold=VPT_THRESHOLD)

    print("Learned equations:")
    print("  dx1 =", eqs[0])
    print("  dx2 =", eqs[1])
    print(f"One-step MSE: {metrics['onestep_mse']:.6f}")
    print(f"VPT Time: {metrics['vpt_time']:.2f}")


if __name__ == "__main__":
    main()
