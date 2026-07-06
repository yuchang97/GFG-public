#!/usr/bin/env python
"""
GFG equation discovery script.

Pipeline:
1. Train the GFG deep learning model.
2. Predict the velocity field with the trained model.
3. Use the predicted velocity field for equation discovery.
4. Evaluate equation recovery.
5. Evaluate the learned equation on the test segment with One-step MSE and VPT Time.
"""

import torch
import numpy as np
import scanpy as sc
from torch.utils.data import DataLoader
from scipy.integrate import solve_ivp
import sys
import os
import io
import contextlib

sys.path.insert(0, ".")
from model.Config import CircleConfig
from model.dataset import CircleDataPaired
from model.model_vq import CircleODEModelVQ
from model.Decoder import latent_jvp

# ============================================================
# Configuration 
# ============================================================
PARAMS = {
    'coor_dim': 2,
    'hidden': (64, 32),
    'lr': 0.01,
    'w_rollout': 2.0,
    'integration': 'rk2',
    'epochs': 1000,
    # VQ parameters
    'codebook_size': 32,
    'beta': 1.0,
    'tau': 1.0,
    'w_vq': 0.5,
}

DATA_PATH = "data/circle_nonuniform_ang120_240_n200.h5ad"
TRAIN_FRAC = 0.6
DEVICE = "cuda:0"
BATCH_SIZE = 200
VPT_THRESHOLD = 0.1

# ============================================================
# 2D polynomial library 
# ============================================================
class PolynomialLibrary2D:
    def __init__(self):
        self.n_input_features_ = 2
        self.n_output_features_ = 5
        self.feature_names_ = ["x1", "x2", "x1^2", "x1*x2", "x2^2"]
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        x1 = X[:, 0:1]
        x2 = X[:, 1:2]
        return np.hstack([x1, x2, x1**2, x1*x2, x2**2])
    
    def get_feature_names(self, input_features=None):
        return self.feature_names_


def format_equation(xi, names):
    eqs = []
    for j in range(xi.shape[1]):
        parts = []
        for i in range(xi.shape[0]):
            c = float(xi[i, j])
            if abs(c) > 1e-6:
                parts.append(f"{c:+.4f}*{names[i]}")
        s = " ".join(parts).lstrip("+").strip()
        eqs.append(s if s else "0")
    return eqs


def one_step_predict(ode_func, X_true, t):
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


def cumulative_rollout(ode_func, X_true, t):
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


def compute_onestep_mse_and_vpt(ode_func, X_true, t, threshold=0.1):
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

    return onestep_mse, vpt_time


def main():
    print("=" * 80)
    print("CircleODE Equation Discovery")
    print("=" * 80)
    
    # =========================================================
    # 1. Load data
    # =========================================================
    print("\n[1/5] Load data...")
    adata = sc.read_h5ad(DATA_PATH)
    omega = float(adata.uns.get("omega", 1.0))
    X = np.asarray(adata.X, dtype=np.float64)
    t = adata.obs["t"].to_numpy().astype(np.float64)
    
    T = adata.n_obs
    n_train = int(TRAIN_FRAC * T)
    adata_train = adata[:n_train]
    
    print(f"  Data: n={T}, n_train={n_train}, omega={omega}")
    print(f"  Parameters: {PARAMS}")
    
    # =========================================================
    # 2. Train deep learning model
    # =========================================================
    print("\n[2/5] Train GFG deep learning model...")
    
    # Configuration
    config = CircleConfig(adata_train, seed=42)
    config.config["model"]["coor_dim"] = PARAMS['coor_dim']
    config.config["model"]["hidden_state"] = PARAMS['hidden']
    config.config["train"]["num_epochs"] = PARAMS['epochs']
    config.config["train"]["batch_size"] = BATCH_SIZE
    config.config["train"]["lr"] = PARAMS['lr']
    config.config["train"]["loss_weight"]["loss_re"] = 1.0
    config.config["train"]["loss_weight"]["loss_latent_rollout"] = PARAMS['w_rollout']
    config.config["train"]["loss_weight"]["loss_vq"] = PARAMS['w_vq']
    config.config["train"]["integration_method"] = PARAMS['integration']
    config.config["model"]["device"] = DEVICE
    
    # VQ specific parameters
    config.config["model"]["codebook_size"] = PARAMS['codebook_size']
    config.config["model"]["beta"] = PARAMS['beta']
    config.config["model"]["tau"] = PARAMS['tau']
    
    # Create dataset
    dataset_train = CircleDataPaired(adata_train)
    dataloader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True)
    
    # Create and train the model
    model = CircleODEModelVQ(dataloader_train, config, device=DEVICE, use_vq=True)
    model.fit(device=DEVICE, integration_method=PARAMS['integration'])
    
    # =========================================================
    # 3. Predict velocity field using deep learning model
    # =========================================================
    print("\n[3/5] Predict velocity field using GFG model...")
    
    model.eval()
    X_torch = torch.from_numpy(X).float().to(DEVICE)
    
    # Get predicted velocity
    with torch.no_grad():
        x_hat, z_s, z_v, vq_losses = model(X_torch)
    
    # JVP calculate observed space velocity
    z_s = z_s.detach().requires_grad_(True)
    z_v = z_v.detach()
    with torch.enable_grad():
        v_pred = latent_jvp(model.decoder, z_s, z_v)
    
    V_pred = v_pred.detach().cpu().numpy()
    
    # =========================================================
    # 4. Equation Discovery
    # =========================================================
    print("\n[4/5] Equation Discovery...")
    
    phi = PolynomialLibrary2D()
    phi.fit(X)
    feature_names = phi.get_feature_names()
    
    Phi = phi.transform(X)
    Phi_train = Phi[:n_train]
    V_pred_train = V_pred[:n_train]
    
    print(f"  Feature Library: {feature_names}")
    print(f"  Feature Matrix Shape: {Phi_train.shape}")
    print(f"  Velocity Matrix Shape: {V_pred_train.shape}")
    
    #  Sequential Thresholded Least Squares - STLS
    def stls(Phi, V, threshold=0.1, max_iter=10):
        xi = np.linalg.lstsq(Phi, V, rcond=None)[0]
        for _ in range(max_iter):
            small_inds = np.abs(xi) < threshold
            xi[small_inds] = 0
            for j in range(V.shape[1]):
                big_inds = ~small_inds[:, j]
                if np.sum(big_inds) > 0:
                    xi[big_inds, j] = np.linalg.lstsq(
                        Phi[:, big_inds], V[:, j], rcond=None
                    )[0]
        return xi
    

    xi_sparse = stls(Phi_train, V_pred_train, threshold=0.1)
    eqs = format_equation(xi_sparse, feature_names)
    print(f"  \nEquation:")
    print(f"    dx1/dt = {eqs[0]}")
    print(f"    dx2/dt = {eqs[1]}")

    # =========================================================
    # 5. Evaluate discovered equation on test data
    # =========================================================
    print("\n[5/5] Evaluate discovered equation on test data...")

    def learned_ode(t_eval, y):
        y_arr = np.asarray(y, dtype=np.float64).reshape(1, -1)
        features = phi.transform(y_arr)
        return (features @ xi_sparse).reshape(-1)

    X_test = X[n_train:]
    t_test = t[n_train:]
    onestep_mse, vpt_time = compute_onestep_mse_and_vpt(
        learned_ode, X_test, t_test, threshold=VPT_THRESHOLD
    )
    print(f"  One-step MSE: {onestep_mse:.6f}")
    print(f"  VPT Time: {vpt_time:.2f}")
    
    print("\n" + "=" * 80)
    print("Done!")


if __name__ == "__main__":
    main()
