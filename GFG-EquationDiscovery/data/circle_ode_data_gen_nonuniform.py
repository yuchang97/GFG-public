#!/usr/bin/env python
# coding: utf-8
"""
Generate 2D circle rotation data with non-uniform large time steps.

Features:
- The angular increment between adjacent points is sampled uniformly from
  [angle_min, angle_max] degrees.
- This produces non-uniform dt values that can be large.
"""

import os
import argparse
from typing import Dict, Any

import numpy as np
import pandas as pd
import anndata as ad


def circle_rotation_rhs(t: float, x: np.ndarray, omega: float = 1.0) -> np.ndarray:
    """Circle rotation ODE."""
    x1, x2 = x
    dx1 = -omega * x2
    dx2 = omega * x1
    return np.array([dx1, dx2], dtype=float)


def generate_nonuniform_circle_data(
    n_points: int,
    omega: float = 1.0,
    angle_min_deg: float = 60.0,
    angle_max_deg: float = 179.0,
    x0: np.ndarray = None,
    seed: int = 42,
) -> tuple:
    """
    Generate circle rotation data with non-uniform time steps.
    
    Args:
        n_points: Number of data points.
        omega: Angular velocity.
        angle_min_deg: Minimum angular increment in degrees.
        angle_max_deg: Maximum angular increment in degrees.
        x0: Initial point. Defaults to [1, 0].
        seed: Random seed.
    
    Returns:
        t: Time array with shape (n_points,).
        X: State array with shape (n_points, 2).
        dt_array: Time-step array with shape (n_points - 1,).
    """
    np.random.seed(seed)
    
    if x0 is None:
        x0 = np.array([1.0, 0.0])
    x0 = x0 / np.linalg.norm(x0)  # Normalize to the unit circle.
    
    # Compute the initial angle.
    theta0 = np.arctan2(x0[1], x0[0])
    
    # Sample angular increments in radians.
    angle_min_rad = np.deg2rad(angle_min_deg)
    angle_max_rad = np.deg2rad(angle_max_deg)
    
    # Generate n_points - 1 angular increments.
    angle_increments = np.random.uniform(angle_min_rad, angle_max_rad, size=n_points - 1)
    
    # Accumulate angles.
    thetas = np.zeros(n_points)
    thetas[0] = theta0
    for i in range(1, n_points):
        thetas[i] = thetas[i-1] + angle_increments[i-1]
    
    # Compute time values, with dt = d_theta / omega.
    dt_array = angle_increments / omega
    t = np.zeros(n_points)
    t[0] = 0.0
    for i in range(1, n_points):
        t[i] = t[i-1] + dt_array[i-1]
    
    # Compute states on the circle.
    X = np.zeros((n_points, 2))
    X[:, 0] = np.cos(thetas)
    X[:, 1] = np.sin(thetas)
    
    return t, X, dt_array


def save_ode_to_h5ad(
    out_path: str,
    t: np.ndarray,
    X: np.ndarray,
    dt_array: np.ndarray,
    system: str,
    x0: np.ndarray,
    rhs_kwargs: Dict[str, Any],
    angle_min_deg: float,
    angle_max_deg: float,
    var_names=None,
):
    """Save the data in h5ad format with non-uniform time steps."""
    n = X.shape[0]
    dim = X.shape[1]
    
    if var_names is None:
        var_names = [f"x{i}" for i in range(dim)]
    
    obs = pd.DataFrame({
        "t": t,
        "step": np.arange(n),
    })
    
    var = pd.DataFrame(index=var_names)
    
    # Store one dt value per point. The last point has no next step, so use NaN.
    obs["dt"] = np.append(dt_array, np.nan)
    
    uns = {
        "system": system,
        "x0": x0.tolist(),
        "rhs_kwargs": rhs_kwargs,
        "t0": float(t[0]),
        "t1": float(t[-1]),
        "n": int(n),
        "dim": int(dim),
        "nonuniform_dt": True,
        "angle_min_deg": float(angle_min_deg),
        "angle_max_deg": float(angle_max_deg),
        "dt_mean": float(np.mean(dt_array)),
        "dt_std": float(np.std(dt_array)),
        "dt_min": float(np.min(dt_array)),
        "dt_max": float(np.max(dt_array)),
    }
    
    adata = ad.AnnData(X=X, obs=obs, var=var, uns=uns)
    adata.write_h5ad(out_path)
    print(f"Saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate circle rotation data with non-uniform time steps.")
    parser.add_argument("--n_points", type=int, default=200, help="Number of data points.")
    parser.add_argument("--omega", type=float, default=1.0, help="Angular velocity.")
    parser.add_argument("--angle_min", type=float, default=120.0, help="Minimum angular increment in degrees.")
    parser.add_argument("--angle_max", type=float, default=240.0, help="Maximum angular increment in degrees.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--out_name", type=str, default=None)
    args = parser.parse_args()
    
    x0 = np.array([1.0, 0.0])
    
    t, X, dt_array = generate_nonuniform_circle_data(
        n_points=args.n_points,
        omega=args.omega,
        angle_min_deg=args.angle_min,
        angle_max_deg=args.angle_max,
        x0=x0,
        seed=args.seed,
    )
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    if args.out_name:
        out_path = os.path.join(args.out_dir, args.out_name)
    else:
        out_path = os.path.join(
            args.out_dir, 
            f"circle_nonuniform_ang{int(args.angle_min)}_{int(args.angle_max)}_n{args.n_points}.h5ad"
        )
    
    rhs_kwargs = {"omega": args.omega}
    
    save_ode_to_h5ad(
        out_path=out_path,
        t=t,
        X=X,
        dt_array=dt_array,
        system="circle_rotation_nonuniform",
        x0=x0,
        rhs_kwargs=rhs_kwargs,
        angle_min_deg=args.angle_min,
        angle_max_deg=args.angle_max,
        var_names=["x1", "x2"],
    )
    
    # Print summary statistics.
    print(f"\n=== Data statistics ===")
    print(f"Number of points: {args.n_points}")
    print(f"Angular velocity omega: {args.omega}")
    print(f"Angle range: [{args.angle_min} deg, {args.angle_max} deg]")
    print(f"dt range: [{np.min(dt_array):.4f}, {np.max(dt_array):.4f}] seconds")
    print(f"dt mean: {np.mean(dt_array):.4f} +/- {np.std(dt_array):.4f} seconds")
    print(f"Total time: {t[-1]:.4f} seconds")
    print(f"Period T = 2*pi/omega = {2*np.pi/args.omega:.4f} seconds")
    print(f"dt/T range: [{np.min(dt_array)/(2*np.pi/args.omega):.2%}, {np.max(dt_array)/(2*np.pi/args.omega):.2%}]")
    
    # Check whether points stay on the unit circle.
    radii = np.linalg.norm(X, axis=1)
    print(f"\nRadius check: min={radii.min():.6f}, max={radii.max():.6f}")
    
    # Check angular increments.
    angles = np.arctan2(X[:, 1], X[:, 0])
    angle_diffs = np.diff(np.unwrap(angles))
    print(f"Actual angular increment range: [{np.rad2deg(np.min(angle_diffs)):.1f} deg, {np.rad2deg(np.max(angle_diffs)):.1f} deg]")


if __name__ == "__main__":
    main()


