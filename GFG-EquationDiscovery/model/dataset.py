"""
2D Circle ODE Dataset
Supports data with non-uniform time intervals.
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class CircleDataPaired(Dataset):
    """
    2D Circle dataset used for the latent rollout constraint.
    
    Returns adjacent pairs (x_curr, x_next, dt).
    Supports non-uniform time intervals.
    
    Data format:
        - x_curr: (2,) current position
        - x_next: (2,) next position
        - dt: scalar time interval, which can be non-uniform
    """
    
    def __init__(self, adata):
        self.adata = adata
        
        # State trajectory (T, 2).
        X = np.asarray(adata.X, dtype=np.float32)
        self.x = X
        self.T, self.d = X.shape
        
        assert self.d == 2, f"Expected 2D data, got {self.d}D"
        
        # Time values and step indices.
        if "step" in adata.obs:
            self.step = adata.obs["step"].to_numpy().astype(int)
        else:
            self.step = np.arange(self.T, dtype=int)
        
        if "t" in adata.obs:
            self.t = adata.obs["t"].to_numpy().astype(np.float32)
        else:
            dt = float(adata.uns.get("dt", 1.0))
            self.t = (self.step * dt).astype(np.float32)
        
        # Compute the dt array; non-uniform intervals are supported.
        self.dt_array = np.diff(self.t).astype(np.float32)  # (T-1,)
        
        # Print dataset information.
        print(f"[CircleDataPaired] Loaded data: T={self.T}, d={self.d}")
        print(f"  dt range: [{self.dt_array.min():.4f}, {self.dt_array.max():.4f}]")
        print(f"  dt mean: {self.dt_array.mean():.4f}, std: {self.dt_array.std():.4f}")
    
    def __len__(self):
        # Return T-1 adjacent-pair samples.
        return self.T - 1
    
    def __getitem__(self, idx):
        x_curr = torch.from_numpy(self.x[idx])
        x_next = torch.from_numpy(self.x[idx + 1])
        dt = torch.tensor(self.dt_array[idx], dtype=torch.float32)
        t_curr = self.t[idx]
        step_curr = self.step[idx]
        
        return {
            "x": x_curr,           # (2,) current position
            "x_next": x_next,      # (2,) next position
            "dt": dt,              # scalar time interval
            "t": t_curr,
            "step": step_curr,
        }
