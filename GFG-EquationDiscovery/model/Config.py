"""2D Circle ODE configuration."""

import torch
import random
import numpy as np


class CircleConfig:
    """
    Configuration for the 2D Circle ODE task.
    
    Supports data with non-uniform time intervals.
    """
    
    def __init__(self, adata=None, seed=None):
        self.config = {
            "data": {
                "num_state": 2,           # State dimension, fixed to 2.
                "num_steps": None,        # Number of time steps.
                "dt": None,               # Time step, if the data are uniformly sampled.
                "system": "circle_rotation",
                "omega": 1.0,             # Angular velocity of the circular motion.
            },
            "model": {
                "coor_dim": 2,            # Latent-space dimension.
                "hidden_state": (32, 32), # Encoder/decoder hidden layers.
                "device": "cuda:0",
            },
            "train": {
                "seed": 0,
                "num_epochs": 200,
                "batch_size": 64,
                "lr": 1e-3,
                "train_frac": 0.6,
                "early_stop": False,
                "stop_width": 0.01,
                
                # Loss weights.
                "loss_weight": {
                    "loss_re": 1.0,           # Reconstruction loss.
                    "loss_latent_rollout": 1.0,  # latent rollout loss
                },
            },
        }
        
        if adata is not None:
            self.update(adata)
        
        if seed is not None:
            self.set_seed(seed)
        
        # Initialize training history.
        self.clear_history()
    
    def update(self, adata):
        """Extract metadata from h5ad."""
        if adata is None:
            return
        
        self.config["data"]["num_steps"] = int(adata.n_obs)
        
        # Time-axis metadata; the data may be non-uniformly sampled.
        dt = adata.uns.get("dt", None)
        if dt is not None:
            self.config["data"]["dt"] = float(dt)
        
        # ODE system parameters.
        omega = adata.uns.get("rhs_kwargs", {}).get("omega", 1.0)
        self.config["data"]["omega"] = float(omega)
    
    def set_seed(self, seed: int):
        """Set random seeds."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def clear_history(self):
        """Clear training history."""
        self.history = {k: [] for k in self.config["train"]["loss_weight"]}
