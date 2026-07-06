"""
2D Circle ODE Encoder
Input dimension: 2 (x1, x2)
Output dimension: coor_dim (latent dimension)
"""

import torch
import torch.nn as nn


class CircleEncoder(nn.Module):
    """
    2D Circle Encoder: map observation-space coordinates (x1, x2) to latent state z.
    
    Input: (B, 2) points on the 2D circle.
    Output: (B, coor_dim) latent representation.
    """
    
    def __init__(self, coor_dim: int, hidden: tuple = (32, 32), input_dim: int = 2):
        super().__init__()
        self.coor_dim = coor_dim
        self.input_dim = input_dim
        
        layers = []
        d = input_dim  # Input dimension is 2.
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.Tanh())
            layers.append(nn.Dropout(0.1))
            d = h
        layers.append(nn.Linear(d, coor_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        x: (B, 2) observation-space coordinates.
        return: (B, coor_dim) latent representation.
        """
        return self.net(x)
