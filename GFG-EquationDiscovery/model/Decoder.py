"""
2D Circle ODE Decoder
Input dimension: coor_dim (latent dimension)
Output dimension: 2 (x1, x2)
"""

import torch
import torch.nn as nn


class CircleDecoder(nn.Module):
    """
    2D Circle Decoder: map latent state z back to observation-space coordinates (x1, x2).
    
    Input: (B, coor_dim) latent representation.
    Output: (B, 2) points on the 2D circle.
    """
    
    def __init__(self, coor_dim: int, hidden: tuple = (32, 32), output_dim: int = 2):
        super().__init__()
        self.coor_dim = coor_dim
        self.output_dim = output_dim
        
        layers = []
        d = coor_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.Tanh())
            layers.append(nn.Dropout(0.1))
            d = h
        layers.append(nn.Linear(d, output_dim))  # Output dimension is 2.
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, z):
        """
        z: (B, coor_dim) latent representation.
        return: (B, 2) observation-space coordinates.
        """
        return self.net(z)


def latent_jvp(decoder: nn.Module, z_s: torch.Tensor, z_v: torch.Tensor):
    """
    Compute the decoder Jacobian-vector product with JVP.
    
    This maps latent velocity z_v to observation-space velocity v_x:
    v_x = J_g(z_s) @ z_v, where g is the decoder.
    
    Args:
        decoder: Decoder network.
        z_s: (B, coor_dim) latent position.
        z_v: (B, coor_dim) latent velocity.
    
    Returns:
        v_x: (B, 2) observation-space velocity.
    """
    z_s = z_s.requires_grad_(True)
    _, v_x = torch.autograd.functional.jvp(decoder.net, (z_s,), (z_v,), create_graph=True)
    return v_x
