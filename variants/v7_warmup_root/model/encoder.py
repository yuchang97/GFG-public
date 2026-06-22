import torch
import torch.nn as nn
import torch.nn.functional as F
from tool.utils import z_score

class Encoder(nn.Module):
    def __init__(self, num_genes: int, gene_dim: int, hidden=(256, 256)):
        super().__init__()

        self.gene_dim = gene_dim
        self.num_genes = num_genes

        layers, d = [], 2
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(0.2))
            d = h
        layers += [nn.Linear(d, gene_dim)]
        self.net = nn.Sequential(*layers)

        # Self-attention layer (operates on gene dimension)
        self.attention_layer = nn.TransformerEncoderLayer(
            d_model=gene_dim,
            nhead=4,
            dim_feedforward=gene_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.attention = nn.TransformerEncoder(self.attention_layer, num_layers=1)

    def forward(self, x, layer_states=None):
        # x: (B, 2 * G)

        B, twoG = x.shape
        G = twoG // 2

        # Split unspliced and spliced
        u, s = x.split(G, dim=1)

        if layer_states is not None:
            u = z_score(u, layer_states["unspliced"]["mean"], layer_states["unspliced"]["std"])
            s = z_score(s, layer_states["spliced"]["mean"], layer_states["spliced"]["std"])

        # Stack into (B, G, 2)
        x = torch.stack((u, s), dim=-1).reshape(-1, 2)

        # Reshape back to (B, G, D)
        z = self.net(x).reshape(B, G, self.gene_dim)

        z = self.attention(z)  # (B, G, D), genes interact with each other

        return z
