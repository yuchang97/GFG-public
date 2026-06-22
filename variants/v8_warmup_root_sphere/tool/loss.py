import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

def tangent_alignment_loss(E_m, E_v):
    E_m = F.normalize(E_m, dim=1)
    E_v = F.normalize(E_v, dim=1)
    dot = F.cosine_similarity(E_m, E_v, dim=1)
    return (dot ** 2).mean()

def entropy_uniform_loss(probs, eps=1e-6):
    mean_probs_per_gene = probs.mean(dim=0)  # (G, K)
    uniform = torch.full_like(mean_probs_per_gene, 1.0 / mean_probs_per_gene.size(-1))
    kl = F.kl_div((mean_probs_per_gene + eps).log(), uniform, reduction='none').sum(dim=1)
    return kl.mean()

def balanced_entropy_loss(probs, eps=1e-6):
    mean_probs_per_gene = probs.mean(dim=0)
    entropy = -(mean_probs_per_gene * (mean_probs_per_gene + eps).log()).sum(dim=1).mean()
    per_sample_entropy = -(probs * (probs + eps).log()).sum(dim=-1).mean()
    return (entropy - per_sample_entropy) ** 2

def compute_loss_pred(pred, target):
    return F.mse_loss(pred, target)

def compute_loss_smooth(v_pred, adj, eps=1e-8):
    if v_pred.dim() == 3:
        v = v_pred.squeeze(-1)
    else:
        v = v_pred
    v_norm = v / (v.norm(dim=1, keepdim=True) + eps)  # (B, G)
    cos_sim = v_norm @ v_norm.T
    loss = (adj * (1 - cos_sim)).sum() / (adj.sum() + eps)
    return loss

def compute_loss_align(v_pred, x_true, adj, abs=True, eps=1e-10):
    """
    v_pred: (B, G)
    x_true: (B, G)
    adj: (B, B)

    For each edge (i,j), compute cosine similarity:
        cos( v_pred[i],  s_true[j] - s_true[i] )
    """
    # Get neighbor pairs (i, j)
    i, j = adj.nonzero(as_tuple=True)
    # Get vectors for nodes i, j
    v_i = v_pred[i]           # (E, G)
    ds  = x_true[j] - x_true[i]  # (E, G)

    # Cosine similarity
    cosi = F.cosine_similarity(v_i, ds, dim=1, eps=eps)  # (E,)

    if abs:
        loss = 1 - cosi.abs()
    else:
        loss = 1 - cosi
    return loss.mean()

def compute_loss_align_pca(v_pred, x_true, adj, abs=False, pcs=2, eps=1e-10):
    """
    v_pred: (B, G)
    x_true: (B, G)
    adj: (B, B)

    PCA projection for better convergence in high dimensions.
    """

    # ====== Get PCA projection matrix from x_true ======
    # Center to stabilize SVD; sparse / near-zero batches (e.g. DG) can yield NaN V otherwise.
    x_centered = x_true - x_true.mean(dim=0, keepdim=True)
    try:
        U, S, V = torch.pca_lowrank(x_centered, q=pcs)   # V: (G, pcs)
    except Exception:
        return torch.tensor(0.0, device=v_pred.device, requires_grad=True)
    if not torch.isfinite(V).all():
        # Degenerate batch (rank-deficient u/s): contribute zero loss for this batch.
        return torch.tensor(0.0, device=v_pred.device, requires_grad=True)

    # ====== Project to low-dimensional space ======
    x_pca = x_centered @ V                      # (B, pcs)
    v_pca = v_pred @ V                          # (B, pcs)

    # ====== Get neighbor pairs (i, j) ======
    i, j = adj.nonzero(as_tuple=True)

    v_i = v_pca[i]              # (E, pcs)
    ds  = x_pca[j] - x_pca[i]   # (E, pcs)

    # ====== Compute cosine alignment loss ======
    cosi = F.cosine_similarity(v_i, ds, dim=1, eps=eps)

    if abs:
        loss = 1 - cosi.abs()
    else:
        loss = 1 - cosi

    return loss.mean()
