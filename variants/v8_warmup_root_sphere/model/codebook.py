import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SoftVectorQuantizer(nn.Module):
    """
    Soft VQ module:
      - Uses softmax(-dist / tau) for soft assignment
      - Trainable codebook (nn.Parameter)
      - Includes commit loss + entropy regularization
    """
    def __init__(self, num_codes: int, code_dim: int,
                 beta: float = 1.0, gamma: float = 1.0,
                 init_scale: float = 1.0, tau: float = 1.0,
                 metric: str = "euclidean", normalize: bool = False):
        super().__init__()
        self.K = num_codes
        self.D = code_dim
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.metric = metric
        self.normalize = normalize

        # V8 (= V7 + V3): Deterministic sinusoidal codebook init (seed-independent).
        # Positional-encoding style; assumes D even (D=8 default).
        positions = torch.arange(self.K).unsqueeze(1).float()  # (K, 1)
        div_term = torch.exp(
            torch.arange(0, self.D, 2).float() * (-math.log(10000.0) / self.D)
        )  # (D/2,)
        embed = torch.zeros(self.K, self.D)
        embed[:, 0::2] = torch.sin(positions * div_term)
        embed[:, 1::2] = torch.cos(positions * div_term)
        embed = embed * init_scale
        self.embedding = nn.Parameter(embed)  # (K, D)

    def _perplexity(self, probs):
        # probs: (N, K)
        avg_probs = probs.mean(dim=0) + 1e-10
        entropy = -(avg_probs * avg_probs.log()).sum()
        return torch.exp(entropy)

    def forward(self, z):
        """
        z : (B, G, D) shared codebook
        """
        B, G, D = z.shape
        assert D == self.D

        z_flat = z.view(-1, D)   # (N, D), N = B*G
        E = self.embedding       # (K, D)

        # -------- distance computation --------
        if self.metric == "cosine":
            z_n = F.normalize(z_flat, dim=-1)
            e_n = F.normalize(E, dim=-1)
            logits = z_n @ e_n.t()   # (N, K)
            probs = F.softmax(logits / self.tau, dim=-1)
        else:  # euclidean
            z_sq = (z_flat ** 2).sum(dim=1, keepdim=True)  # (N, 1)
            e_sq = (E ** 2).sum(dim=1, keepdim=True).t()   # (1, K)
            dist = z_sq + e_sq - 2 * (z_flat @ E.t())      # (N, K)
            probs = F.softmax(-dist / self.tau, dim=-1)

        # -------- quantized vector --------
        z_q_flat = probs @ E   # (N, D)
        z_q = z_q_flat.view(B, G, D)

        # -------- losses --------
        commitment_loss = F.mse_loss(z_flat, z_q_flat.detach())
        # entropy regularization
        avg_probs = probs.mean(dim=0)  # (K,)
        entropy = -(avg_probs * (avg_probs + 1e-10).log()).sum()
        max_entropy = torch.log(torch.tensor(self.K, dtype=z.dtype, device=z.device))
        entropy_loss = max_entropy - entropy

        vq_loss = self.beta * commitment_loss + self.gamma * entropy_loss

        ppl = self._perplexity(probs)
        loss_dict = {"vq": vq_loss, "commit": commitment_loss, "perplexity": ppl}

        # argmax indices (for analysis only, does not affect training)
        codes = torch.argmax(probs, dim=1).view(B, G)

        return z_q, loss_dict, codes
