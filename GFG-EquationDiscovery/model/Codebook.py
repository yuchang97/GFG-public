import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftVectorQuantizer(nn.Module):
    """
    Soft VQ used by the GFG-EquationDiscovery model.

    Input z has shape (B, G, D). The module computes soft assignments over a
    trainable codebook and returns the quantized vectors, VQ losses, and the
    most likely code indices.
    """

    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        beta: float = 1.0,
        gamma: float = 1.0,
        init_scale: float = 1.0,
        tau: float = 1.0,
        metric: str = "euclidean",
        normalize: bool = False,
    ):
        super().__init__()
        self.K = num_codes
        self.D = code_dim
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.metric = metric
        self.normalize = normalize

        embed = torch.randn(self.K, self.D) * init_scale
        self.embedding = nn.Parameter(embed)

    def _perplexity(self, probs):
        avg_probs = probs.mean(dim=0) + 1e-10
        entropy = -(avg_probs * avg_probs.log()).sum()
        return torch.exp(entropy)

    def forward(self, z):
        B, G, D = z.shape
        assert D == self.D

        z_flat = z.view(-1, D)
        E = self.embedding

        if self.metric == "cosine":
            z_n = F.normalize(z_flat, dim=-1)
            e_n = F.normalize(E, dim=-1)
            logits = z_n @ e_n.t()
            probs = F.softmax(logits / self.tau, dim=-1)
        else:
            z_sq = (z_flat ** 2).sum(dim=1, keepdim=True)
            e_sq = (E ** 2).sum(dim=1, keepdim=True).t()
            dist = z_sq + e_sq - 2 * (z_flat @ E.t())
            probs = F.softmax(-dist / self.tau, dim=-1)

        z_q_flat = probs @ E
        z_q = z_q_flat.view(B, G, D)

        commitment_loss = F.mse_loss(z_flat, z_q_flat.detach())
        avg_probs = probs.mean(dim=0)
        entropy = -(avg_probs * (avg_probs + 1e-10).log()).sum()
        max_entropy = torch.log(torch.tensor(self.K, dtype=z.dtype, device=z.device))
        entropy_loss = max_entropy - entropy

        vq_loss = self.beta * commitment_loss + self.gamma * entropy_loss
        ppl = self._perplexity(probs)
        loss_dict = {"vq": vq_loss, "commit": commitment_loss, "perplexity": ppl}

        codes = torch.argmax(probs, dim=1).view(B, G)
        return z_q, loss_dict, codes
