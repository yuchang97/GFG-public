import torch
import torch.nn as nn
import torch.nn.functional as F
import math, os
import numpy as np

from model.encoder import Encoder
from model.decoder import Decoder
from model.codebook import SoftVectorQuantizer
from tool.loss import *
from torch.utils.data import DataLoader
from model.config import Config


class VeloModel(nn.Module):
    def __init__(self, dataloader: DataLoader, config : Config, device="cpu", cluster_edge=None):
        super(VeloModel, self).__init__()
        self.G = config.config["data"]["num_gene"]
        self.K = config.config["model"]["codebook_size"]
        self.gene_dim = config.config["model"]["gene_dim"]
        hidden_state = config.config["model"]["hidden_state"]
        self.manifold_encoder = Encoder(num_genes=self.G, gene_dim=self.gene_dim, hidden=hidden_state)
        self.velocity_encoder = Encoder(num_genes=self.G, gene_dim=self.gene_dim, hidden=hidden_state)

        self.manifold_codebook = SoftVectorQuantizer(
            num_codes = self.K,
            code_dim = self.gene_dim,
            metric = "euclidean",
            normalize = False
        )
        self.velocity_codebook = SoftVectorQuantizer(
            num_codes = self.K,
            code_dim = self.gene_dim,
            metric = "euclidean",
            normalize = True
        )
        # Decoder outputs a scalar per gene (s or v) -> output_dim=1
        self.decoder = Decoder(latent_dim = self.gene_dim, num_genes=self.G, hidden=hidden_state)

        self.loss_fn = nn.MSELoss()

        self.loss_history = None
        self.dataloader = dataloader
        self.layer_states = dataloader.dataset.layer_states
        self.config = config
        self.device=device

        self.optimizer, self.scheduler = self.create_optimizer()

        self.cluster_edge = cluster_edge

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params}")

    def create_optimizer(self):
        r2r_params = []
        vq_params = []
        for module in [self.manifold_encoder, self.velocity_encoder, self.decoder]:
            r2r_params.extend(module.parameters())

        for module in [self.manifold_codebook, self.velocity_codebook]:
            vq_params.extend(module.parameters())

        param_groups = [
            {'params': r2r_params, 'lr': self.config.config['train']['lr']},
            {'params': vq_params, 'lr': self.config.config['train']['lr']*5},
        ]
        optimizer = torch.optim.Adam(param_groups)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
        return optimizer, scheduler

    def forward(self, inp, predict=False):
        # Input inp: (B, 2 * G)
        z_manifold = self.manifold_encoder(inp, layer_states = self.layer_states)
        z_velocity = self.velocity_encoder(inp, layer_states = self.layer_states)

        # Codebook output: (B, G, K)
        z_s, loss_codebook_s, code_s = self.manifold_codebook(z_manifold) # (B, G, K)
        z_v, loss_codebook_v, code_v = self.velocity_codebook(z_velocity) # (B, G, K)

        # Decoder output: (B, 2 * G), (B, 2 * G)
        z_s_flatten = z_s.reshape(-1, z_s.size(-1))  # (B*G, K)
        z_v_flatten = z_v.reshape(-1, z_v.size(-1))  # (B*G, K)

        x_hat, v_x, losses = self.decoder(
            z_s_flatten,
            z_v_flatten,
            x_obs = inp,
            layer_states = self.layer_states,
            nonneg="penalty"
        ) # x_hat: (B, 2 * G), v_x: (B, 2 * G)

        losses = [losses, loss_codebook_s, loss_codebook_v]

        code_use = [code_s, code_v]

        return x_hat, v_x, losses, code_use, z_manifold

    def compute_dynamic_adj(self, z, k=10, sigma=1.0):
        """
        z: (B, G, D), latent space representation
        Returns dynamic adjacency matrix (B, B)
        """
        z = z.max(dim=1)[0]
        dist = torch.cdist(z, z)  # (B, B)

        # kNN mask
        _, topk_idx = torch.topk(dist, k=k, largest=False, dim=1)  # (B, k)
        adj = torch.zeros_like(dist).scatter_(1, topk_idx, 1)
        adj = adj + adj.t()  # symmetrize
        adj = torch.clamp(adj, 0, 1)

        # Gaussian kernel weights
        sim = torch.exp(-dist / (2 * sigma ** 2))
        adj = adj * sim
        return adj

    def fit(
        self,
        adjacency_matrices=None,
        adjacency_matrix=None,
        device="cpu",
        save_path="checkpoint",
    ):
        self.device = device
        self.to(device)
        self.train()
        os.makedirs(save_path, exist_ok=True)

        if adjacency_matrices is None and adjacency_matrix is None:
            raise ValueError("Either adjacency_matrices or adjacency_matrix must be provided.")

        num_epochs = self.config.config["train"]["num_epochs"]
        batch_counter = 0
        best_loss = float('inf')

        self.config.clear_history()

        # V4: warmup epochs for graph-based losses (smooth, align)
        warmup_epochs = 3

        for epoch in range(num_epochs):
            # V4: linear warmup factor: epoch 0->0, 1->1/3, 2->2/3, 3+->1
            warmup_factor = min(1.0, epoch / warmup_epochs)
            # Per-epoch loss statistics
            epoch_loss_dict = {
                "loss_ode": 0.0,
                "loss_s": 0.0,
                "loss_u": 0.0,
                "loss_m_vq": 0.0,
                "loss_v_vq": 0.0,
                "loss_smooth": 0.0,
                "loss_align": 0.0,
                "loss_root": 0.0,
            }

            for i, batch in enumerate(self.dataloader):
                if isinstance(batch, (list, tuple)):
                    batch_inputs = batch[0]
                    is_root = batch[1] if len(batch) > 1 else None
                    cell_indices = batch[2] if len(batch) > 2 else None
                else:
                    batch_inputs = batch
                    is_root = None
                    cell_indices = None

                batch = batch_inputs.to(device)

                u_true, s_true = batch[:, :self.G], batch[:, self.G:]
                x_hat, v_x, losses, code_use, z = self(batch)
                if adjacency_matrix is not None:
                    if cell_indices is None:
                        raise ValueError("adjacency_matrix path requires batch cell indices.")
                    if torch.is_tensor(cell_indices):
                        cell_indices = cell_indices.cpu().numpy()
                    sub_adj = adjacency_matrix[cell_indices][:, cell_indices]
                    if hasattr(sub_adj, "toarray"):
                        sub_adj = sub_adj.toarray()
                    adj = torch.tensor(sub_adj, dtype=torch.float32, device=device)
                else:
                    adj = adjacency_matrices[i].to(device)

                # individual losses
                loss_ode = losses[0]["L_ode"]
                loss_m_vq = losses[1]["vq"]
                loss_v_vq = losses[2]["vq"]

                u_pred, s_pred = x_hat[:, :self.G], x_hat[:, self.G:]
                v_u, v_s = v_x[:, :self.G], v_x[:, self.G:]

                loss_s = compute_loss_pred(s_pred, s_true)
                loss_u = compute_loss_pred(u_pred, u_true)
                # Skip graph losses during full warmup (factor==0): saves compute and avoids
                # 0 * NaN = NaN poisoning the total loss.
                if warmup_factor > 0:
                    loss_smooth = (compute_loss_smooth(v_u, adj) + compute_loss_smooth(v_s, adj)) / 2
                    loss_align = (compute_loss_align_pca(v_u, u_true, adj) + compute_loss_align_pca(v_s, s_true, adj)) / 2
                else:
                    loss_smooth = torch.tensor(0.0, device=device)
                    loss_align = torch.tensor(0.0, device=device)

                # V1: Root cell constraint — at root cells, both v_u and v_s should be positive
                if is_root is not None:
                    root_mask = is_root.to(device).bool()
                    if root_mask.any():
                        loss_root = F.relu(-v_u[root_mask]).mean() + F.relu(-v_s[root_mask]).mean()
                    else:
                        loss_root = torch.tensor(0.0, device=device)
                else:
                    loss_root = torch.tensor(0.0, device=device)

                w = self.config.config["train"]["loss_weight"]

                # Aggregate losses
                losses_dict = {
                    "loss_ode": loss_ode,
                    "loss_s": loss_s,
                    "loss_u": loss_u,
                    "loss_m_vq": loss_m_vq,
                    "loss_v_vq": loss_v_vq,
                    "loss_smooth": loss_smooth,
                    "loss_align": loss_align,
                    "loss_root": loss_root,
                }

                # V4: apply warmup factor to graph-based losses only
                effective_w = {
                    k: (warmup_factor * w[k] if k in ("loss_smooth", "loss_align") else w[k])
                    for k in losses_dict
                }
                loss = sum(effective_w[k] * losses_dict[k] for k in losses_dict)

                # NaN guard: skip this step entirely if any non-finite encountered
                if not torch.isfinite(loss):
                    bad = [k for k, v in losses_dict.items() if not torch.isfinite(v).all()]
                    print(f"[NaN guard] epoch {epoch} batch {i} skipped. Non-finite losses: {bad}")
                    self.optimizer.zero_grad(set_to_none=True)
                    del loss, losses_dict, x_hat, v_x, losses, code_use, z
                    torch.cuda.empty_cache()
                    continue

                # Update epoch summary
                for k, v in losses_dict.items():
                    epoch_loss_dict[k] += v.item()

                # optimize
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
                self.optimizer.step()

            # Epoch average loss
            num_batches = len(self.dataloader)
            for k in epoch_loss_dict:
                epoch_loss_dict[k] /= num_batches
                self.config.history[k].append(epoch_loss_dict[k])

            avg_loss = sum(epoch_loss_dict[k] * w[k] for k in epoch_loss_dict)

            print(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.8f}")

            # Early stop
            if self.config.config["train"]["early_stop"] and \
            avg_loss + self.config.config["train"]["stop_width"] > best_loss:
                print(f"Early stopping at epoch {epoch+1}")
                break
            else:
                best_loss = min(best_loss, avg_loss)

            self.scheduler.step()

        if save_path:
            self.save_model(f"{save_path}/final.pth")

    def fit_manifold_only(self, adjacency_matrices, device="cpu"):
        self.to(device)
        self.train()

        # Freeze velocity branch
        for p in self.velocity_encoder.parameters():
            p.requires_grad = False
        for p in self.velocity_codebook.parameters():
            p.requires_grad = False

        num_epochs = self.config.config["train"]["num_epochs"]
        w = self.config.config["train"]["loss_weight"]

        for epoch in range(num_epochs):
            total_loss = 0.0

            for i, batch in enumerate(self.dataloader):
                batch, _ = batch
                batch = batch.to(device)

                u_true, s_true = batch[:, :self.G], batch[:, self.G:]

                x_hat, v_x, losses, _, _ = self(batch)

                # Only manifold-related losses
                loss_ode = losses[0]["L_ode"]
                loss_m_vq = losses[1]["vq"]

                u_pred, s_pred = x_hat[:, :self.G], x_hat[:, self.G:]

                loss_s = compute_loss_pred(s_pred, s_true)
                loss_u = compute_loss_pred(u_pred, u_true)

                loss = (
                    w["loss_ode"] * loss_ode +
                    w["loss_s"] * loss_s +
                    w["loss_u"] * loss_u +
                    w["loss_m_vq"] * loss_m_vq
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item()

            print(f"[Manifold Only] Epoch {epoch+1} | Loss: {total_loss:.6f}")

        for p in self.parameters():
            p.requires_grad = True

    def fit_velocity_only(self, adjacency_matrices, device="cpu"):
        self.to(device)
        self.train()

        # Freeze manifold branch
        for p in self.manifold_encoder.parameters():
            p.requires_grad = False
        for p in self.manifold_codebook.parameters():
            p.requires_grad = False

        num_epochs = self.config.config["train"]["num_epochs"]
        w = self.config.config["train"]["loss_weight"]

        for epoch in range(num_epochs):
            total_loss = 0.0

            for i, batch in enumerate(self.dataloader):
                batch, _ = batch
                batch = batch.to(device)

                u_true, s_true = batch[:, :self.G], batch[:, self.G:]

                x_hat, v_x, losses, _, _ = self(batch)
                adj = adjacency_matrices[i].to(device)

                # velocity-related
                loss_v_vq = losses[2]["vq"]

                v_u, v_s = v_x[:, :self.G], v_x[:, self.G:]

                loss_smooth = (
                    compute_loss_smooth(v_u, adj) +
                    compute_loss_smooth(v_s, adj)
                ) / 2

                loss_align = (
                    compute_loss_align_pca(v_u, u_true, adj) +
                    compute_loss_align_pca(v_s, s_true, adj)
                ) / 2

                loss = (
                    w["loss_v_vq"] * loss_v_vq +
                    w["loss_smooth"] * loss_smooth +
                    w["loss_align"] * loss_align
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item()

            print(f"[Velocity Only] Epoch {epoch+1} | Loss: {total_loss:.6f}")

        for p in self.parameters():
            p.requires_grad = True

    def change_velocity(self, tv):
        """
        tv: (B, G)

        Returns:
            v: (B, G)
        """
        # Positive absolute max
        pos_max = tv.clamp(min=0).abs().max(dim=1, keepdim=True)[0]  # (B,1)

        # Negative absolute max
        neg_max = tv.clamp(max=0).abs().max(dim=1, keepdim=True)[0]  # (B,1)

        # Whether to flip
        flip_mask = (neg_max > pos_max).float()  # (B,1)

        # Flip or not
        v = tv * (1 - 2 * flip_mask)

        return v

    def maybe_flip_sign(self, tv_x, r=1.0, eps=1e-8):
        """
        Decide whether to flip the sign of tv_x based on positive/negative absolute max.
        """
        # Positive max
        pos_mask = tv_x > 0
        if pos_mask.any():
            pos_max = tv_x[pos_mask].max()
        else:
            pos_max = torch.tensor(0.0, device=tv_x.device)

        # Negative absolute max
        neg_mask = tv_x < 0
        if neg_mask.any():
            neg_max = tv_x[neg_mask].abs().max()
        else:
            neg_max = torch.tensor(0.0, device=tv_x.device)

        # Decide whether to flip
        if neg_max > r * (pos_max + eps):
            tv_x = -tv_x

        return tv_x

    @torch.no_grad()
    def predict(self, batch, align=False, device='cpu'):
        self.eval()
        batch = batch.to(device)
        x_hat, tv_x, *_  = self(batch)
        tv_x = self.maybe_flip_sign(tv_x, r=2.0)
        if align:
            return x_hat.cpu(), self.change_velocity(tv_x).cpu()
        else:
            return x_hat.cpu(), tv_x.cpu()

    @torch.no_grad()
    def get_latent(self, batch, device='cpu'):
        self.eval()
        batch = batch.to(device)

        z = self.manifold_encoder(batch)  # (B, G, D)
        z_flat = z.flatten(1)  # (B, G, D) -> (B, G*D)
        return z_flat.cpu()

    @torch.no_grad()
    def get_codebook_usage(self):
        self.eval()
        m_counts = None  # manifold codebook usage counts
        v_counts = None  # velocity codebook usage counts
        for batch in self.dataloader:
            batch, _ = batch
            batch = batch.to(next(self.parameters()).device)  # (B, G, 2)

            _, _, _, code_use, _ = self(batch)
            code_s, code_v = code_use

            # Flatten to (B*G,)
            code_s = code_s.reshape(-1)
            code_v = code_v.reshape(-1)

            # Count usage
            if m_counts is None:
                m_counts = torch.bincount(code_s, minlength=self.K).to(torch.float32)
                v_counts = torch.bincount(code_v, minlength=self.K).to(torch.float32)
            else:
                m_counts += torch.bincount(code_s, minlength=self.K).to(torch.float32)
                v_counts += torch.bincount(code_v, minlength=self.K).to(torch.float32)

        # Convert to frequency (probability distribution)
        m_usage = m_counts / m_counts.sum()
        v_usage = v_counts / v_counts.sum()

        return m_usage, v_usage

    def save_model(self, save_path):
        """Save model parameters to specified path."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        state = {k: v for k, v in self.state_dict().items()
                 if 'total_ops' not in k and 'total_params' not in k}
        torch.save(state, save_path)
        print(f"Model parameters saved to {save_path}")


def compute_flops(model, input_shape):
    import copy
    from thop import profile

    model_copy = copy.deepcopy(model)
    input_tensor = torch.randn(*input_shape).to(next(model_copy.parameters()).device)
    flops, params = profile(model_copy, inputs=(input_tensor,))
    del model_copy

    print(f"FLOPs: {flops}")
    print(f"Parameters: {params}")

    return flops, params
