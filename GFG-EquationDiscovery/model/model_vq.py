"""
2D Circle ODE Model with optional SoftVQ.

This is the VQ model used by the GFG-EquationDiscovery pipeline.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from model.Encoder import CircleEncoder
from model.Decoder import CircleDecoder, latent_jvp
from model.Config import CircleConfig
from model.Codebook import SoftVectorQuantizer


class CircleODEModelVQ(nn.Module):
    """
    2D Circle ODE model with optional VQ.
    
    When use_vq=True, a SoftVQ layer is applied after the encoder output.
    """
    
    def __init__(self, dataloader: DataLoader, config: CircleConfig, device: str = "cpu", use_vq: bool = False):
        super().__init__()
        
        self.coor_dim = config.config["model"]["coor_dim"]
        hidden_state = config.config["model"]["hidden_state"]
        self.use_vq = use_vq
        
        # VQ parameters from config, with defaults when absent.
        self.K = config.config["model"].get("codebook_size", 16)
        self.beta = config.config["model"].get("beta", 1.0)
        self.tau = config.config["model"].get("tau", 1.0)
        self.gamma = config.config["model"].get("gamma", 1.0)
        
        # Encoder: x → z_s, z_v
        self.manifold_encoder = CircleEncoder(
            coor_dim=self.coor_dim, 
            hidden=hidden_state, 
            input_dim=2
        )
        self.velocity_encoder = CircleEncoder(
            coor_dim=self.coor_dim, 
            hidden=hidden_state, 
            input_dim=2
        )
        
        # Optional VQ layers.
        if self.use_vq:
            self.manifold_codebook = SoftVectorQuantizer(
                num_codes=self.K,
                code_dim=self.coor_dim,
                metric="euclidean",
                normalize=False,
                init_scale=1.0,
                tau=self.tau,
                beta=self.beta,
                gamma=self.gamma,
            )
            self.velocity_codebook = SoftVectorQuantizer(
                num_codes=self.K,
                code_dim=self.coor_dim,
                metric="euclidean",
                normalize=False,
                init_scale=1.0,
                tau=self.tau,
                beta=self.beta,
                gamma=self.gamma,
            )
        
        # Decoder: z_s → x_hat
        self.decoder = CircleDecoder(
            coor_dim=self.coor_dim, 
            hidden=hidden_state, 
            output_dim=2
        )
        
        self.loss_fn = nn.MSELoss()
        self.dataloader = dataloader
        self.config = config
        self.device = device
        
        self.optimizer = self._create_optimizer()
    
    def _create_optimizer(self):
        """Create the optimizer."""
        lr = self.config.config["train"]["lr"]
        return torch.optim.Adam(self.parameters(), lr=lr)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (B, 2) observation-space coordinates.
        
        Returns:
            x_hat: (B, 2) reconstructed coordinates.
            z_s: (B, coor_dim) latent position after VQ, when enabled.
            z_v: (B, coor_dim) latent velocity after VQ, when enabled.
            vq_losses: dictionary of VQ losses, when use_vq=True.
        """
        # Encoder
        z_s_raw = self.manifold_encoder(x)  # (B, coor_dim)
        z_v_raw = self.velocity_encoder(x)  # (B, coor_dim)
        
        vq_losses = {}
        
        if self.use_vq:
            # VQ expects (B, G, D); here G=1.
            z_s_raw = z_s_raw.unsqueeze(1)  # (B, 1, coor_dim)
            z_v_raw = z_v_raw.unsqueeze(1)  # (B, 1, coor_dim)
            
            z_s, loss_s, code_s = self.manifold_codebook(z_s_raw)
            z_v, loss_v, code_v = self.velocity_codebook(z_v_raw)
            
            # Restore shape to (B, coor_dim).
            z_s = z_s.squeeze(1)
            z_v = z_v.squeeze(1)
            
            vq_losses = {
                "vq_s": loss_s["vq"],
                "vq_v": loss_v["vq"],
                "ppl_s": loss_s["perplexity"],
                "ppl_v": loss_v["perplexity"],
            }
        else:
            z_s = z_s_raw
            z_v = z_v_raw
        
        # Decoder
        x_hat = self.decoder(z_s)
        
        return x_hat, z_s, z_v, vq_losses
    
    def latent_integrate(self, z_s, z_v, dt, x_next=None, method="euler"):
        """
        Integrate in latent space with the selected method.
        """
        if dt.dim() == 0:
            dt = dt.unsqueeze(0)
        dt = dt.unsqueeze(-1)  # (B, 1)
        
        if method == "euler":
            z_s_next_hat = z_s + dt * z_v
            
        elif method == "rk2":
            z_mid = z_s + 0.5 * dt * z_v
            x_mid = self.decoder(z_mid)
            z_v_mid_raw = self.velocity_encoder(x_mid)
            if self.use_vq:
                z_v_mid_raw = z_v_mid_raw.unsqueeze(1)
                z_v_mid, _, _ = self.velocity_codebook(z_v_mid_raw)
                z_v_mid = z_v_mid.squeeze(1)
            else:
                z_v_mid = z_v_mid_raw
            z_s_next_hat = z_s + dt * z_v_mid
            
        elif method == "rk4":
            k1 = z_v
            
            z_2 = z_s + 0.5 * dt * k1
            x_2 = self.decoder(z_2)
            k2_raw = self.velocity_encoder(x_2)
            if self.use_vq:
                k2_raw = k2_raw.unsqueeze(1)
                k2, _, _ = self.velocity_codebook(k2_raw)
                k2 = k2.squeeze(1)
            else:
                k2 = k2_raw
            
            z_3 = z_s + 0.5 * dt * k2
            x_3 = self.decoder(z_3)
            k3_raw = self.velocity_encoder(x_3)
            if self.use_vq:
                k3_raw = k3_raw.unsqueeze(1)
                k3, _, _ = self.velocity_codebook(k3_raw)
                k3 = k3.squeeze(1)
            else:
                k3 = k3_raw
            
            z_4 = z_s + dt * k3
            x_4 = self.decoder(z_4)
            k4_raw = self.velocity_encoder(x_4)
            if self.use_vq:
                k4_raw = k4_raw.unsqueeze(1)
                k4, _, _ = self.velocity_codebook(k4_raw)
                k4 = k4.squeeze(1)
            else:
                k4 = k4_raw
            
            z_s_next_hat = z_s + dt / 6.0 * (k1 + 2*k2 + 2*k3 + k4)
            
        elif method == "trapezoidal":
            if x_next is None:
                raise ValueError("trapezoidal method requires x_next")
            z_v_next_raw = self.velocity_encoder(x_next)
            if self.use_vq:
                z_v_next_raw = z_v_next_raw.unsqueeze(1)
                z_v_next, _, _ = self.velocity_codebook(z_v_next_raw)
                z_v_next = z_v_next.squeeze(1)
            else:
                z_v_next = z_v_next_raw
            z_s_next_hat = z_s + dt * 0.5 * (z_v + z_v_next)
            
        else:
            raise ValueError(f"Unknown integration method: {method}")
        
        return z_s_next_hat
    
    def compute_latent_rollout_loss(self, z_s, z_v, dt, x_next, method="euler"):
        """Compute latent rollout loss."""
        z_s_next_hat = self.latent_integrate(z_s, z_v, dt, x_next=x_next, method=method)
        x_next_hat = self.decoder(z_s_next_hat)
        loss = self.loss_fn(x_next_hat, x_next)
        return loss
    
    def fit(self, device: str = "cpu", save_path: str = None, integration_method: str = None):
        """Train the model."""
        self.device = device
        self.to(device)
        self.train()
        
        num_epochs = self.config.config["train"]["num_epochs"]
        loss_weight = self.config.config["train"]["loss_weight"]
        w_vq = self.config.config["train"]["loss_weight"].get("loss_vq", 1.0)
        
        if integration_method is None:
            integration_method = self.config.config["train"].get("integration_method", "euler")
        self.integration_method = integration_method
        
        pbar = tqdm(total=num_epochs, desc="Training", unit="epoch")
        self.config.clear_history()
        
        best_loss = float("inf")
        
        for epoch in range(num_epochs):
            total_loss = 0.0
            
            for batch in self.dataloader:
                x = batch["x"].to(device)
                x_next = batch["x_next"].to(device)
                dt = batch["dt"].to(device)
                
                # Forward
                x_hat, z_s, z_v, vq_losses = self(x)
                
                # Loss 1: reconstruction loss.
                loss_re = self.loss_fn(x_hat, x)
                
                # Loss 2: Latent rollout loss
                loss_latent_rollout = self.compute_latent_rollout_loss(
                    z_s, z_v, dt, x_next, method=integration_method
                )
                
                # Loss 3: VQ loss, if enabled.
                if self.use_vq:
                    loss_vq = vq_losses["vq_s"] + vq_losses["vq_v"]
                else:
                    loss_vq = torch.tensor(0.0, device=device)
                
                # Total loss.
                loss = (loss_weight["loss_re"] * loss_re + 
                        loss_weight["loss_latent_rollout"] * loss_latent_rollout +
                        w_vq * loss_vq)
                
                # Record training history.
                self.config.history["loss_re"].append(loss_re.item())
                self.config.history["loss_latent_rollout"].append(loss_latent_rollout.item())
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(self.dataloader)
            
            postfix = {
                "loss_re": f"{loss_re.item():.4g}",
                "loss_roll": f"{loss_latent_rollout.item():.4g}",
            }
            if self.use_vq:
                postfix["vq"] = f"{loss_vq.item():.4g}"
                postfix["ppl"] = f"{vq_losses['ppl_s'].item():.1f}/{vq_losses['ppl_v'].item():.1f}"
            
            pbar.set_postfix(postfix)
            pbar.update(1)
            
            # Early stopping
            if self.config.config["train"]["early_stop"]:
                if avg_loss + self.config.config["train"]["stop_width"] > best_loss:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break
            best_loss = min(best_loss, avg_loss)
        
        pbar.close()
        
        if save_path:
            self.save_model(save_path)
    
    def predict(self, x, device: str = None):
        """Predict the velocity field."""
        if device is None:
            device = self.device
        
        self.eval()
        with torch.no_grad():
            x = x.to(device)
            x_hat, z_s, z_v, _ = self(x)
        
        # Compute observation-space velocity with JVP.
        with torch.enable_grad():
            z_s = z_s.detach().requires_grad_(True)
            v_x = latent_jvp(self.decoder, z_s, z_v.detach())
        
        return x_hat, v_x.detach()
    
    def compute_velocity_mse(self, dataloader, omega: float = 1.0, device: str = None):
        """Compute velocity-field MSE."""
        if device is None:
            device = self.device
        
        self.eval()
        
        all_v_pred = []
        all_v_true = []
        
        for batch in dataloader:
            x = batch["x"].to(device)
            
            with torch.no_grad():
                x_hat, z_s, z_v, _ = self(x)
            
            v_true = torch.stack([-omega * x[:, 1], omega * x[:, 0]], dim=1)
            all_v_true.append(v_true)
            
            z_s = z_s.detach().requires_grad_(True)
            z_v = z_v.detach()
            with torch.enable_grad():
                v_pred = latent_jvp(self.decoder, z_s, z_v)
            all_v_pred.append(v_pred.detach())
        
        v_pred = torch.cat(all_v_pred, dim=0)
        v_true = torch.cat(all_v_true, dim=0)
        
        mse = ((v_pred - v_true)**2).mean().item()
        v_norm_mean = v_pred.norm(dim=1).mean().item()
        
        return mse, v_norm_mean
    
    def save_model(self, path: str):
        """Save the model."""
        torch.save(self.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load the model."""
        self.load_state_dict(torch.load(path))
        print(f"Model loaded from {path}")

