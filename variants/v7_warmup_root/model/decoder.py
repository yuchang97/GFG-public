import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from tool.utils import re_z_score

# ------------------------------
# 1) State decoder g_psi: z_s -> x=(u,s)
# ------------------------------
class BaseDecoder(nn.Module):
    def __init__(self, latent_dim: int, num_genes: int, hidden=(256, 256)):
        super().__init__()
        layers = []
        d = latent_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(0.2))
            d = h
        # Output 2 dimensions, corresponding to (u, s)
        layers += [nn.Linear(d, 2)]
        self.net = nn.Sequential(*layers)
        self.num_genes = num_genes

    def forward(self, z_s):
        # z_s: (B * G, K)
        x = self.net(z_s)             # (B*G, 2)
        return x

# ----------------------------------------
# 2) NTPL: v_x = J_g(z_s) @ z_v  (JVP implementation)
# ----------------------------------------
def ntpl_jvp(decoder: nn.Module, z_s: torch.Tensor, z_v: torch.Tensor):
    """
    decoder: StateDecoder (or any g(z))
    z_s: (B, d)
    z_v: (B, d) latent velocity as tangent direction
    return:
      v_x: (B, 2G) tangent velocity in observation space
    """
    z_s = z_s.requires_grad_(True)
    _, v_x = torch.autograd.functional.jvp(decoder.net, (z_s,), (z_v,), create_graph=True)

    return v_x  # (B, 2G)

# ---------------------------------------------------
# 3) ODE minimum residual (without explicitly learning alpha,beta,gamma)
# ---------------------------------------------------
def ode_min_residual_loss(u, s, v_u, v_s, lam: float = 1e-3, lam_nonneg: float = 1e-3,
                          mask: Optional[torch.Tensor] = None,
                          nonneg: str = "penalty"):
    """
    RNA velocity dynamics model minimum residual closed-form loss function.
    --------------------------------------------------------

    Parameters
    ----------
    u : torch.Tensor, shape (B, G)
        Unspliced RNA expression matrix.
        B = number of cells, G = number of genes.
    s : torch.Tensor, shape (B, G)
        Spliced RNA expression matrix.
    v_u : torch.Tensor, shape (B, G)
        Observed velocity of unspliced RNA (du/dt).
    v_s : torch.Tensor, shape (B, G)
        Observed velocity of spliced RNA (ds/dt).

    lam : float, default 1e-3
        Ridge regression regularization lambda for stabilizing matrix solve.

    lam_nonneg : float, default 1e-3
        Coefficient for negative rate penalty when nonneg="penalty".

    mask : torch.Tensor or None, shape (B, G), default None
        Valid data mask for excluding invalid cells or specific gene positions.

    nonneg : str, default "penalty"
        Controls non-negativity constraint on rate parameters (alpha, beta, gamma):
            - "none"     : no constraint;
            - "clamp"    : clamp negative values to 0;
            - "softplus" : use softplus activation;
            - "penalty"  : add penalty for negative values.

    Returns
    -------
    loss : torch.Tensor
        Scalar loss value (residual sum of squares + negative penalty).

    aux : dict
        Dictionary of intermediate variables for debugging/visualization.
    """
    assert u.shape == s.shape == v_u.shape == v_s.shape
    B, G = u.shape
    device, dtype = u.device, u.dtype

    # Construct A = M^T M + lam I, b = M^T v  (vectorized)
    # M = [[1, -u, 0], [0, u, -s]]
    a11 = torch.ones_like(u)
    a12 = -u
    a13 = torch.zeros_like(u)
    a22 = 2 * (u ** 2)
    a23 = -(u * s)
    a33 = (s ** 2)

    A = torch.stack([
        torch.stack([a11, a12, a13], dim=-1),
        torch.stack([a12, a22, a23], dim=-1),
        torch.stack([a13, a23, a33], dim=-1),
    ], dim=-2)  # (B, G, 3, 3)

    eye = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
    A = A + lam * eye

    # b = [v_u, u*(v_s - v_u), -s*v_s]^T
    b1 = v_u
    b2 = u * (v_s - v_u)
    b3 = -s * v_s
    b = torch.stack([b1, b2, b3], dim=-1).unsqueeze(-1)  # (B,G,3,1)

    # Solve for theta* (differentiable)
    theta = torch.linalg.solve(A, b).squeeze(-1)  # (B,G,3)
    alpha, beta, gamma = theta.unbind(dim=-1)

    if nonneg == "clamp":
        alpha = torch.clamp(alpha, min=0.0)
        beta = torch.clamp(beta, min=0.0)
        gamma = torch.clamp(gamma, min=0.0)
    elif nonneg == "softplus":
        alpha = F.softplus(alpha)
        beta = F.softplus(beta)
        gamma = F.softplus(gamma)
    elif nonneg == "penalty":
        penalty = (F.relu(-alpha) + F.relu(-beta) + F.relu(-gamma)).mean() * lam_nonneg

    # Projected ODE velocity from M theta*
    Mu = alpha - beta * u           # (B,G)
    Ms = beta * u - gamma * s       # (B,G)

    # Residuals
    ru = v_u - Mu
    rs = v_s - Ms
    r2 = ru.pow(2) + rs.pow(2)


    if mask is not None:
        r2 = r2 * mask

    if nonneg == "penalty":
        loss = r2.mean() + penalty
    else:
        loss = r2.mean()
    aux = {"alpha": alpha, "beta": beta, "gamma": gamma, "Mu": Mu, "Ms": Ms, "r2": r2}
    return loss, aux

def split_us(x, G):
    ''' x: (B*G, 2) '''
    B = x.shape[0] // G
    x = x.view(B, G, 2)
    u = x[:, :, 0]       # (B, G)
    s = x[:, :, 1]       # (B, G)

    return u, s

# ---------------------------------------------------
# 4) Integrated module: decoder + NTPL + ODE residual
# ---------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, latent_dim: int, num_genes: int, hidden=(256, 256)):
        super().__init__()
        self.statedecoder = BaseDecoder(latent_dim, num_genes, hidden)
        self.num_genes = num_genes

    def forward(self, z_s, z_v, x_obs=None,
                use_recon_for_ode: bool = False,
                lam: float = 1e-3,
                mask: Optional[torch.Tensor] = None,
                nonneg: str = "penalty", layer_states=None,
                use_two_decoder=False):
        """
        Inputs:
        - z_s: state latent variable (B * G, K)
        - z_v: velocity latent variable (B * G, K) as tangent direction for NTPL
        - x_obs: (optional) observed (u,s) concatenation for ODE constraint
        Outputs:
        - x_hat: reconstructed (u_hat, s_hat) concatenation
        - v_x:   observation space velocity (v_u, v_s) concatenation
        - losses: dict containing L_ode and intermediate quantities
        """
        # 1) Decode state
        x_hat = self.statedecoder(z_s)  # (B*G, 2)
        u_hat, s_hat = split_us(x_hat, self.num_genes)
        if layer_states is not None:
            u_hat = re_z_score(u_hat, layer_states["unspliced"]["mean"], layer_states["unspliced"]["std"])
            s_hat = re_z_score(s_hat, layer_states["spliced"]["mean"], layer_states["spliced"]["std"])
        x_hat = torch.cat([u_hat, s_hat], dim=1)

        # 2) NTPL: compute observation space velocity
        v_x = ntpl_jvp(self.statedecoder, z_s, z_v)

        v_u, v_s = split_us(v_x, self.num_genes)
        if layer_states is not None:
            v_u = re_z_score(v_u, layer_states["unspliced"]["mean"] * 0, layer_states["unspliced"]["std"])
            v_s = re_z_score(v_s, layer_states["spliced"]["mean"] * 0, layer_states["spliced"]["std"])
        v_x = torch.cat([v_u, v_s], dim=1)

        # 3) Choose (u,s) source for ODE residual: observed or reconstructed
        if (x_obs is not None) and (not use_recon_for_ode):
            u, s = torch.chunk(x_obs, 2, dim=-1)
        else:
            u, s = u_hat, s_hat

        # 4) Compute ODE minimum residual
        L_ode, aux = ode_min_residual_loss(u, s, v_u, v_s, lam=lam, mask=mask, nonneg=nonneg)

        losses = {"L_ode": L_ode, **aux}

        return x_hat, v_x, losses
