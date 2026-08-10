"""
backbone_tnpd.py
================
TNP-D (Transformer Neural Process Decoder) backbone for the GPS/PPM recipe.

Architecture (matching MetaRL TNPD):
  - Encoder: MLP per point → cross-attention context aggregation via Transformer
  - Decoder: MLP(context_repr, x_target) → Normal(μ, σ)

The encoder uses a Transformer to aggregate (x_context, y_context) pairs into
a per-target context representation, conditioned on each target x.
The decoder then maps (context_repr, x_target) to a predictive distribution.

Key design choices matching MetaRL:
  - emb_depth : MLP depth for initial (x,y) embedding
  - d_model   : Transformer hidden dim
  - nhead     : number of attention heads
  - num_layers: number of Transformer encoder layers
  - dim_feedforward: FFN width inside Transformer
  - Deterministic path: no z sampling, decoder directly from cross-attention output
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_mlp(dim_in: int, dim_hid: int, dim_out: int, depth: int) -> nn.Sequential:
    """Build a depth-layer MLP with ReLU activations."""
    assert depth >= 1
    if depth == 1:
        return nn.Sequential(nn.Linear(dim_in, dim_out))
    layers = [nn.Linear(dim_in, dim_hid), nn.ReLU(True)]
    for _ in range(depth - 2):
        layers += [nn.Linear(dim_hid, dim_hid), nn.ReLU(True)]
    layers.append(nn.Linear(dim_hid, dim_out))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# TNPD Encoder  (cross-attention: target attends to context)
# ---------------------------------------------------------------------------

class TNPDEncoder(nn.Module):
    """
    Encodes (x_context, y_context) into a context representation,
    then uses cross-attention so each target x_i attends to all context points.

    Input shapes (all [B, N, dim]):
        xc : [B, N_ctx, x_dim]
        yc : [B, N_ctx, y_dim]
        xt : [B, N_tar, x_dim]

    Output:
        ctx_repr : [B, N_tar, d_model]  — per-target context summary
    """

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        d_model: int,
        emb_depth: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.0,
        num_layers: int = 2,
    ):
        super().__init__()
        self.x_dim   = x_dim
        self.y_dim   = y_dim
        self.d_model = d_model

        # Embed (x, y) context pairs
        self.xy_embed = _build_mlp(x_dim + y_dim, d_model, d_model, emb_depth)
        # Embed target x
        self.x_embed  = _build_mlp(x_dim, d_model, d_model, emb_depth)

        # Self-attention over context
        ctx_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.ctx_self_attn = nn.TransformerEncoder(ctx_layer, num_layers=num_layers)

        # Cross-attention: target queries attend to context keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )

    def forward(self, xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """
        xc: [B, N_ctx, x_dim]
        yc: [B, N_ctx, y_dim]
        xt: [B, N_tar, x_dim]
        returns ctx_repr: [B, N_tar, d_model]
        """
        # Embed context pairs
        ctx_in = torch.cat([xc, yc], dim=-1)   # [B, N_ctx, x+y]
        ctx_emb = self.xy_embed(ctx_in)          # [B, N_ctx, d_model]
        ctx_emb = self.ctx_self_attn(ctx_emb)    # [B, N_ctx, d_model]

        # Embed target queries
        tar_emb = self.x_embed(xt)               # [B, N_tar, d_model]

        # Cross attention: targets attend to context
        ctx_repr, _ = self.cross_attn(
            query=tar_emb,
            key=ctx_emb,
            value=ctx_emb,
        )                                        # [B, N_tar, d_model]
        return ctx_repr


# ---------------------------------------------------------------------------
# TNPD Decoder  (deterministic: μ, σ from MLP of ctx_repr + x_target)
# ---------------------------------------------------------------------------

class TNPDDecoder(nn.Module):
    """
    Maps (ctx_repr, x_target) → Normal(μ, σ).

    For acquisition_function calls we return (μ, σ) directly.
    For training we return the Normal distribution.
    """

    def __init__(
        self,
        x_dim: int,
        d_model: int,
        h_dim: int,
        y_dim: int,
        depth: int = 3,
    ):
        super().__init__()
        self.x_dim   = x_dim
        self.d_model = d_model
        self.y_dim   = y_dim

        self.mlp = _build_mlp(d_model + x_dim, h_dim, h_dim, depth)
        self.mu_head    = nn.Linear(h_dim, y_dim)
        self.sigma_head = nn.Linear(h_dim, y_dim)

    def forward(
        self,
        ctx_repr: torch.Tensor,   # [B, N_tar, d_model]
        xt: torch.Tensor,         # [B, N_tar, x_dim]
        output_type: str = "deterministic",
    ):
        """
        output_type:
          "deterministic" → returns (μ, σ)          shapes [B, N_tar, y_dim]
          "probabilistic" → returns Normal(μ, σ)
        """
        inp = torch.cat([ctx_repr, xt], dim=-1)   # [B, N_tar, d_model+x_dim]
        h   = self.mlp(inp)                        # [B, N_tar, h_dim]
        mu  = self.mu_head(h)
        pre_sigma = self.sigma_head(h)
        sigma = 0.1 + 0.9 * F.softplus(pre_sigma)

        if output_type == "deterministic":
            return mu, sigma
        else:
            return Normal(mu, sigma)


# ---------------------------------------------------------------------------
# Full TNPD model
# ---------------------------------------------------------------------------

class RiskLearner_tnpd(nn.Module):
    """
    Full TNPD model (Transformer Neural Process – Deterministic).

    External API matches MetaRL's RiskLearner_tnpd:
      forward(xc, yc, xt, z=None, output_type) → dist or (mu, sigma)
      predict(xc, yc, xt)                       → Normal dist (for training NLL)

    For use in GPS/PPM:
      - x_dim  : embedding dimension of prompt features (e.g. 1024)
      - y_dim  : 1  (scalar reward)
      - h_dim  : decoder MLP hidden width
      - d_model: Transformer hidden dim
    """

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        h_dim: int = 256,
        d_model: int = 64,
        emb_depth: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.0,
        num_layers: int = 2,
    ):
        super().__init__()
        self.x_dim   = x_dim
        self.y_dim   = y_dim
        self.d_model = d_model

        self.encoder = TNPDEncoder(
            x_dim=x_dim, y_dim=y_dim,
            d_model=d_model, emb_depth=emb_depth,
            nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, num_layers=num_layers,
        )
        self.decoder = TNPDDecoder(
            x_dim=x_dim, d_model=d_model,
            h_dim=h_dim, y_dim=y_dim,
        )

    def forward(
        self,
        xc: torch.Tensor,
        yc: torch.Tensor,
        xt: torch.Tensor,
        z=None,
        output_type: str = "probabilistic",
    ):
        """
        xc : [B, N_ctx, x_dim]
        yc : [B, N_ctx, y_dim]
        xt : [B, N_tar, x_dim]
        """
        ctx_repr = self.encoder(xc, yc, xt)
        return self.decoder(ctx_repr, xt, output_type)

    def predict(
        self,
        xc: torch.Tensor,
        yc: torch.Tensor,
        xt: torch.Tensor,
    ) -> Normal:
        """Return Normal(μ, σ) for NLL training loss."""
        ctx_repr = self.encoder(xc, yc, xt)
        return self.decoder(ctx_repr, xt, output_type="probabilistic")
