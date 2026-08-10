"""
trainer_tnpd.py
===============
TNPDTrainer — sliding-window TNPD trainer for the GPS/PPM recipe.

Training data construction matches MetaRL TNPD:
  - Maintain a history buffer of (x, y) batches (window_size = K).
  - Each training step uses the K-1 most recent batches as CONTEXT
    and the current batch as TARGET.
  - Weighted by gamma_window^k (older context gets less weight) via
    a per-pair loss weight applied during the NLL computation.

Acquisition function:
  - Uses last stored (xc, yc) as context to predict μ, σ for candidates.
  - Returns (score, μ, σ) with score = gamma_0*μ + gamma_1*σ.
  - When history is empty, returns near-zero scores to trigger exploration.
"""

import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
from torch.distributions import Normal
from typing import Optional, List, Tuple

from .backbone_tnpd import RiskLearner_tnpd


class TNPDTrainer:
    """
    Sliding-window TNPD trainer.

    Parameters
    ----------
    device         : torch device
    model          : RiskLearner_tnpd instance
    optimizer      : torch optimizer
    window_size    : int   number of history steps K (default 3)
    gamma_window   : float time-decay discount for older context (default 0.7)
    num_samples    : int   MC samples for acquisition (unused in deterministic
                           TNPD, kept for API compatibility; default 30)
    """

    def __init__(
        self,
        device,
        model: RiskLearner_tnpd,
        optimizer,
        window_size:   int   = 3,
        gamma_window:  float = 0.7,
        num_samples:   int   = 30,
    ):
        self.device       = device
        self.model        = model
        self.optimizer    = optimizer
        self.window_size  = max(1, window_size)
        self.gamma_window = gamma_window
        self.num_samples  = num_samples

        # History buffer stores (x, y) tuples already on CPU
        # maxlen = window_size so oldest entry is auto-evicted
        self.history: deque = deque(maxlen=self.window_size)

        self.last_risk_x: Optional[torch.Tensor] = None
        self.last_risk_y: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prep(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Move to device and ensure shape [N, dim]."""
        x = x.float().to(self.device)
        y = y.float().to(self.device)
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        return x, y

    # ------------------------------------------------------------------
    # Train  (one gradient step, sliding-window context–target split)
    # ------------------------------------------------------------------

    def train(
        self,
        Risk_X: torch.Tensor,   # [N, x_dim]  current batch features
        Risk_Y: torch.Tensor,   # [N]          current batch labels
        extra_loss_fn=None,
    ) -> dict:
        """
        Construct context from history, target from current batch,
        compute NLL loss, do one gradient step.

        Data construction (same as MetaRL TNPD):
          - history[-K+1:]  →  context (older, lower gamma weight)
          - current (Risk_X, Risk_Y)  →  target
          - weighted loss: sum_k  gamma^k * NLL(target | context_k)
            where k = distance from current (k=0 nearest)
        """
        x_curr, y_curr = self._prep(Risk_X, Risk_Y)

        # Push current to history buffer
        self.history.append((x_curr.detach().cpu(), y_curr.detach().cpu()))

        # Need at least 2 entries (one context + current target)
        if len(self.history) < 2:
            # Warm-start: self-encode as both context and target
            self.optimizer.zero_grad()
            xc = x_curr.unsqueeze(0)   # [1, N, x_dim]
            yc = y_curr.unsqueeze(0)   # [1, N, 1]
            xt = xc
            dist = self.model(xc, yc, xt, output_type="probabilistic")
            loss = -dist.log_prob(yc).mean()
            loss.backward()
            self.optimizer.step()
            self.last_risk_x = x_curr
            self.last_risk_y = y_curr
            return {"loss": loss.item(), "recon_loss": loss.item(), "kl_loss": 0.0}

        # Build windowed context–target pairs
        self.optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=self.device)

        hist = list(self.history)           # oldest → newest
        # last entry is current (just pushed); use it as target
        # all previous entries form context candidates
        xt_np = hist[-1][0].to(self.device).unsqueeze(0)   # [1, N_tar, x_dim]
        yt_np = hist[-1][1].to(self.device).unsqueeze(0)   # [1, N_tar, 1]

        n_ctx = len(hist) - 1   # number of available context steps
        for k_rev, idx in enumerate(range(n_ctx - 1, -1, -1)):
            # k_rev = 0 means most recent context (highest weight)
            weight = self.gamma_window ** k_rev
            xc_k = hist[idx][0].to(self.device).unsqueeze(0)  # [1, N_ctx, x_dim]
            yc_k = hist[idx][1].to(self.device).unsqueeze(0)  # [1, N_ctx, 1]

            dist = self.model(xc_k, yc_k, xt_np, output_type="probabilistic")
            step_loss = -dist.log_prob(yt_np).mean()
            total_loss = total_loss + weight * step_loss

        total_loss.backward()
        self.optimizer.step()

        self.last_risk_x = x_curr
        self.last_risk_y = y_curr

        return {
            "loss":       total_loss.item(),
            "recon_loss": total_loss.item(),
            "kl_loss":    0.0,
        }

    # ------------------------------------------------------------------
    # Acquisition function
    # ------------------------------------------------------------------

    def acquisition_function(
        self,
        Risk_X_candidate: torch.Tensor,   # [N_cand, x_dim]
        gamma_0: float = 1.0,
        gamma_1: float = 1.0,
        gamma_2: float = 0.0,
        pure_acquisition: bool = False,
        target_value: float = 0.5,
        real_batch_size: Optional[int] = None,
    ):
        """
        Predict μ, σ for each candidate using the most recent context.

        Returns (score, μ, σ) when diversity_type is None / pure_acquisition.
        score = gamma_0 * μ + gamma_1 * σ
        """
        x_cand = Risk_X_candidate.float().to(self.device)
        if x_cand.dim() == 1:
            x_cand = x_cand.unsqueeze(-1)
        N = x_cand.shape[0]

        # No history yet → return near-zero scores to encourage exploration
        if len(self.history) == 0 or self.last_risk_x is None:
            zeros = torch.zeros(N, 1, device=self.device)
            return zeros, zeros, zeros

        # Use most recent context
        xc = self.last_risk_x.unsqueeze(0).to(self.device)  # [1, N_ctx, x_dim]
        yc = self.last_risk_y.unsqueeze(0).to(self.device)  # [1, N_ctx, 1]
        xt = x_cand.unsqueeze(0)                             # [1, N_cand, x_dim]

        self.model.eval()
        with torch.no_grad():
            mu, sigma = self.model(xc, yc, xt, output_type="deterministic")
            # mu, sigma: [1, N_cand, y_dim]  → squeeze to [N_cand, 1]
            mu    = mu.squeeze(0)
            sigma = sigma.squeeze(0)

        score = gamma_0 * mu + gamma_1 * sigma
        return score, mu, sigma

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str):
        torch.save({
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history":              list(self.history),
            "last_risk_x":          self.last_risk_x,
            "last_risk_y":          self.last_risk_y,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.history = deque(ckpt.get("history", []), maxlen=self.window_size)
        self.last_risk_x = ckpt.get("last_risk_x")
        self.last_risk_y = ckpt.get("last_risk_y")
        print(f"[TNPDTrainer] Loaded from {path}")
