import pdb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class HistoryTransformerPrior(nn.Module):
    """Transformer-based prior that attends over the last k history steps with decay."""

    def __init__(
        self,
        x_dim,
        y_dim,
        embed_dim,
        z_dim,
        max_history=1,
        num_heads=4,
        num_layers=2,
        ff_multiplier=4,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.embed_dim = embed_dim
        self.z_dim = z_dim
        self.max_history = max(1, max_history)

        self.point_proj = nn.Sequential(
            nn.Linear(x_dim + y_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * ff_multiplier,
            activation="gelu",
            batch_first=True,
            dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_embedding = nn.Parameter(torch.randn(self.max_history, embed_dim))
        self.mu_head = nn.Linear(embed_dim, z_dim)
        self.sigma_head = nn.Linear(embed_dim, z_dim)

    def forward(
        self,
        x_hist,
        y_hist,
        lengths=None,
        padding_mask=None,
        decay_factors=None,
    ):
        if x_hist.dim() == 3:
            x_hist = x_hist.unsqueeze(1)
        if y_hist.dim() == 3:
            y_hist = y_hist.unsqueeze(1)
        # assert x_hist.shape == y_hist.shape, "History tensors must align"

        batch_size, steps, max_seq, _ = x_hist.shape
        seq = torch.cat((x_hist, y_hist), dim=-1)
        proj = self.point_proj(seq)

        if lengths is None:
            step_tokens = proj.mean(dim=2)
            inferred_lengths = torch.full((batch_size, steps), max_seq, device=proj.device, dtype=torch.long)
        else:
            lengths = lengths.to(proj.device)
            max_seq_range = torch.arange(max_seq, device=proj.device).view(1, 1, max_seq)
            mask = max_seq_range < lengths.unsqueeze(-1)
            mask = mask.unsqueeze(-1).float()
            masked_proj = proj * mask
            denom = lengths.clamp(min=1).unsqueeze(-1).float()
            step_tokens = masked_proj.sum(dim=2) / denom
            inferred_lengths = lengths

        if padding_mask is None:
            padding_mask = inferred_lengths == 0
        else:
            padding_mask = padding_mask.to(proj.device)

        if decay_factors is not None:
            step_tokens = step_tokens * decay_factors.unsqueeze(-1)

        steps_in_use = step_tokens.size(1)
        pos_emb = self.pos_embedding[:steps_in_use].unsqueeze(0)
        step_tokens = step_tokens + pos_emb

        encoded = self.encoder(step_tokens, src_key_padding_mask=padding_mask)
        valid_lengths = (~padding_mask).sum(dim=1).clamp(min=1)
        gather_idx = valid_lengths - 1
        summary = encoded[torch.arange(batch_size, device=encoded.device), gather_idx]

        mu = self.mu_head(summary)#bs, z_dim
        sigma = 0.1 + 0.9 * torch.sigmoid(self.sigma_head(summary))

        return mu, sigma

class Encoder(nn.Module):
    """Maps an (x_i, y_i) pair to a representation r_i."""

    def __init__(self, x_dim, y_dim, h_dim, r_dim, n_layers=3):
        super(Encoder, self).__init__()

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.h_dim = h_dim
        self.r_dim = r_dim

        # layers = [nn.Linear(x_dim + y_dim, h_dim),
        #           nn.ReLU(inplace=True),
        #           nn.Linear(h_dim, h_dim),
        #           nn.ReLU(inplace=True),
        #           nn.Linear(h_dim, r_dim)]
        #construct net according to n_layers
        layers = [nn.Linear(x_dim + y_dim, h_dim), nn.ReLU(inplace=True)]
        for _ in range(n_layers - 2):
            layers.append(nn.Linear(h_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(h_dim, r_dim))

        self.input_to_hidden = nn.Sequential(*layers)

    def forward(self, x, y):
        input_pairs = torch.cat((x, y), dim=1)
        return self.input_to_hidden(input_pairs)


class MuSigmaEncoder(nn.Module):
    """Maps r to z."""

    def __init__(self, r_dim, z_dim):
        super(MuSigmaEncoder, self).__init__()

        self.r_dim = r_dim
        self.z_dim = z_dim

        self.r_to_hidden = nn.Linear(r_dim, r_dim)
        self.hidden_to_mu = nn.Linear(r_dim, z_dim)
        self.hidden_to_sigma = nn.Linear(r_dim, z_dim)

    def forward(self, r):
        hidden = torch.relu(self.r_to_hidden(r))
        mu = self.hidden_to_mu(hidden)
        sigma = 0.1 + 0.9 * torch.sigmoid(self.hidden_to_sigma(hidden))
        return mu, sigma


class Decoder(nn.Module):
    """Maps (x+z) to y."""

    def __init__(self, x_dim, z_dim, h_dim, y_dim, n_layers=3, no_z=False):
        super(Decoder, self).__init__()

        self.x_dim = x_dim
        self.z_dim = z_dim
        self.h_dim = h_dim
        self.y_dim = y_dim

        # layers = [nn.Linear(x_dim + z_dim, h_dim),
        #           nn.ReLU(inplace=True),
        #           nn.Linear(h_dim, h_dim),
        #           nn.ReLU(inplace=True),
        #           nn.Linear(h_dim, h_dim),
        #           nn.ReLU(inplace=True)]
        self.no_z = no_z
        if no_z:
            layers = [nn.Linear(x_dim, h_dim), nn.ReLU(inplace=True)]
        else:
            layers = [nn.Linear(x_dim + z_dim, h_dim), nn.ReLU(inplace=True)]
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(h_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))


        self.xz_to_hidden = nn.Sequential(*layers)
        self.hidden_to_mu = nn.Linear(h_dim, y_dim)
        self.hidden_to_sigma = nn.Linear(h_dim, y_dim)

    def forward(self, x, z, output_type="probabilistic"):
        # batch_size=1

        batch_size, num_points, _ = x.size()
        num_repeat, _, _ = z.size()

        if batch_size == 1:
            x = x.repeat(num_repeat, 1, 1)
            z = z.repeat(1, num_points, 1)

            x_flat = x.view(num_repeat * num_points, self.x_dim)
            z_flat = z.view(num_repeat * num_points, self.z_dim)
            if self.no_z:
                input_pairs = x_flat
            else:
                input_pairs = torch.cat((x_flat, z_flat), dim=1)
            hidden = self.xz_to_hidden(input_pairs)
            mu = self.hidden_to_mu(hidden)
            pre_sigma = self.hidden_to_sigma(hidden)

            mu = mu.view(num_repeat, num_points, self.y_dim)

            if output_type == "probabilistic":
                pre_sigma = pre_sigma.view(num_repeat, num_points, self.y_dim)
                sigma = 0.1 + 0.9 * F.softplus(pre_sigma)
                p_y_pred = Normal(mu, sigma)
                p_y_pred = p_y_pred.rsample([1])[0]
            else:
                p_y_pred = mu

            return p_y_pred
