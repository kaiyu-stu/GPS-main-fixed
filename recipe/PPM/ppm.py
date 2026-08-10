import torch
import torch.nn as nn
import pdb
from torch.distributions import Normal
from .backbone_ppm import Encoder, MuSigmaEncoder, Decoder, HistoryTransformerPrior

class PPM(nn.Module):
    """
    Implements risklearner for functions of arbitrary dimensions.
    x_dim : int Dimension of x values.
    y_dim : int Dimension of y values.
    r_dim : int Dimension of output representation r.
    z_dim : int Dimension of latent variable z.
    h_dim : int Dimension of hidden layer in encoder and decoder.
    """

    def __init__(self, x_dim, y_dim, r_dim, z_dim, h_dim, n_layers=3, encoder_transformer=False, no_z=False):
        super(PPM, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.r_dim = r_dim
        self.z_dim = z_dim
        self.h_dim = h_dim
        self.encoder_transformer = encoder_transformer
        # Initialize networks
        if not encoder_transformer:
            self.xy_to_r = Encoder(x_dim, y_dim, h_dim, r_dim, n_layers=n_layers)
            self.r_to_mu_sigma = MuSigmaEncoder(r_dim, z_dim)
        else:
            self.encoder = HistoryTransformerPrior(x_dim, y_dim, h_dim, z_dim, max_history=1)
        self.xz_to_y = Decoder(x_dim, z_dim, h_dim, y_dim, n_layers=n_layers, no_z=no_z)

    def aggregate(self, r_i):
        return torch.mean(r_i, dim=1)

    def xy_to_mu_sigma(self, x, y):
        if len(x.size()) == 2:
            x = x.unsqueeze(-1)
        batch_size, num_points, _ = x.size()
        if not self.encoder_transformer:
            x_flat = x.view(batch_size * num_points, self.x_dim)
            y_flat = y.contiguous().view(batch_size * num_points, self.y_dim)
            r_i_flat = self.xy_to_r(x_flat, y_flat)
            r_i = r_i_flat.view(batch_size, num_points, self.r_dim)

            # Aggregate representations r_i into a single representation r
            r = self.aggregate(r_i)
            return self.r_to_mu_sigma(r)
        else:
            return self.encoder(x, y)

    def forward(self, x, y, output_type):
        # Infer quantities from tensor dimensions
        if len(x.size()) == 2:
            x = x.unsqueeze(-1)

        # if self.training:
        mu, sigma = self.xy_to_mu_sigma(x, y)
        z_variational_posterior = Normal(mu, sigma)#bs, z_dim
        z_sample = z_variational_posterior.rsample([1])# 1, bs, z_dim

        p_y_pred = self.xz_to_y(x, z_sample, output_type)
        return p_y_pred, z_variational_posterior

