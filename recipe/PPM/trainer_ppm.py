import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from torch.distributions.kl import kl_divergence
from torch.distributions import Normal
import itertools
import numpy as np
from collections import deque
from .backbone_ppm import HistoryTransformerPrior
import time

class PPMTrainer():
    def __init__(self, device, risklearner, optimizer, 
                 output_type="deterministic", 
                 kl_weight=1, 
                 diversity_type=None,
                 posterior_sampling=False,
                 inference_chunk_size=1024,
                 history_steps=1,
                 history_decay=1,
                 prior_embed_dim=1024,
                 loss_type="mse",
                 ):
        
        self.diversity_type = diversity_type
        self.loss_type = loss_type
        self.posterior_sampling = posterior_sampling
        self.device = device
        self.data_parallel_device_ids = None
        self.risklearner = risklearner
        self.optimizer = optimizer
        self.inference_chunk_size = inference_chunk_size

        self.output_type = output_type
        self.kl_weight = kl_weight

        prior_dim = self._risklearner_module().r_dim
        self.history_steps = max(1, history_steps)
        self.history_decay = max(1e-5, float(history_decay))
        prior_model = HistoryTransformerPrior(
                            x_dim=self._risklearner_module().x_dim,
                            y_dim=self._risklearner_module().y_dim,
                            embed_dim=prior_embed_dim,
                            z_dim=prior_dim,
                            max_history=self.history_steps,
                        ).to(self.device)
        self.z_prior_model = prior_model

        if hasattr(self.optimizer, "add_param_group"):
            self.optimizer.add_param_group({"params": self.z_prior_model.parameters()})
        self.history_buffer = deque(maxlen=self.history_steps)
        self.z_prior = Normal(
            torch.zeros(1, prior_dim, device=self.device),
            torch.ones(1, prior_dim, device=self.device),
        )
        self.last_risk_x = None
        self.last_risk_y = None
        self.msd_min_dist_chunk_size = 1024

        # ++++++Acquisition functions++++++++++++++++++++++++++++
        self.acquisition_type = "lower_confidence_bound"
        if not self.posterior_sampling:
            self.num_samples = 50
        else:
            self.num_samples = 1

    def _risklearner_module(self):
        return self.risklearner.module if isinstance(self.risklearner, nn.DataParallel) else self.risklearner

    def train(self, Risk_X, Risk_Y, extra_loss_fn=None):
        Risk_X = Risk_X.unsqueeze(0)
        Risk_Y = Risk_Y.unsqueeze(0).unsqueeze(-1)

        self.optimizer.zero_grad()

        self.z_prior = self.get_prior()
        z_prior = self.z_prior

        p_y_pred, z_variational_posterior = self.risklearner(Risk_X, Risk_Y, self.output_type)

        loss, recon_loss, kl_loss = self._loss(p_y_pred, Risk_Y, z_variational_posterior, z_prior)
        if extra_loss_fn is not None:
            extra = extra_loss_fn(Risk_X, Risk_Y)
            loss = loss + extra
        loss.backward()
        self.optimizer.step()

        self.last_risk_x = Risk_X
        self.last_risk_y = Risk_Y

        # return loss, recon_loss, kl_loss
        return {'loss': loss.item(), 'recon_loss': recon_loss.item(), 'kl_loss': kl_loss.item(), 'z_prior_mean': z_prior.mean.detach().cpu().numpy().mean(), 'z_prior_std': z_prior.stddev.detach().cpu().numpy().mean()}

    def _append_history(self, Risk_X, Risk_Y, current_Risk_X=None):
        if Risk_X is None or Risk_Y is None:
            return
        if torch.equal(Risk_X.detach().cpu(), current_Risk_X.detach().cpu()):
            print('Warning: Attempting to add current candidate to history buffer, skipping.')
            return
        if self.history_buffer and torch.equal(self.history_buffer[-1][0], Risk_X.detach()) and torch.equal(self.history_buffer[-1][1], Risk_Y.detach()):
            print('Warning: Attempting to add duplicate history entry, skipping.')
            return
        self.history_buffer.append((Risk_X.detach(), Risk_Y.detach()))

    def _build_history_tensors(self):
        history = list(self.history_buffer)
        if not history:
            return None, None, None, None, None
        steps = len(history)
        max_seq = max(x.size(1) for x, _ in history)
        batch_size = history[0][0].size(0)
        base_model = self._risklearner_module()

        x_hist = torch.zeros(
            batch_size,
            self.history_steps,
            max_seq,
            base_model.x_dim,
            device=self.device,
        )
        y_hist = torch.zeros(
            batch_size,
            self.history_steps,
            max_seq,
            base_model.y_dim,
            device=self.device,
        )
        padding_mask = torch.ones(batch_size, self.history_steps, dtype=torch.bool, device=self.device)
        decay_factors = torch.zeros(batch_size, self.history_steps, device=self.device)
        history_lengths = torch.zeros(batch_size, self.history_steps, dtype=torch.long, device=self.device)

        start = self.history_steps - steps
        exponents = torch.arange(steps - 1, -1, -1, device=self.device, dtype=torch.float32)
        decay_values = torch.pow(
            torch.full((steps,), self.history_decay, device=self.device, dtype=torch.float32),
            exponents,
        )

        for idx, (x, y) in enumerate(history):
            pos = start + idx
            seq_len = x.size(1)
            x_hist[:, pos, :seq_len] = x
            y_hist[:, pos, :seq_len] = y
            padding_mask[:, pos] = False
            decay_factors[:, pos] = decay_values[idx]
            history_lengths[:, pos] = seq_len

        return x_hist, y_hist, padding_mask, decay_factors, history_lengths
    
    def get_prior(self):
        history_x, history_y, padding_mask, decay_factors, history_lengths = self._build_history_tensors()
        if history_x is None:
            return self.z_prior

        prior_outputs = self.z_prior_model(
            history_x,
            history_y,
            lengths=history_lengths,
            padding_mask=padding_mask,
            decay_factors=decay_factors,
        )
        return Normal(prior_outputs[0], prior_outputs[1])

    def _loss(self, p_y_pred, y_target, posterior, prior):
        if self.loss_type == "mse":
            negative_log_likelihood = F.mse_loss(p_y_pred, y_target, reduction="mean")
        elif self.loss_type == "bce":
            negative_log_likelihood = F.binary_cross_entropy_with_logits(p_y_pred, y_target, reduction="mean")
        
        kl = kl_divergence(posterior, prior).mean(dim=0).sum()

        return negative_log_likelihood + kl * self.kl_weight, negative_log_likelihood, kl
    
    def acquisition_function(self, Risk_X_candidate, gamma_0=1.0, gamma_1=1.0, gamma_2=0.0, pure_acquisition=False, target_value=0.5, real_batch_size=None):

        self._append_history(self.last_risk_x, self.last_risk_y, Risk_X_candidate)
        Risk_X_candidate = Risk_X_candidate.to(self.device)
        x = Risk_X_candidate.unsqueeze(0)
        if len(x.shape) == 2:
            x = x.unsqueeze(-1)
        with torch.no_grad():
            z_sample = self.get_prior().sample([self.num_samples])


        p_y_pred = self._xz_to_y_chunked(x, z_sample)
        if self.loss_type == "bce":
            p_y_pred = torch.sigmoid(p_y_pred)
        start_time = time.time()
        output_mu = torch.mean(p_y_pred, dim=0)#bs, 1
        output_sigma = torch.std(p_y_pred, dim=0)#bs, 1

        if self.posterior_sampling:
            acquisition_score = output_mu
        else:
            acquisition_score = gamma_0 * output_mu + gamma_1 * output_sigma

        if pure_acquisition or self.diversity_type is None:
            result = (acquisition_score, output_mu, output_sigma)
        else:
            if 'msd' in self.diversity_type or self.diversity_type == 'history':
                acquisition_score = - gamma_0 * (output_mu - target_value)**2 + gamma_1 * output_sigma
                best_batch_id, diversified_score, combine_local_diverse_score, combine_local_acquisition_score = self.msd_diversified_score(x, acquisition_score, gamma_2, real_batch_size)
            result = (best_batch_id, diversified_score, combine_local_diverse_score, combine_local_acquisition_score, acquisition_score, output_mu, output_sigma)

        # start_time = time.time()
        # del p_y_pred, z_sample
        # if torch.cuda.is_available():
        #     torch.cuda.empty_cache()
        # print('!!! cleanup time',  time.time() - start_time)
        return result

    def _batched_min_distance(self, candidates, anchors):
        if anchors.numel() == 0:
            return torch.zeros(candidates.size(0), device=candidates.device)
        chunk = self.msd_min_dist_chunk_size
        min_dists = torch.full((candidates.size(0),), float("inf"), device=candidates.device)
        for start in range(0, candidates.size(0), chunk):
            end = min(start + chunk, candidates.size(0))
            dist = torch.sqrt(torch.cdist(candidates[start:end], anchors) / anchors.shape[-1])
            min_dists[start:end] = dist.min(dim=1)[0]
        return min_dists
    
    def msd_diversified_score(self, Risk_X_candidate, acquisition_score, gamma_2, real_batch_size):
        with torch.no_grad():
            x = Risk_X_candidate.squeeze(0)
            acquisition_score = acquisition_score.squeeze().detach()
            num_candidates = len(x)
            S, pairwise_sum = [], torch.tensor(0.0, device=x.device)
            while len(S) < real_batch_size:
                fus = acquisition_score / 2
                if len(S) > 0:
                    x_S = x[S]
                    if 'history' in self.diversity_type and self.last_risk_x is not None:
                        if 'msd' in self.diversity_type:
                            x_S = torch.cat([x_S, self.last_risk_x.squeeze(0)], dim=0)
                        else:
                            x_S = self.last_risk_x.squeeze(0)
                    dus = self._batched_min_distance(x, x_S) * gamma_2
                else:
                    dus = torch.zeros(num_candidates, device=x.device)
                phi_us = fus + dus
                if len(S) > 0:
                    phi_us[S] = -float("inf")
                next_idx = torch.argmax(phi_us).item()
                if len(S) > 0:
                    prev_vecs = x[S]
                    pairwise_sum += torch.norm(prev_vecs - x[next_idx], dim=-1).sum()
                S.append(next_idx)

            n = len(S)
            if n < 2:
                local_diverse_score = torch.tensor(0.0, device=x.device)
            else:
                local_diverse_score = (pairwise_sum * 2) / (n * (n - 1))

            S_tensor = torch.tensor(S, device=x.device, dtype=torch.long)
            acquisition_total = acquisition_score.index_select(0, S_tensor).sum().item()
            local_diverse_score_value = local_diverse_score.item()
            best_indices = np.array(S)

        # if x.is_cuda:
        #     del x, acquisition_score, pairwise_sum, local_diverse_score, S_tensor
        #     torch.cuda.empty_cache()
        # print('!!!', local_diverse_score_value, acquisition_total)
        return best_indices, acquisition_total + local_diverse_score_value, local_diverse_score_value, acquisition_total

    def _xz_to_y_chunked(self, x, z_sample):
        """Call risklearner.xz_to_y in candidate chunks to cap memory."""
        chunk = max(1, self.inference_chunk_size)
        outputs = []
        base_model = self._risklearner_module()
        with torch.no_grad():
            for start in range(0, x.size(1), chunk):
                end = min(start + chunk, x.size(1))
                x_chunk = x[:, start:end]
                out = base_model.xz_to_y(x_chunk, z_sample, self.output_type)
                outputs.append(out)
        return torch.cat(outputs, dim=1)
    
    def save(self, path):
        
        torch.save({
            'risklearner_state_dict': self._risklearner_module().state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'z_prior_loc': self.z_prior.loc,
            'z_prior_scale': self.z_prior.scale,
            'last_risk_x': self.last_risk_x,
            'last_risk_y': self.last_risk_y,
            'history_buffer': list(self.history_buffer),
            'z_prior_model_state_dict': self.z_prior_model.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self._risklearner_module().load_state_dict(checkpoint['risklearner_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.z_prior = Normal(
            checkpoint['z_prior_loc'],
            checkpoint['z_prior_scale'],
        )
        self.last_risk_x = checkpoint['last_risk_x']
        self.last_risk_y = checkpoint['last_risk_y']
        self.history_buffer = deque(checkpoint['history_buffer'], maxlen=self.history_steps)
        self.z_prior_model.load_state_dict(checkpoint['z_prior_model_state_dict'])

        print('Model loaded from {}'.format(path))
    
        