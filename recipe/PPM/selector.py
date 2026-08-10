import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

import torch
import torch.nn as nn
import torch.nn.functional as F
import time

class Selector:
    def __init__(self, 
                 n_components=50,
                 use_scaler=True, 
                 n_epochs=300,
                 gamma_1=0,
                 gamma_2=0,
                 posterior_sampling=False,
                 diversity_type=None,
                 kl_weight=1.0,
                 args=None, 
                 device='cuda'):
        self.device = device
        
        self.n_components = n_components
        self.use_scaler = use_scaler
        self.n_epochs = n_epochs
        self.n_epochs_low = getattr(args.tasksampler, 'gps_train_epochs_low', n_epochs)

        self.gamma_1 = gamma_1
        self.gamma_2 = gamma_2
        self.diversity_type = diversity_type
        self.posterior_sampling = posterior_sampling
        self.kl_weight = kl_weight
        self.args = args
        self.reset_model()
        
        self.scaler = None
        self.target_value = 0.5

        self.global_step = 0
        self.last_pred_mean = []
        self.stable_pred_flag = False
        self.last_adjust_step = 0



    def reset_model(self):
        """重置模型参数"""
        from recipe.PPM.trainer_ppm import PPMTrainer
        from recipe.PPM.ppm import PPM

        framework = getattr(self.args.tasksampler, 'framework', 32)

        if framework == 34:
            # ── TNPD: Transformer Neural Process Decoder ──────────────────────
            from recipe.PPM.backbone_tnpd import RiskLearner_tnpd
            from recipe.PPM.trainer_tnpd import TNPDTrainer
            d_model     = getattr(self.args.tasksampler, 'tnpd_d_model',    1024)
            emb_depth   = getattr(self.args.tasksampler, 'tnpd_emb_depth',   4)
            nhead       = getattr(self.args.tasksampler, 'tnpd_nhead',        8)
            dim_ff      = getattr(self.args.tasksampler, 'tnpd_dim_ff',      2048)
            num_layers  = getattr(self.args.tasksampler, 'tnpd_num_layers',   3)
            h_dim       = getattr(self.args.tasksampler, 'tnpd_h_dim',      2048)
            window_size = getattr(self.args.tasksampler, 'tnpd_window_size',  3)
            gamma_win   = getattr(self.args.tasksampler, 'tnpd_gamma_window', 0.7)
            self.model  = RiskLearner_tnpd(
                x_dim=self.n_components, y_dim=1,
                h_dim=h_dim, d_model=d_model,
                emb_depth=emb_depth, nhead=nhead,
                dim_feedforward=dim_ff, num_layers=num_layers,
            ).to(self.device)
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.args.tasksampler.gps_proxy_lr,
            )
            self.trainer_risklearner = TNPDTrainer(
                device=self.device,
                model=self.model,
                optimizer=self.optimizer,
                window_size=window_size,
                gamma_window=gamma_win,
            )
        else:
            # ── Original PPM (VAE-based) ──────────────────────────────────────
            self.model = PPM(
                self.n_components, 1, 2048, 2048, 512,
                encoder_transformer=self.args.tasksampler.gps_encoder_transformer,
                no_z=(self.args.tasksampler.framework == 33),
            ).to(self.device)
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.args.tasksampler.gps_proxy_lr,
            )
            self.trainer_risklearner = PPMTrainer(
                self.device, self.model, self.optimizer,
                kl_weight=self.kl_weight,
                posterior_sampling=self.posterior_sampling,
                diversity_type=self.diversity_type,
                history_steps=self.args.tasksampler.gps_prior_history,
                history_decay=self.args.tasksampler.gps_prior_history_decay,
                loss_type=self.args.tasksampler.gps_loss_type,
            )
        

    def save(self, path):
        self.trainer_risklearner.save(path + '/selector_model.pth')
    def load(self, path):
        self.trainer_risklearner.load(path + '/selector_model.pth')


    def fit(self, hist_hiddens, hist_rewards):
        X_train = hist_hiddens.copy()
        y_train = hist_rewards.copy()
        
        if self.use_scaler:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)

        metrics = {}
        train_data = self._fit_gps(X_train, y_train)
        for k, v in train_data.items():
            metrics[f'train_{k}'] = v

        return metrics
    
    def _fit_gps(self, X_train, y_train):
        metrics = {}
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).to(self.device)

        is_tnpd = getattr(self.args.tasksampler, 'framework', 32) == 34

        if is_tnpd:
            # ── TNPD: sliding-window training ────────────────────────────────
            # Call train() once to push the new batch into history and do
            # the first gradient step (context = previous window, target = current).
            # Then do n_epochs-1 additional gradient steps on the SAME
            # context-target split WITHOUT pushing to history again,
            # so the window doesn't grow with repeated identical data.
            train_metrics = self.trainer_risklearner.train(X_train, y_train)
            if self.n_epochs > 1 and len(self.trainer_risklearner.history) >= 2:
                hist = list(self.trainer_risklearner.history)
                xt = hist[-1][0].to(self.device).unsqueeze(0)
                yt = hist[-1][1].to(self.device).unsqueeze(0)
                n_ctx = len(hist) - 1
                for _epoch in range(self.n_epochs - 1):
                    self.trainer_risklearner.optimizer.zero_grad()
                    total_loss = torch.tensor(0.0, device=self.device)
                    for k_rev, idx in enumerate(range(n_ctx - 1, -1, -1)):
                        weight = self.trainer_risklearner.gamma_window ** k_rev
                        xc_k = hist[idx][0].to(self.device).unsqueeze(0)
                        yc_k = hist[idx][1].to(self.device).unsqueeze(0)
                        dist = self.trainer_risklearner.model(
                            xc_k, yc_k, xt, output_type="probabilistic"
                        )
                        total_loss = total_loss + weight * (-dist.log_prob(yt).mean())
                    total_loss.backward()
                    self.trainer_risklearner.optimizer.step()
                    train_metrics = {
                        "loss": total_loss.item(),
                        "recon_loss": total_loss.item(),
                        "kl_loss": 0.0,
                    }
        else:
            # ── PPM: standard n_epochs gradient steps on same batch ───────────
            for _epoch in range(self.n_epochs):
                train_metrics = self.trainer_risklearner.train(X_train, y_train)

        with torch.no_grad():
            _, train_preds, train_preds_std = self.trainer_risklearner.acquisition_function(X_train, pure_acquisition=True)
            train_preds = train_preds.squeeze(-1).cpu().numpy()
            y_train = y_train.cpu().numpy()
            mse = np.mean((train_preds - y_train)**2)
            mae = np.mean(np.abs(train_preds - y_train))
            corr = np.corrcoef(train_preds, y_train)[0, 1]
            self.train_corr = corr
            print(f"  Training MSE: {mse:.4f}, MAE: {mae:.4f}, Corr: {corr:.4f}")
            print(f"  Prediction range: [{train_preds.min():.3f}, {train_preds.max():.3f}]")
            print(f"  Prediction std: {train_preds.std():.3f}")
        for key in train_metrics:
            metrics[f'gps_{key}'] = train_metrics[key]
        metrics['vf_vpred_mean'] = train_preds.mean()
        metrics['vf_abs_diff'] = mae
        metrics['gps_train_corr'] = corr
        metrics['gps_pred_std_mean'] = train_preds_std.mean().item()
        metrics['train_epochs'] = self.n_epochs

        #adapt training epochs
        self.global_step += 1
        if len(self.last_pred_mean)>0 and self.n_epochs_low < self.n_epochs:
            if len(self.last_pred_mean) >=5 and np.mean(self.last_pred_mean) > 0.4 and np.mean(self.last_pred_mean) < 0.6:
                self.stable_pred_flag = True
            if self.stable_pred_flag:
                if abs(self.last_pred_mean[-1] - train_preds.mean()) >= 0.2 and (self.global_step - self.last_adjust_step) >= 5:
                    self.n_epochs = np.clip(int(self.n_epochs//2), self.n_epochs_low, self.n_epochs)
                    self.last_adjust_step = self.global_step
        self.last_pred_mean.append(train_preds.mean())
        self.last_pred_mean = self.last_pred_mean[-5:]

        return metrics

    def predict(self, curr_hiddens, return_probs=False):
        X = curr_hiddens.copy()
        if self.scaler is not None:
            X = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X)

        with torch.no_grad():
            uncertainty_scores, pred_probs, pred_probs_std = self.trainer_risklearner.acquisition_function(X_tensor, gamma_1=self.gamma_1, pure_acquisition=True, target_value=self.target_value)
            pred_probs = pred_probs.squeeze(-1).cpu().numpy()
            uncertainty_scores = -(pred_probs-self.target_value)**2 + (self.gamma_1 * pred_probs_std.squeeze(-1).cpu().numpy() if not self.posterior_sampling else 0)

        if return_probs:
            return uncertainty_scores, pred_probs, X
        return uncertainty_scores, X
    
    def select_samples(self, curr_hiddens, 
                       selection_ratio=0.5, 
                       n_select=None,):
        n_samples = len(curr_hiddens)
        n_select = max(1, int(n_samples * selection_ratio)) if n_select is None else n_select
        
        is_tnpd = getattr(self.args.tasksampler, 'framework', 32) == 34

        if self.diversity_type is not None and not is_tnpd:
            X = curr_hiddens.copy()
            if self.scaler is not None:
                X = self.scaler.transform(X)
            X_tensor = torch.FloatTensor(X)
            with torch.no_grad():
                selected_idx, diversified_score, combine_local_diverse_score, combine_local_acquisition_score, uncertainty_scores, pred_probs, pred_probs_std = self.trainer_risklearner.acquisition_function(
                    X_tensor, 
                    gamma_1=self.gamma_1, 
                    gamma_2=self.gamma_2, 
                    real_batch_size=n_select,
                    target_value=self.target_value,
                )
                pred_probs = pred_probs.squeeze(-1).cpu().numpy()

        else:
            # TNPD does not implement MSD diversity; fall back to pure acquisition ranking.
            uncertainty_scores, pred_probs, X = self.predict(curr_hiddens, return_probs=True)
            selected_idx = np.argsort(-uncertainty_scores)[:n_select]
            
        return selected_idx, uncertainty_scores, pred_probs