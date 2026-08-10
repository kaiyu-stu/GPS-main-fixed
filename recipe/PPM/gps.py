
from wordllama import WordLlama
import torch
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import pandas as pd
import json
from sklearn.preprocessing import StandardScaler
import time
import numpy as np

class GPS():
    def __init__(self, args, tokenizer, device='cuda'):
        self.args = args
        self.framework = self.args.tasksampler.framework
        self.real_batch_size = self.args.data.train_batch_size
        self.gamma_1 = self.args.tasksampler.gamma_1
        self.gamma_2 = self.args.tasksampler.gamma_2
        self.tokenizer = tokenizer
        self.embed_dim = 1024
        self.device = device
        self.wl = WordLlama.load(config="l3_supercat", cache_dir=os.path.join(os.path.dirname(args.actor_rollout_ref.model.path), "wordllama"), dim=self.embed_dim,disable_download=True)
        training_dataset_path = self.args.data.train_files
        training_data = pd.read_parquet(training_dataset_path)
        prompts = []
        indexs = []
        for i in range(len(training_data)):
            prompt = training_data['prompt'][i][0]['content'] if not 'countdown' in self.args.data.train_files else training_data['prompt'][i][0]['content'].split('User:')[1].split('Assistant:')[0].strip()
            prompts.append(prompt)
            indexs.append(training_data['extra_info'][i]['index'])
        self.raw_embedding_list = self.wl.embed(prompts)
        self.scaler = StandardScaler()
        self.raw_embedding_list = self.scaler.fit_transform(np.stack(self.raw_embedding_list, 0))
        self.raw_index_list = indexs
        self._index_to_pos = {idx: pos for pos, idx in enumerate(self.raw_index_list)}
        self._raw_embedding_array = self.raw_embedding_list

        if self.args.tasksampler.framework == 32 or self.args.tasksampler.framework ==33 or self.args.tasksampler.framework == 34:
            from .selector import Selector
            self.selector = Selector(n_epochs=self.args.tasksampler.gps_train_epochs, use_scaler=False, n_components=self.embed_dim, 
                                                  gamma_1=self.gamma_1, gamma_2=self.gamma_2, posterior_sampling=self.args.tasksampler.gps_posterior_sampling,
                                                  diversity_type=self.args.tasksampler.gps_diversity_type, kl_weight=self.args.tasksampler.gps_kl_weight, args=args, device=self.device)
        else:
            raise NotImplementedError
        
    def inputids_to_embeddings(self, batch_candidates_dict):
        candidate_indices = np.asarray(batch_candidates_dict['index'])
        try:
            positions = [self._index_to_pos[int(idx)] for idx in candidate_indices]
        except KeyError as exc:
            raise KeyError(f"index {exc.args[0]} not found in precomputed embeddings") from exc
        prompt_embeddings = np.stack(self._raw_embedding_array[positions], axis=0)
        return prompt_embeddings
    
    def sample_batch(self, batch_candidates_dict, eval=False):
        if self.framework == 0:
            return self.sample_batch_uniform(batch_candidates_dict), None
        elif self.framework == 32 or self.framework ==33 or self.framework == 34:
            candidate_embeddings = self.inputids_to_embeddings(batch_candidates_dict)
            selected_indices, _ , acquisition_scores= self.selector.select_samples(candidate_embeddings, n_select=self.real_batch_size)
            if eval:
                selected_indices = torch.randperm(len(batch_candidates_dict['input_ids']))[:self.real_batch_size]
            batch_candidates_dict = {k: v[selected_indices] for k, v in batch_candidates_dict.items()}
            sampled_acquisition_score = acquisition_scores[selected_indices]
            return batch_candidates_dict, torch.tensor(sampled_acquisition_score)
        else:
            raise NotImplementedError

    def sample_batch_uniform(self, batch_candidates_dict):
        uniform_index = torch.randperm(len(batch_candidates_dict['input_ids']))[:self.real_batch_size]
        batch_candidates_dict = {k: v[uniform_index] for k, v in batch_candidates_dict.items()}
        return batch_candidates_dict
    
    def train(self, batch_candidates_dict, rawys):
        if self.framework == 32 or self.framework ==33 or self.framework == 34:
            candidate_embeddings = self.inputids_to_embeddings(batch_candidates_dict)
            y = []
            for rawy in rawys:
                y.append(rawy.sum()/len(rawy))
            y = np.array(y)
            train_metrics = self.selector.fit(candidate_embeddings, y)
            return train_metrics
        else:
            return {}
    def save(self, save_path):
        try:
            self.selector.save(save_path)
        except:
            pass
    def load(self, load_path):
        self.selector.load(load_path)
