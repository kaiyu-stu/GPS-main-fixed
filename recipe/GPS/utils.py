import numpy as np
import torch
from copy import deepcopy
import re
from itertools import product
from scipy.stats import spearmanr
from enum import Enum
from verl import DataProto
from verl.trainer.ppo import core_algos
from tensordict import TensorDict

class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PLUS = "grpo_plus"

def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, multi_turn=False, norm_adv_by_std_in_grpo=True, 
                      batch_std_in_grpo=False, config=None):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns, avg_prompt_rewards = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            batch_std_in_grpo=batch_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        data.batch["avg_prompt_rewards"] = avg_prompt_rewards
    elif adv_estimator == AdvantageEstimator.GRPO_PLUS:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns, metrics = core_algos.compute_grpo_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            batch_std_in_grpo=batch_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        data.non_tensor_batch["algo_metrics"] = metrics
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data
def create_rl_dataset(data_paths, data_config, tokenizer, processor):
    """Create a dataset.

    Arguments:
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """
    from torch.utils.data import Dataset

    from .our_rl_dataset import IndexRLHFDataset

    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        from verl.utils.import_utils import load_extern_type

        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"The custom dataset class '{data_config.custom_cls.name}' from '{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset")
    else:
        dataset_cls = IndexRLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
    )

    return dataset

def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]

def our_group_reward(batch, acc, reward, task_sampler, batch_dict, metrics, sampled_acquisition_score=None):
    # Rejection sampling based on rewards
    # Group rewards by uid
    uids = batch.non_tensor_batch['uid']#bs*nrollout,
    # unique_uids = np.unique(uids)#bs,
    unique_uids = uids[np.sort(np.unique(uids, return_index=True)[1])]
    valid_mask = torch.ones(len(uids), dtype=torch.bool)
    solve_none = 0
    solve_all = 0
    effect_samples = 0
    uid_reward_list = []
    raw_uid_reward_list = []
    uid_reward_std_list = []
    uid_index_list = []
    for uid in unique_uids:
        uid_mask = uids == uid
        # uid_rewards = reward_tensor[uid_mask].sum(-1)  # Sum rewards for each sequence (n_rollouts,)
        uid_rewards = torch.tensor(acc)[uid_mask] if not isinstance(acc, torch.Tensor) else acc[uid_mask]
        uid_reward_list.append(uid_rewards.sum()/len(uid_rewards)) # avg accuracy for a query
        uid_reward_std_list.append(uid_rewards.float().std().item())
        raw_uid_reward_list.append(uid_rewards.float())
        uid_rewards = (uid_rewards >= 1).int()
        
        # Check if all rewards are 0 or all are 1 for this uid, i.e., for the question, no/all responses are correct
        if (uid_rewards.sum()/len(uid_rewards) == 0):
            valid_mask[uid_mask] = False
            solve_none += 1
        elif (uid_rewards.sum()/len(uid_rewards) == 1):
            valid_mask[uid_mask] = False
            solve_all += 1
        real_uid_rewards = reward[uid_mask]
        if torch.std(real_uid_rewards.float()) > 1e-5:
            effect_samples += 1
        uid_index_list.append(batch.non_tensor_batch['index'][uid_mask][0])
    success_rate = torch.tensor(uid_reward_list)
    reward_std = torch.tensor(uid_reward_std_list)
    save_data = {'index': uid_index_list, 'uid': unique_uids, 'success_rate': success_rate.numpy()}
    if task_sampler is not None:
        train_log = task_sampler.train(batch_dict, raw_uid_reward_list)
        if sampled_acquisition_score is not None:
            x = sampled_acquisition_score.squeeze().detach().numpy()
            y = (success_rate).squeeze().detach().cpu().numpy()
            save_data['pred_success_rate'] = x

            # Pearson
            metrics['tasksample/train_corr'] = np.corrcoef(x, y)[0, 1]
            spearman_corr, spearman_p = spearmanr(x, y)
            metrics['tasksample/train_spearman_corr'] = spearman_corr
            metrics['tasksample/train_spearman_p'] = spearman_p
            metrics['tasksample/mse'] = np.mean((y - x) ** 2)
            metrics['tasksample/mae'] = np.mean(np.abs(y - x))
            for key in train_log:
                metrics[f'tasksample/{key}'] = train_log[key]
            metrics['tasksample/train_success_rate'] = success_rate.mean().item()
            metrics['tasksample/train_success_rate_min'] = success_rate.min().item()
            metrics['tasksample/train_success_rate_max'] = success_rate.max().item()
            metrics['tasksample/train_success_rate_std'] = success_rate.std().item()
            metrics['tasksample/train_reward_std'] = reward_std.mean().item()
            metrics['tasksample/sampled_acquisition_score'] = sampled_acquisition_score.mean().item()
            metrics['tasksample/sampled_acquisition_score_min'] = sampled_acquisition_score.min().item()
            metrics['tasksample/sampled_acquisition_score_max'] = sampled_acquisition_score.max().item()
            metrics['tasksample/sampled_acquisition_score_std'] = sampled_acquisition_score.std().item()

    metrics['batch/solve_none'] = solve_none
    metrics['batch/solve_all'] = solve_all
    metrics['batch/effect_samples'] = effect_samples
    return metrics, save_data
def eval_our_group_reward(batch, acc, reward, task_sampler, batch_dict, metrics, sampled_acquisition_score=None):
    # Rejection sampling based on rewards
    # Group rewards by uid
    uids = batch.non_tensor_batch['uid']#bs*nrollout,
    # unique_uids = np.unique(uids)#bs,
    unique_uids = uids[np.sort(np.unique(uids, return_index=True)[1])]
    valid_mask = torch.ones(len(uids), dtype=torch.bool)
    solve_none = 0
    solve_all = 0
    effect_samples = 0
    uid_reward_list = []
    raw_uid_reward_list = []
    uid_reward_std_list = []
    uid_index_list = []
    for uid in unique_uids:
        uid_mask = uids == uid
        # uid_rewards = reward_tensor[uid_mask].sum(-1)  # Sum rewards for each sequence (n_rollouts,)
        uid_rewards = torch.tensor(acc)[uid_mask] if not isinstance(acc, torch.Tensor) else acc[uid_mask]
        uid_reward_list.append(uid_rewards.sum()/len(uid_rewards)) # avg accuracy for a query
        uid_reward_std_list.append(uid_rewards.float().std().item())
        raw_uid_reward_list.append(uid_rewards.float())
        uid_rewards = (uid_rewards >= 1).int()
        
        # Check if all rewards are 0 or all are 1 for this uid, i.e., for the question, no/all responses are correct
        if (uid_rewards.sum()/len(uid_rewards) == 0):
            valid_mask[uid_mask] = False
            solve_none += 1
        elif (uid_rewards.sum()/len(uid_rewards) == 1):
            valid_mask[uid_mask] = False
            solve_all += 1
        real_uid_rewards = reward[uid_mask]
        if torch.std(real_uid_rewards.float()) > 1e-5:
            effect_samples += 1
        uid_index_list.append(batch.non_tensor_batch['index'][uid_mask][0])
    success_rate = torch.tensor(uid_reward_list)
    reward_std = torch.tensor(uid_reward_std_list)
    save_data = {'index': uid_index_list, 'uid': unique_uids, 'success_rate': success_rate.numpy()}
    if task_sampler is not None:
        if sampled_acquisition_score is not None:
            x = sampled_acquisition_score.squeeze().detach().numpy()
            y = (success_rate).squeeze().detach().cpu().numpy()

            # Pearson
            metrics['eval_tasksample/train_corr'] = np.corrcoef(x, y)[0, 1]
            spearman_corr, spearman_p = spearmanr(x, y)
            metrics['eval_tasksample/train_spearman_corr'] = spearman_corr
            metrics['eval_tasksample/train_spearman_p'] = spearman_p
            metrics['eval_tasksample/tasksample/explained_variance'] = 1 - np.var(y - x) / (np.var(y) + 1e-8)
            metrics['eval_tasksample/mse'] = np.mean((y - x) ** 2)
            metrics['eval_tasksample/mae'] = np.mean(np.abs(y - x))
            metrics['eval_tasksample/train_success_rate'] = success_rate.mean().item()
            metrics['eval_tasksample/train_success_rate_min'] = success_rate.min().item()
            metrics['eval_tasksample/train_success_rate_max'] = success_rate.max().item()
            metrics['eval_tasksample/train_success_rate_std'] = success_rate.std().item()
            metrics['eval_tasksample/train_reward_std'] = reward_std.mean().item()
            metrics['eval_tasksample/sampled_acquisition_score'] = sampled_acquisition_score.mean().item()
            metrics['eval_tasksample/sampled_acquisition_score_min'] = sampled_acquisition_score.min().item()
            metrics['eval_tasksample/sampled_acquisition_score_max'] = sampled_acquisition_score.max().item()
            metrics['eval_tasksample/sampled_acquisition_score_std'] = sampled_acquisition_score.std().item()

    return metrics, save_data

def calculate_overlap(indices, last_sampled_indices):
    if last_sampled_indices is None:
        return 0.0
    set_last = set(last_sampled_indices)
    set_current = set(indices)
    overlap = len(set_last.intersection(set_current))
    return overlap / len(set_current)
