from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recipe.GPS.agreement_ray_trainer import AgreementRayPPOTrainer, AgreementRunState
from recipe.GPS.gps_ray_trainer import GPSRayPPOTrainer
from verl import DataProto


class FakeRolloutWorkerGroup:
    world_size = 4

    def generate_sequences(self, prompts):
        rollout_n = int(prompts.meta_info["rollout_n"])
        size = len(prompts) * rollout_n
        return DataProto.from_dict(tensors={"sample": torch.arange(size).unsqueeze(-1)})


def test_call_specific_rollout_count_unpads_expanded_outputs():
    trainer = SimpleNamespace(actor_rollout_wg=FakeRolloutWorkerGroup())
    prompts = DataProto.from_dict(tensors={"input_ids": torch.arange(6).reshape(3, 2)})
    output = GPSRayPPOTrainer._generate_with_n(trainer, prompts, rollout_n=8)
    assert len(output) == 24
    assert output.batch["sample"][-1].item() == 23


class FakeMathRolloutWorkerGroup:
    world_size = 4

    def generate_sequences(self, prompts):
        rollout_n = int(prompts.meta_info["rollout_n"])
        prompt_ids = prompts.batch["input_ids"].repeat_interleave(rollout_n, dim=0)
        prompt_attention = prompts.batch["attention_mask"].repeat_interleave(rollout_n, dim=0)
        prompt_positions = prompts.batch["position_ids"].repeat_interleave(rollout_n, dim=0)
        markers = prompt_ids[:, -1]
        sample_ids = torch.arange(rollout_n).repeat(len(prompts))
        responses = torch.stack([markers, sample_ids, torch.ones_like(markers)], dim=-1)
        response_attention = torch.ones_like(responses)
        response_positions = prompt_positions[:, -1:] + torch.arange(1, 4).unsqueeze(0)
        return DataProto.from_dict(
            tensors={
                "prompts": prompt_ids,
                "responses": responses,
                "input_ids": torch.cat([prompt_ids, responses], dim=-1),
                "attention_mask": torch.cat([prompt_attention, response_attention], dim=-1),
                "position_ids": torch.cat([prompt_positions, response_positions], dim=-1),
            }
        )


def fake_reward(data, return_dict=False):
    markers = data.batch["responses"][:, 0]
    sample_ids = data.batch["responses"][:, 1]
    acc = ((markers == 0) | ((markers >= 2) & (sample_ids % 2 == 0))).numpy()
    reward = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
    reward[:, -1] = torch.from_numpy(acc).float() * 2 - 1
    result = {
        "reward_tensor": reward,
        "reward_extra_info": {
            "acc": acc.tolist(),
            "score": (acc.astype(int) * 2 - 1).tolist(),
            "pred": [f"{marker.item()}-{sample.item() % 3}" for marker, sample in zip(markers, sample_ids)],
        },
    }
    return result if return_dict else reward


def test_budgeted_generation_builds_complete_variable_groups():
    trainer = object.__new__(AgreementRayPPOTrainer)
    trainer.actor_rollout_wg = FakeMathRolloutWorkerGroup()
    trainer.reward_fn = fake_reward
    trainer.use_rm = False
    trainer.allocation = SimpleNamespace(seed=42)
    trainer.agreement_state = AgreementRunState(round_id=1, batch_cursor=3)
    full = DataProto.from_dict(
        tensors={
            "input_ids": torch.tensor([[9, marker] for marker in range(4)]),
            "attention_mask": torch.ones(4, 2, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1]] * 4),
        },
        non_tensors={
            "index": np.arange(4),
            "data_source": np.asarray(["math_dapo"] * 4, dtype=object),
        },
    )
    generation = full.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])
    full.non_tensor_batch["uid"] = np.asarray([f"uid-{index}" for index in range(4)], dtype=object)
    trainer._make_prompt_batch = lambda prompt_ids: (full, generation)

    trainer.min_budget = 2
    trainer.max_budget = 8
    budgets = {0: 2, 1: 3, 2: 7, 3: 8}
    batch, actual_tokens, generation_seconds = trainer._generate_budgeted_batch(list(range(4)), budgets)
    group_sizes = {
        int(prompt_id): int((batch.non_tensor_batch["index"] == prompt_id).sum())
        for prompt_id in range(4)
    }
    assert group_sizes == budgets
    assert len(batch) == sum(budgets.values())
    assert actual_tokens == int(batch.batch["responses"].numel())
    assert generation_seconds >= 0


def test_actor_padding_has_zero_weight_and_preserves_prompt_normalization():
    trainer = object.__new__(AgreementRayPPOTrainer)
    trainer.actor_rollout_wg = SimpleNamespace(world_size=8)
    uids = np.asarray(["a"] * 2 + ["b"] * 5 + ["c"] * 8, dtype=object)
    batch = DataProto.from_dict(
        tensors={"advantages": torch.ones(15, 3)},
        non_tensors={"uid": uids},
    )
    padded, pad_size = trainer._pad_for_actor(batch)
    assert pad_size == 1
    assert len(padded) == 16
    assert padded.batch["trajectory_weights"][-1] == 0
    assert torch.all(padded.batch["advantages"][-1] == 0)
    for uid in ("a", "b", "c"):
        positions = np.flatnonzero(padded.non_tensor_batch["uid"] == uid)
        real_positions = [index for index in positions if not padded.non_tensor_batch["compute_padding"][index]]
        assert padded.batch["trajectory_weights"][real_positions].sum().item() == pytest.approx(16 / 3)
