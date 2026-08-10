import types

import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor


def test_strict_logical_batch_accumulates_microbatches_into_one_optimizer_step(monkeypatch):
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(1, 1, bias=False)
    actor.actor_optimizer = torch.optim.SGD(actor.actor_module.parameters(), lr=0.01)
    actor.config = OmegaConf.create(
        {
            "use_kl_loss": False,
            "ppo_mini_batch_size": 2,
            "ppo_micro_batch_size_per_gpu": 1,
            "ppo_epochs": 1,
            "use_dynamic_bsz": False,
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "clip_ratio_c": 3.0,
            "entropy_coeff": 0.0,
            "loss_agg_mode": "seq-mean-token-mean",
        }
    )

    def forward(self, micro_batch, temperature, calculate_entropy=False, keep_prompts=False):
        shape = micro_batch["old_log_probs"].shape
        log_prob = self.actor_module.weight.reshape(1, 1).expand(shape)
        return None, log_prob

    optimizer_steps = []

    def optimizer_step(self):
        self.actor_optimizer.step()
        optimizer_steps.append(1)
        return torch.tensor(0.0)

    actor._forward_micro_batch = types.MethodType(forward, actor)
    actor._optimizer_step = types.MethodType(optimizer_step, actor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(
        "verl.utils.debug.performance._get_current_mem_info",
        lambda: (0.0, 0.0, 0.0, 0.0),
    )

    data = DataProto.from_dict(
        tensors={
            "responses": torch.ones(4, 2, dtype=torch.long),
            "input_ids": torch.ones(4, 3, dtype=torch.long),
            "attention_mask": torch.ones(4, 3, dtype=torch.long),
            "position_ids": torch.arange(3).repeat(4, 1),
            "old_log_probs": torch.zeros(4, 2),
            "advantages": torch.ones(4, 2),
        },
        meta_info={"temperature": 1.0, "strict_logical_batch_update": True},
    )
    metrics = actor.update_policy(data)
    assert len(optimizer_steps) == 1
    assert metrics["actor/optimizer_steps"] == [1]
