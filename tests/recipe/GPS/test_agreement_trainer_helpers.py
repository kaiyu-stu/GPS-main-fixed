import random

import numpy as np
import pytest
import torch

from recipe.GPS.agreement_allocator import ReliabilityEstimator
from recipe.GPS.agreement_ray_trainer import AgreementRunState, agreement_targets


def test_output_only_targets_support_every_fixed_cap_group_size():
    prompt_ids = list(range(2, 9))
    trajectory_ids = [prompt_id for prompt_id in prompt_ids for _ in range(prompt_id)]
    responses = [
        "Answer: 1" if sample < prompt_id // 2 else "Answer: 2"
        for prompt_id in prompt_ids
        for sample in range(prompt_id)
    ]
    labels, parsed, relations = agreement_targets(prompt_ids, trajectory_ids, responses)
    assert {label.group_size for label in labels.values()} == set(range(2, 9))
    assert all(label.coverage == 1 for label in labels.values())
    assert all(len(parsed[prompt_id]) == prompt_id for prompt_id in prompt_ids)
    assert all(len(relations[prompt_id]) == prompt_id * (prompt_id - 1) // 2 for prompt_id in prompt_ids)


def test_run_state_roundtrip_restores_cursor_history_reliability_and_rng():
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    reliability = ReliabilityEstimator()
    reliability.squared_error_sum[2] = 1.5
    reliability.sample_count[2] = 10
    state = AgreementRunState(
        round_id=1,
        batch_cursor=2,
        round_batches=[[3, 2], [1, 0]],
        round_usage=19,
        history={0: 0.25, 1: 0.75},
        history_mask={0, 1},
        reliability=reliability,
    )
    encoded = state.state_dict()
    expected = (random.random(), np.random.random(), torch.rand(1).item())
    restored = AgreementRunState.from_state_dict(encoded)
    actual = (random.random(), np.random.random(), torch.rand(1).item())
    assert actual == expected
    assert restored.round_id == 1
    assert restored.batch_cursor == 2
    assert restored.round_usage == 19
    assert restored.history == {0: 0.25, 1: 0.75}
    assert restored.reliability.weights()[2] == pytest.approx(0.85)


def test_old_checkpoint_has_explicit_migration_error():
    with pytest.raises(ValueError, match="incompatible"):
        AgreementRunState.from_state_dict({"version": 1})
