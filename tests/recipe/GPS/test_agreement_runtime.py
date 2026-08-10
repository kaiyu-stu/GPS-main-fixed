from pathlib import Path

import torch
from safetensors.torch import save_file

from recipe.GPS.agreement_controller_runtime import AgreementControllerRuntime


def make_runtime(tmp_path: Path) -> AgreementControllerRuntime:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cache = tmp_path / "embeddings.safetensors"
    prompt_ids = torch.arange(20, dtype=torch.int64)
    save_file(
        {
            "embeddings": torch.randn(20, 8, generator=torch.Generator().manual_seed(7)).to(
                torch.bfloat16
            ),
            "prompt_ids": prompt_ids,
        },
        str(cache),
    )
    cache.with_suffix(".json").write_text('{"num_prompts": 20}\n', encoding="utf-8")
    return AgreementControllerRuntime(
        {
            "embedding_path": str(cache),
            "hidden_dim": 4,
            "dropout": 0.1,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "huber_delta": 0.1,
            "grad_clip": 1.0,
            "holdout_fraction": 0.1,
            "seed": 42,
        },
        device=torch.device("cpu"),
    )


def test_current_batch_update_excludes_fixed_holdout(tmp_path: Path):
    runtime = make_runtime(tmp_path)
    prompt_ids = list(range(20))
    holdout_before = runtime.is_holdout(prompt_ids)
    report = runtime.update(
        prompt_ids,
        history=[0.5] * 20,
        history_mask=[False] * 20,
        progress=1 / 3,
        targets=[prompt_id / 20 for prompt_id in prompt_ids],
        sample_weights=[0.5] * 20,
    )
    assert report["train_prompts"] == 18
    assert report["holdout_prompts"] == 2
    assert report["weight_mean"] == 0.5
    assert runtime.is_holdout(prompt_ids) == holdout_before


def test_runtime_checkpoint_roundtrip_restores_model_optimizer_and_holdout(tmp_path: Path):
    runtime = make_runtime(tmp_path)
    prompt_ids = [0, 1, 2]
    features = ([0.5] * 3, [False] * 3, 2 / 3)
    runtime.update(prompt_ids, features[0], features[1], features[2], [0.1, 0.5, 0.9])
    expected = runtime.predict(prompt_ids, features[0], features[1], features[2])
    checkpoint = tmp_path / "controller.pt"
    runtime.save(str(checkpoint))

    restored = make_runtime(tmp_path / "restored")
    restored.load(str(checkpoint))
    actual = restored.predict(prompt_ids, features[0], features[1], features[2])
    assert actual == expected
    assert restored.holdout_ids == runtime.holdout_ids


def test_runtime_checkpoint_restores_rng_for_the_next_dropout_update(tmp_path: Path):
    runtime = make_runtime(tmp_path)
    prompt_ids = [0, 1, 2, 3]
    history = [0.5] * 4
    mask = [False] * 4
    first_targets = [0.1, 0.3, 0.7, 0.9]
    next_targets = list(reversed(first_targets))
    runtime.update(prompt_ids, history, mask, 1 / 3, first_targets)
    checkpoint = tmp_path / "controller_rng.pt"
    runtime.save(str(checkpoint))

    runtime.update(prompt_ids, history, mask, 2 / 3, next_targets)
    expected = {name: value.clone() for name, value in runtime.model.state_dict().items()}

    restored = make_runtime(tmp_path / "restored_rng")
    restored.load(str(checkpoint))
    restored.update(prompt_ids, history, mask, 2 / 3, next_targets)
    for name, value in restored.model.state_dict().items():
        assert torch.equal(value, expected[name])
