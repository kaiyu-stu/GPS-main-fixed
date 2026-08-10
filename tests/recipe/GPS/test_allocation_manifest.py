import json

import pytest

from recipe.GPS.allocation_manifest import AllocationManifest, ManifestRecord


def metadata():
    return {
        "source_mode": "agreement_online",
        "dataset_fingerprint": "abc",
        "num_prompts": 3,
        "rounds": 1,
        "logical_batch_size": 3,
        "expected_batches": 1,
        "seed": 42,
        "min_budget": 2,
        "max_budget": 8,
        "mapping": "linear",
    }


def test_manifest_roundtrip_and_prompt_validation(tmp_path):
    path = tmp_path / "allocation_manifest.jsonl"
    manifest = AllocationManifest(path, metadata())
    manifest.reconcile(0)
    manifest.append(ManifestRecord(0, 0, (2, 1, 0), (2, 5, 8)))

    restored = AllocationManifest(path, metadata())
    restored.load(require_complete=True)
    record = restored.get(0, 0, [2, 1, 0])
    assert record.total_budget == 15
    with pytest.raises(ValueError, match="prompt order"):
        restored.get(0, 0, [0, 1, 2])


def test_manifest_reconcile_truncates_uncheckpointed_suffix(tmp_path):
    path = tmp_path / "allocation_manifest.jsonl"
    values = metadata() | {"expected_batches": 2}
    manifest = AllocationManifest(path, values)
    manifest.reconcile(0)
    manifest.append(ManifestRecord(0, 0, (0,), (8,)))
    manifest.append(ManifestRecord(0, 1, (1,), (2,)))
    manifest.reconcile(1)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_manifest_rejects_metadata_and_budget_corruption(tmp_path):
    path = tmp_path / "allocation_manifest.jsonl"
    manifest = AllocationManifest(path, metadata())
    manifest.reconcile(0)
    manifest.append(ManifestRecord(0, 0, (0, 1, 2), (2, 4, 8)))

    with pytest.raises(ValueError, match="metadata mismatch"):
        AllocationManifest(path, metadata() | {"seed": 7}).load()

    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["budgets"][0] = 9
    lines[1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AllocationManifest(path, metadata()).load()
