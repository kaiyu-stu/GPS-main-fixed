"""Validated allocation schedules for cost-matched training runs."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

MANIFEST_VERSION = 1


def dataset_fingerprint(dataset, prompt_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    if hasattr(dataset, "dataframe") and "prompt" in dataset.dataframe.column_names:
        prompts = dataset.dataframe["prompt"]
    else:
        prompts = None
    for position, prompt_id in enumerate(prompt_ids):
        if prompts is not None:
            prompt = prompts[position]
            if hasattr(prompt, "as_py"):
                prompt = prompt.as_py()
        else:
            row = dataset[position]
            prompt = row.get("raw_prompt", row.get("prompt", row.get("raw_prompt_ids", "")))
        digest.update(str(int(prompt_id)).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(prompt, ensure_ascii=True, sort_keys=True, default=str).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class ManifestRecord:
    round_id: int
    batch_index: int
    prompt_ids: tuple[int, ...]
    budgets: tuple[int, ...]

    @property
    def total_budget(self) -> int:
        return sum(self.budgets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "batch",
            "round_id": self.round_id,
            "batch_index": self.batch_index,
            "prompt_ids": list(self.prompt_ids),
            "budgets": list(self.budgets),
            "total_budget": self.total_budget,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ManifestRecord:
        record = cls(
            round_id=int(value["round_id"]),
            batch_index=int(value["batch_index"]),
            prompt_ids=tuple(map(int, value["prompt_ids"])),
            budgets=tuple(map(int, value["budgets"])),
        )
        if len(record.prompt_ids) != len(record.budgets):
            raise ValueError("allocation manifest prompt and budget lengths differ")
        if int(value.get("total_budget", record.total_budget)) != record.total_budget:
            raise ValueError("allocation manifest total is inconsistent")
        return record


class AllocationManifest:
    def __init__(self, path: str | Path, metadata: dict[str, Any]):
        self.path = Path(os.path.expanduser(str(path)))
        self.metadata = {"type": "metadata", "version": MANIFEST_VERSION, **metadata}
        self.records: list[ManifestRecord] = []

    def load(self, *, require_complete: bool = False) -> None:
        if not self.path.exists():
            if require_complete:
                raise FileNotFoundError(f"allocation manifest is missing: {self.path}")
            return
        lines = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        if not lines or lines[0].get("type") != "metadata":
            raise ValueError("allocation manifest has no metadata header")
        actual_metadata = lines[0]
        for key, expected in self.metadata.items():
            if actual_metadata.get(key) != expected:
                raise ValueError(
                    f"allocation manifest metadata mismatch for {key}: "
                    f"expected {expected!r}, got {actual_metadata.get(key)!r}"
                )
        self.records = [ManifestRecord.from_dict(value) for value in lines[1:]]
        self._validate_sequence()
        if require_complete:
            expected = int(self.metadata["expected_batches"])
            if len(self.records) != expected:
                raise ValueError(f"allocation manifest has {len(self.records)} batches, expected {expected}")

    def _validate_sequence(self) -> None:
        for index, record in enumerate(self.records):
            if int(record.round_id) < 0 or int(record.batch_index) < 0:
                raise ValueError("allocation manifest contains negative coordinates")
            if any(budget < 2 or budget > 8 for budget in record.budgets):
                raise ValueError("allocation manifest contains a budget outside [2, 8]")
            if index and (record.round_id, record.batch_index) <= (
                self.records[index - 1].round_id,
                self.records[index - 1].batch_index,
            ):
                raise ValueError("allocation manifest records are not strictly ordered")

    def reconcile(self, completed_batches: int) -> None:
        completed_batches = int(completed_batches)
        if completed_batches < 0 or completed_batches > len(self.records):
            raise ValueError("checkpoint cursor is incompatible with the allocation manifest")
        if len(self.records) != completed_batches:
            self.records = self.records[:completed_batches]
            self.write()
        elif not self.path.exists():
            self.write()

    def append(self, record: ManifestRecord) -> None:
        if self.records and (record.round_id, record.batch_index) <= (
            self.records[-1].round_id,
            self.records[-1].batch_index,
        ):
            raise ValueError("cannot append an out-of-order allocation record")
        self.records.append(record)
        self.write()

    def get(self, round_id: int, batch_index: int, prompt_ids: Sequence[int]) -> ManifestRecord:
        matches = [
            record
            for record in self.records
            if record.round_id == int(round_id) and record.batch_index == int(batch_index)
        ]
        if len(matches) != 1:
            raise ValueError(f"allocation manifest has no unique record for round={round_id}, batch={batch_index}")
        record = matches[0]
        if record.prompt_ids != tuple(map(int, prompt_ids)):
            raise ValueError("allocation manifest prompt order does not match the current batch")
        return record

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        lines = [self.metadata, *(record.to_dict() for record in self.records)]
        with temporary.open("w", encoding="utf-8") as handle:
            for value in lines:
                handle.write(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
