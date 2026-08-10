"""Prepare DAPO-Math-17K for training and Math500 for locked evaluation."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable

import datasets
import numpy as np
import pyarrow.compute as pc

DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem."
)
DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'


def _local_data_files(path: Path, split: str) -> tuple[str | None, list[str]]:
    files = [
        item
        for item in path.rglob("*")
        if item.is_file() and not any(part.startswith(".") for part in item.relative_to(path).parts)
    ]
    parquet_files = sorted(item for item in files if item.suffix == ".parquet")
    if parquet_files:
        split_files = [item for item in parquet_files if split.lower() in item.stem.lower()]
        return "parquet", [str(item) for item in (split_files or parquet_files)]

    json_files = sorted(
        item
        for item in files
        if item.suffix in {".json", ".jsonl"}
        and item.name not in {"dataset_info.json", "dataset_infos.json", "state.json"}
    )
    if json_files:
        split_files = [item for item in json_files if split.lower() in item.stem.lower()]
        return "json", [str(item) for item in (split_files or json_files)]
    return None, []


def _load_source(source: str, split: str):
    path = Path(os.path.expanduser(source))
    if path.exists():
        if path.is_file():
            extension = path.suffix.lstrip(".")
            loader = "json" if extension in {"json", "jsonl"} else extension
            return datasets.load_dataset(loader, data_files=str(path), split="train")
        loader, dataset_files = _local_data_files(path, split)
        if dataset_files:
            return datasets.load_dataset(loader, data_files=dataset_files, split="train")
        loaded = datasets.load_from_disk(str(path))
        if isinstance(loaded, datasets.DatasetDict):
            return loaded[split] if split in loaded else next(iter(loaded.values()))
        return loaded
    return datasets.load_dataset(source, split=split)


def _prompt_text(example: dict) -> str:
    prompt = example.get("prompt")
    if isinstance(prompt, list):
        return "\n".join(str(message.get("content", "")) for message in prompt)
    if prompt:
        return str(prompt)
    for key in ("problem", "question"):
        if example.get(key):
            return str(example[key])
    raise ValueError("example has no prompt, problem, or question")


def _ground_truth(example: dict):
    reward_model = example.get("reward_model")
    if isinstance(reward_model, dict) and reward_model.get("ground_truth") is not None:
        return reward_model["ground_truth"]
    for key in ("answer", "solution", "final_answer"):
        if example.get(key) is not None:
            value = example[key]
            return value[0] if isinstance(value, list) and len(value) == 1 else value
    raise ValueError("example has no ground-truth answer")


def normalize_prompt(text: str) -> str:
    text = text.strip()
    if text.startswith(DAPO_PREFIX):
        text = text[len(DAPO_PREFIX) :].lstrip()
    if text.endswith(DAPO_SUFFIX):
        text = text[: -len(DAPO_SUFFIX)].rstrip()
    return re.sub(r"\s+", " ", text).strip().lower()


def prompt_tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+|[^\W\s]", normalize_prompt(text)))


def is_near_duplicate(tokens: frozenset[str], references: Iterable[frozenset[str]], threshold: float) -> bool:
    if not tokens:
        return False
    for reference in references:
        if not reference:
            continue
        length_ratio = min(len(tokens), len(reference)) / max(len(tokens), len(reference))
        if length_ratio < threshold:
            continue
        similarity = len(tokens & reference) / len(tokens | reference)
        if similarity >= threshold:
            return True
    return False


def to_verl_record(example: dict, split: str, index: int) -> dict:
    question = _prompt_text(example).strip()
    if not isinstance(example.get("prompt"), list):
        question = f"{DAPO_PREFIX}\n\n{question}\n\n{DAPO_SUFFIX}"
    extra_info = dict(example.get("extra_info") or {})
    extra_info.update({"split": split, "index": index})
    return {
        "data_source": "math_dapo",
        "prompt": [{"role": "user", "content": question}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": _ground_truth(example)},
        "extra_info": extra_info,
    }


def unique_prompt_rows(dataset) -> tuple[object, int, int]:
    """Collapse pre-expanded DAPO tables while preserving first-seen order."""
    repeated_rows_removed = 0
    if "extra_info" in dataset.column_names:
        try:
            index_column = pc.struct_field(dataset.data.column("extra_info"), "index").combine_chunks()
            if index_column.null_count == 0:
                encoded = pc.dictionary_encode(index_column)
                codes = encoded.indices.to_numpy(zero_copy_only=False)
                first_indices = np.sort(np.unique(codes, return_index=True)[1])
                if len(first_indices) < len(dataset):
                    repeated_rows_removed = len(dataset) - len(first_indices)
                    dataset = dataset.select(first_indices.tolist())
        except (KeyError, TypeError):
            pass

    seen = set()
    first_indices = []
    for index, row in enumerate(dataset):
        key = normalize_prompt(_prompt_text(dict(row)))
        if key not in seen:
            seen.add(key)
            first_indices.append(index)
    duplicate_prompts_removed = len(dataset) - len(first_indices)
    return dataset.select(first_indices), repeated_rows_removed, duplicate_prompts_removed


def prepare_datasets(
    dapo_source: str,
    math500_source: str,
    output_dir: str,
    allocator_dev_size: int = 1000,
    seed: int = 42,
    near_duplicate_threshold: float = 0.9,
) -> dict:
    dapo = _load_source(dapo_source, "train")
    math500 = _load_source(math500_source, "test")
    dapo_source_rows = len(dapo)
    dapo, repeated_rows_removed, duplicate_prompts_removed = unique_prompt_rows(dapo)

    math_records = [to_verl_record(dict(row), "test", index) for index, row in enumerate(math500)]
    math_prompts = [normalize_prompt(_prompt_text(row)) for row in math_records]
    math_exact = set(math_prompts)
    math_token_sets = [prompt_tokens(text) for text in math_prompts]

    kept = []
    exact_removed = 0
    near_removed = 0
    for row in dapo:
        row = dict(row)
        text = _prompt_text(row)
        normalized = normalize_prompt(text)
        if normalized in math_exact:
            exact_removed += 1
            continue
        if is_near_duplicate(prompt_tokens(text), math_token_sets, near_duplicate_threshold):
            near_removed += 1
            continue
        kept.append(row)

    if len(kept) <= allocator_dev_size:
        raise ValueError(f"only {len(kept)} DAPO examples remain; allocator_dev_size={allocator_dev_size}")
    shuffled = datasets.Dataset.from_list(kept).shuffle(seed=seed)
    dev_raw = shuffled.select(range(allocator_dev_size))
    train_raw = shuffled.select(range(allocator_dev_size, len(shuffled)))
    train_records = [to_verl_record(dict(row), "train", index) for index, row in enumerate(train_raw)]
    dev_records = [to_verl_record(dict(row), "allocator_dev", index) for index, row in enumerate(dev_raw)]

    output = Path(output_dir)
    dapo_output = output / "dapo_math_17k"
    math_output = output / "math500"
    dapo_output.mkdir(parents=True, exist_ok=True)
    math_output.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(train_records).to_parquet(str(dapo_output / "train.parquet"))
    datasets.Dataset.from_list(dev_records).to_parquet(str(dapo_output / "allocator_dev.parquet"))
    datasets.Dataset.from_list(math_records).to_parquet(str(math_output / "test.parquet"))

    report = {
        "dapo_source_rows": dapo_source_rows,
        "dapo_unique_rows": len(dapo),
        "source_repetitions_removed": repeated_rows_removed,
        "duplicate_source_prompts_removed": duplicate_prompts_removed,
        "math500_rows": len(math500),
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "train_rows": len(train_records),
        "allocator_dev_rows": len(dev_records),
        "seed": seed,
        "near_duplicate_threshold": near_duplicate_threshold,
    }
    (output / "dapo_math_17k" / "dedup_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dapo_source", default="./data/dapo_math_17k/raw")
    parser.add_argument("--math500_source", default="./data/math500/raw")
    parser.add_argument("--output_dir", default="./data")
    parser.add_argument("--allocator_dev_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near_duplicate_threshold", type=float, default=0.9)
    args = parser.parse_args()
    report = prepare_datasets(**vars(args))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
