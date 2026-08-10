"""Build frozen Qwen prompt embeddings for the agreement controller."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import datasets
import torch
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .dapo_math import DAPO_PREFIX, DAPO_SUFFIX


def prompt_content(record: dict) -> str:
    prompt = record["prompt"]
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("expected a non-empty chat prompt")
    message = prompt[-1]
    if hasattr(message, "as_py"):
        message = message.as_py()
    return str(message["content"])


def problem_text(record: dict) -> str:
    text = prompt_content(record).strip()
    if text.startswith(DAPO_PREFIX):
        text = text[len(DAPO_PREFIX) :].lstrip()
    if text.endswith(DAPO_SUFFIX):
        text = text[: -len(DAPO_SUFFIX)].rstrip()
    return text


def prompt_index(record: dict) -> int:
    extra_info = record["extra_info"]
    if hasattr(extra_info, "as_py"):
        extra_info = extra_info.as_py()
    return int(extra_info["index"])


def text_digest(texts: list[str], indices: list[int]) -> str:
    digest = hashlib.sha256()
    for index, text in zip(indices, texts):
        digest.update(str(index).encode("ascii"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def model_fingerprint(model_path: Path) -> dict:
    files = []
    for item in sorted(model_path.glob("*")):
        if item.is_file() and item.suffix in {".json", ".safetensors"}:
            files.append({"name": item.name, "size": item.stat().st_size})
    config_path = model_path / "config.json"
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    return {"path": str(model_path.resolve()), "config_sha256": config_sha256, "files": files}


@torch.inference_mode()
def build_embeddings(
    data_file: str,
    model_path: str,
    output_file: str,
    batch_size: int = 8,
    max_length: int = 1024,
    device: str = "cuda:0",
    overwrite: bool = False,
) -> dict:
    output = Path(output_file)
    metadata_path = output.with_suffix(".json")
    if not overwrite and (output.exists() or metadata_path.exists()):
        raise FileExistsError(f"embedding cache already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    dataset = datasets.load_dataset("parquet", data_files=data_file, split="train")
    texts = [problem_text(dict(record)) for record in dataset]
    indices = [prompt_index(dict(record)) for record in dataset]
    if len(set(indices)) != len(indices):
        raise ValueError("prompt indices must be unique")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2" if str(device).startswith("cuda") else "eager",
        trust_remote_code=False,
    ).to(device)
    model.eval()
    encoder = getattr(model, "model", model)

    chunks = []
    for offset in tqdm(range(0, len(texts), batch_size), desc="Prompt embeddings"):
        batch = tokenizer(
            texts[offset : offset + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)
        hidden = encoder(**batch, use_cache=False, return_dict=True).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        chunks.append(pooled.to(dtype=torch.bfloat16, device="cpu"))

    embeddings = torch.cat(chunks, dim=0).contiguous()
    prompt_ids = torch.tensor(indices, dtype=torch.int64)
    save_file({"embeddings": embeddings, "prompt_ids": prompt_ids}, str(output))
    metadata = {
        "version": 1,
        "data_file": str(Path(data_file).resolve()),
        "num_prompts": len(texts),
        "embedding_dim": embeddings.shape[1],
        "dtype": "bfloat16",
        "pooling": "last_hidden_state_problem_token_mean",
        "max_length": int(max_length),
        "prompt_sha256": text_digest(texts, indices),
        "model": model_fingerprint(Path(model_path)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", default="./data/dapo_math_17k/train.parquet")
    parser.add_argument("--model_path", default="./models/Qwen3-4B-Base")
    parser.add_argument(
        "--output_file",
        default="./data/dapo_math_17k/qwen3_4b_base_prompt_embeddings.safetensors",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = build_embeddings(**vars(args))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
