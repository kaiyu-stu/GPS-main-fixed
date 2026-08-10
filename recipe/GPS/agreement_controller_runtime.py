"""GPU-resident runtime for the online agreement controller."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .agreement_allocator import AgreementController


class AgreementControllerRuntime:
    def __init__(self, config: dict, device: torch.device):
        self.config = dict(config)
        self.device = device
        cache_path = Path(self.config["embedding_path"])
        metadata_path = cache_path.with_suffix(".json")
        if not cache_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"missing prompt embedding cache {cache_path}; run "
                "python -m recipe.GPS.data_preprocess.prompt_embeddings first"
            )
        tensors = load_file(str(cache_path), device="cpu")
        embeddings = tensors["embeddings"]
        prompt_ids = tensors["prompt_ids"].long().tolist()
        if embeddings.shape[0] != len(prompt_ids) or len(set(prompt_ids)) != len(prompt_ids):
            raise ValueError("invalid prompt embedding cache")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(metadata["num_prompts"]) != len(prompt_ids):
            raise ValueError("embedding metadata count does not match cache")

        self.embeddings = embeddings.to(device=device, dtype=torch.bfloat16)
        self.row_by_prompt_id = {int(prompt_id): row for row, prompt_id in enumerate(prompt_ids)}
        embedding_dim = int(embeddings.shape[1])
        seed = int(self.config.get("seed", 42))
        fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(seed)
            self.model = AgreementController(
                embedding_dim=embedding_dim,
                hidden_dim=int(self.config.get("hidden_dim", 256)),
                dropout=float(self.config.get("dropout", 0.1)),
            ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.config.get("lr", 1e-3)),
            weight_decay=float(self.config.get("weight_decay", 1e-4)),
        )
        self.huber_delta = float(self.config.get("huber_delta", 0.1))
        self.grad_clip = float(self.config.get("grad_clip", 1.0))

        rng = np.random.default_rng(seed)
        shuffled = np.asarray(prompt_ids, dtype=np.int64)
        rng.shuffle(shuffled)
        holdout_count = round(len(shuffled) * float(self.config.get("holdout_fraction", 0.1)))
        self.holdout_ids = set(map(int, shuffled[:holdout_count]))

    def _rows(self, prompt_ids: list[int]) -> torch.Tensor:
        try:
            rows = [self.row_by_prompt_id[int(prompt_id)] for prompt_id in prompt_ids]
        except KeyError as error:
            raise ValueError(f"prompt id {error.args[0]} is absent from embedding cache") from error
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def _features(
        self,
        prompt_ids: list[int],
        history: list[float],
        history_mask: list[bool],
        progress: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not (len(prompt_ids) == len(history) == len(history_mask)):
            raise ValueError("controller feature lengths do not match")
        rows = self._rows(prompt_ids)
        return (
            self.embeddings.index_select(0, rows),
            torch.tensor(history, dtype=torch.float32, device=self.device),
            torch.tensor(history_mask, dtype=torch.float32, device=self.device),
            torch.full((len(prompt_ids),), float(progress), dtype=torch.float32, device=self.device),
        )

    @torch.inference_mode()
    def predict(
        self,
        prompt_ids: list[int],
        history: list[float],
        history_mask: list[bool],
        progress: float,
    ) -> list[float]:
        self.model.eval()
        prediction = self.model(*self._features(prompt_ids, history, history_mask, progress))
        return prediction.float().cpu().tolist()

    def update(
        self,
        prompt_ids: list[int],
        history: list[float],
        history_mask: list[bool],
        progress: float,
        targets: list[float],
        sample_weights: list[float] | None = None,
    ) -> dict[str, float | int]:
        if sample_weights is None:
            sample_weights = [1.0] * len(prompt_ids)
        if len(sample_weights) != len(prompt_ids) or len(targets) != len(prompt_ids):
            raise ValueError("controller target and weight lengths do not match prompt ids")
        train_positions = [
            index
            for index, prompt_id in enumerate(prompt_ids)
            if int(prompt_id) not in self.holdout_ids and float(sample_weights[index]) > 0
        ]
        if not train_positions:
            return {"loss": 0.0, "train_prompts": 0, "holdout_prompts": len(prompt_ids)}
        train_ids = [int(prompt_ids[index]) for index in train_positions]
        train_history = [float(history[index]) for index in train_positions]
        train_mask = [bool(history_mask[index]) for index in train_positions]
        train_targets = torch.tensor(
            [float(targets[index]) for index in train_positions],
            dtype=torch.float32,
            device=self.device,
        )
        train_weights = torch.tensor(
            [float(sample_weights[index]) for index in train_positions],
            dtype=torch.float32,
            device=self.device,
        )

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(*self._features(train_ids, train_history, train_mask, progress))
        losses = F.huber_loss(prediction, train_targets, delta=self.huber_delta, reduction="none")
        loss = (losses * train_weights).sum() / train_weights.sum()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        return {
            "loss": float(loss.detach().item()),
            "grad_norm": float(grad_norm.detach().item()),
            "train_prompts": len(train_positions),
            "holdout_prompts": len(prompt_ids) - len(train_positions),
            "weight_mean": float(train_weights.mean().detach().item()),
        }

    def is_holdout(self, prompt_ids: list[int]) -> list[bool]:
        return [int(prompt_id) in self.holdout_ids for prompt_id in prompt_ids]

    def save(self, path: str) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "holdout_ids": sorted(self.holdout_ids),
                "config": self.config,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            },
            output,
        )

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.holdout_ids = set(map(int, state["holdout_ids"]))
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if self.device.type == "cuda" and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], self.device)
