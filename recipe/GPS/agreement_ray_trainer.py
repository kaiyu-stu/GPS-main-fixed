"""Three-round GRPO trainer with fixed-cap answer-agreement compression."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pprint
from typing import Any, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import _timer
from verl.utils.tracking import Tracking

from .agreement_allocator import (
    AgreementLabel,
    ParsedAnswer,
    ReliabilityEstimator,
    agreement_label,
    allocate_by_agreement,
    group_trajectory_weights,
    parse_response,
    random_batches,
    random_matched_allocation,
    uniform_cost_matched_allocation,
    update_history,
)
from .allocation_manifest import AllocationManifest, ManifestRecord, dataset_fingerprint
from .gps_ray_trainer import GPSRayPPOTrainer
from .math_equivalence import CANONICALIZER_VERSION, EQUIVALENCE_CHECKER_VERSION
from .utils import AdvantageEstimator, compute_advantage, compute_response_mask, our_group_reward

AGREEMENT_MODES = frozenset(
    {"uniform_8", "history_ema", "agreement_online", "random_matched", "uniform_cost_matched"}
)
MATCHED_MODES = frozenset({"random_matched", "uniform_cost_matched"})


@dataclass
class AgreementRunState:
    round_id: int = 0
    batch_cursor: int = 0
    round_batches: list[list[int]] = field(default_factory=list)
    round_usage: int = 0
    history: dict[int, float] = field(default_factory=dict)
    history_mask: set[int] = field(default_factory=set)
    reliability: ReliabilityEstimator = field(default_factory=ReliabilityEstimator)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "round_id": self.round_id,
            "batch_cursor": self.batch_cursor,
            "round_batches": self.round_batches,
            "round_usage": self.round_usage,
            "history": self.history,
            "history_mask": sorted(self.history_mask),
            "reliability": self.reliability.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }

    @classmethod
    def from_state_dict(cls, value: dict[str, Any]) -> AgreementRunState:
        version = int(value.get("version", 0))
        if version != 2:
            raise ValueError(
                f"agreement checkpoint version {version} is incompatible with fixed-compression version 2"
            )
        state = cls(
            round_id=int(value["round_id"]),
            batch_cursor=int(value["batch_cursor"]),
            round_batches=[[int(item) for item in batch] for batch in value["round_batches"]],
            round_usage=int(value["round_usage"]),
            history={int(key): float(item) for key, item in value["history"].items()},
            history_mask=set(map(int, value["history_mask"])),
            reliability=ReliabilityEstimator.from_state_dict(value["reliability"]),
        )
        random.setstate(value["python_rng_state"])
        np.random.set_state(value["numpy_rng_state"])
        torch.set_rng_state(value["torch_rng_state"])
        return state


def agreement_targets(
    prompt_ids: Sequence[int],
    trajectory_prompt_ids: Sequence[int],
    response_texts: Sequence[str],
    *,
    timeout_seconds: float = 1.0,
) -> tuple[
    dict[int, AgreementLabel],
    dict[int, list[ParsedAnswer]],
    dict[int, dict[tuple[int, int], Any]],
]:
    if len(trajectory_prompt_ids) != len(response_texts):
        raise ValueError("trajectory ids and responses must have equal length")
    parsed_by_id: dict[int, list[ParsedAnswer]] = {int(prompt_id): [] for prompt_id in prompt_ids}
    for prompt_id, response in zip(trajectory_prompt_ids, response_texts):
        prompt_id = int(prompt_id)
        if prompt_id not in parsed_by_id:
            raise ValueError(f"unexpected trajectory prompt id {prompt_id}")
        parsed_by_id[prompt_id].append(parse_response(response))

    labels: dict[int, AgreementLabel] = {}
    relations = {}
    for prompt_id, answers in parsed_by_id.items():
        if len(answers) < 2:
            raise ValueError(f"prompt {prompt_id} has fewer than two trajectories")
        labels[prompt_id], relations[prompt_id] = agreement_label(
            answers,
            timeout_seconds=timeout_seconds,
        )
    return labels, parsed_by_id, relations


def build_prompt_position_map(dataset) -> dict[int, int]:
    if hasattr(dataset, "dataframe") and "extra_info" in dataset.dataframe.column_names:
        records = dataset.dataframe["extra_info"]
        prompt_ids = [int(record["index"]) for record in records]
    else:
        prompt_ids = [int(dataset[position]["index"]) for position in range(len(dataset))]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("training prompt indices must be unique")
    return {prompt_id: position for position, prompt_id in enumerate(prompt_ids)}


class AgreementRayPPOTrainer(GPSRayPPOTrainer):
    """Dedicated loop for Uniform-8 and fixed-cap agreement allocation runs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allocation = self.config.algorithm.rollout_allocation
        self.allocation_mode = str(self.allocation.mode)
        if self.allocation_mode not in AGREEMENT_MODES:
            raise ValueError(f"unsupported agreement allocation mode: {self.allocation_mode}")
        if self.config.algorithm.adv_estimator != AdvantageEstimator.GRPO:
            raise ValueError("agreement allocation requires standard GRPO")
        if self.config.algorithm.use_kl_in_reward or self.config.actor_rollout_ref.actor.use_kl_loss:
            raise ValueError("agreement allocation does not support KL losses")
        if self.config.algorithm.filter_groups.enable:
            raise ValueError("agreement allocation cannot be combined with group filtering")
        if self.config.actor_rollout_ref.rollout.mode != "sync":
            raise ValueError("agreement allocation requires synchronous rollout")
        if str(self.config.actor_rollout_ref.actor.strategy) not in {"fsdp", "fsdp2"}:
            raise ValueError("strict fixed-compression updates currently require the FSDP actor")
        if self.task_sampler is not None:
            raise ValueError("agreement allocation cannot be combined with task sampling")
        if self.config.actor_rollout_ref.actor.loss_agg_mode != "seq-mean-token-mean":
            raise ValueError("prompt-normalized weighting requires seq-mean-token-mean loss")
        if int(self.config.actor_rollout_ref.actor.ppo_epochs) != 1:
            raise ValueError("strict logical-batch updates require actor ppo_epochs=1")
        if float(self.config.actor_rollout_ref.actor.entropy_coeff) != 0:
            raise ValueError("strict padding semantics require entropy_coeff=0")
        if int(self.config.actor_rollout_ref.rollout.n) != 2:
            raise ValueError("fixed-compression modes require actor_rollout_ref.rollout.n=2")

        self.min_budget = int(self.allocation.min_budget)
        self.max_budget = int(self.allocation.max_budget)
        if (self.min_budget, self.max_budget) != (2, 8):
            raise ValueError("the main fixed-compression experiment requires budgets [2, 8]")
        if str(self.allocation.mapping) != "linear":
            raise ValueError("the main fixed-compression experiment requires linear mapping")

        self.num_rounds = int(self.allocation.rounds)
        self.logical_batch_size = int(self.allocation.logical_batch_size)
        if self.num_rounds <= 0 or self.logical_batch_size <= 0:
            raise ValueError("rounds and logical_batch_size must be positive")
        self.prompt_position_by_id = build_prompt_position_map(self.train_dataset)
        self.prompt_ids = list(self.prompt_position_by_id)
        self.num_batches_per_round = math.ceil(len(self.prompt_ids) / self.logical_batch_size)
        self.total_training_steps = self.num_batches_per_round * self.num_rounds
        with open_dict(self.config):
            self.config.trainer.total_training_steps = self.total_training_steps
            self.config.actor_rollout_ref.actor.optim.total_training_steps = self.total_training_steps

        coverage = float(self.allocation.coverage_threshold)
        self.agreement_state = AgreementRunState(reliability=ReliabilityEstimator(coverage))
        self.holdout_ids: set[int] = set()
        self.manifest: AllocationManifest | None = None

    @property
    def _uses_controller(self) -> bool:
        return self.allocation_mode == "agreement_online"

    def _history_features(self, prompt_ids: Sequence[int]) -> tuple[list[float], list[bool]]:
        mask = [int(prompt_id) in self.agreement_state.history_mask for prompt_id in prompt_ids]
        history = [self.agreement_state.history.get(int(prompt_id), 0.5) for prompt_id in prompt_ids]
        return history, mask

    def _round_progress(self, round_id: int) -> float:
        return (int(round_id) + 1) / self.num_rounds

    def _init_controller(self) -> None:
        if not self._uses_controller:
            return
        config = OmegaConf.to_container(self.allocation.controller, resolve=True)
        report = self.actor_rollout_wg.init_agreement_controller(config)
        self.holdout_ids = set(map(int, report["holdout_ids"]))
        if int(report["num_prompts"]) != len(self.prompt_ids):
            raise ValueError("embedding cache count does not match the training dataset")
        if set(map(int, report["prompt_ids"])) != set(self.prompt_ids):
            raise ValueError("embedding cache prompt ids do not match the training dataset")

    def _controller_predict(self, prompt_ids: Sequence[int], round_id: int) -> list[float]:
        if not prompt_ids:
            return []
        history, mask = self._history_features(prompt_ids)
        return list(
            self.actor_rollout_wg.predict_agreement(
                list(map(int, prompt_ids)),
                history,
                mask,
                self._round_progress(round_id),
            )
        )

    def _start_round(self, round_id: int) -> None:
        batches = random_batches(
            self.prompt_ids,
            self.logical_batch_size,
            int(self.allocation.seed),
            round_id,
        )
        flattened = [prompt_id for batch in batches for prompt_id in batch]
        if len(flattened) != len(self.prompt_ids) or set(flattened) != set(self.prompt_ids):
            raise RuntimeError("round batching duplicated or dropped prompts")
        self.agreement_state.round_id = round_id
        self.agreement_state.batch_cursor = 0
        self.agreement_state.round_batches = batches
        self.agreement_state.round_usage = 0

    def _manifest_metadata(self) -> dict[str, Any]:
        fingerprint = dataset_fingerprint(self.train_dataset, self.prompt_ids)
        return {
            "source_mode": "agreement_online",
            "dataset_fingerprint": fingerprint,
            "num_prompts": len(self.prompt_ids),
            "rounds": self.num_rounds,
            "logical_batch_size": self.logical_batch_size,
            "expected_batches": self.total_training_steps,
            "seed": int(self.allocation.seed),
            "min_budget": self.min_budget,
            "max_budget": self.max_budget,
            "mapping": "linear",
            "coverage_threshold": float(self.allocation.coverage_threshold),
            "canonicalizer_version": CANONICALIZER_VERSION,
            "equivalence_checker_version": EQUIVALENCE_CHECKER_VERSION,
        }

    def _completed_batches(self) -> int:
        return self.agreement_state.round_id * self.num_batches_per_round + self.agreement_state.batch_cursor

    def _init_manifest(self) -> None:
        trace_dir = self.allocation.get("trace_dir", None)
        default_path = Path(str(trace_dir)) / "allocation_manifest.jsonl" if trace_dir else None
        configured = self.allocation.get("schedule_path", None)
        path = configured or default_path
        if self.allocation_mode in MATCHED_MODES and not path:
            raise ValueError("matched allocation modes require rollout_allocation.schedule_path")
        if self.allocation_mode == "agreement_online" and not path:
            raise ValueError("agreement_online requires trace_dir or schedule_path for its allocation manifest")
        if self.allocation_mode not in MATCHED_MODES and self.allocation_mode != "agreement_online":
            return
        self.manifest = AllocationManifest(path, self._manifest_metadata())
        if self.allocation_mode in MATCHED_MODES:
            self.manifest.load(require_complete=True)
            for round_id in range(self.num_rounds):
                batches = random_batches(
                    self.prompt_ids,
                    self.logical_batch_size,
                    int(self.allocation.seed),
                    round_id,
                )
                for batch_index, prompt_ids in enumerate(batches):
                    self.manifest.get(round_id, batch_index, prompt_ids)
        else:
            self.manifest.load(require_complete=False)
            self.manifest.reconcile(self._completed_batches())

    def _batch_budgets(self, round_id: int, cursor: int) -> tuple[dict[int, int], dict[int, float]]:
        prompt_ids = self.agreement_state.round_batches[cursor]
        if round_id == 0 or self.allocation_mode == "uniform_8":
            return {prompt_id: 8 for prompt_id in prompt_ids}, {}
        if self.allocation_mode in MATCHED_MODES:
            if self.manifest is None:
                raise RuntimeError("matched allocation manifest is not initialized")
            source = self.manifest.get(round_id, cursor, prompt_ids)
            if self.allocation_mode == "random_matched":
                budgets = random_matched_allocation(
                    prompt_ids,
                    source.budgets,
                    seed=int(self.allocation.matched_seed),
                    round_id=round_id,
                    batch_index=cursor,
                )
            else:
                budgets = uniform_cost_matched_allocation(
                    prompt_ids,
                    source.total_budget,
                    seed=int(self.allocation.matched_seed),
                    round_id=round_id,
                    batch_index=cursor,
                    min_budget=self.min_budget,
                    max_budget=self.max_budget,
                )
            return budgets, {}
        if self.allocation_mode == "history_ema":
            predictions = [
                self.agreement_state.history.get(prompt_id, 0.0)
                if prompt_id in self.agreement_state.history_mask
                else 0.0
                for prompt_id in prompt_ids
            ]
        else:
            predictions = self._controller_predict(prompt_ids, round_id)
        return (
            allocate_by_agreement(prompt_ids, predictions, self.min_budget, self.max_budget),
            dict(zip(prompt_ids, predictions)),
        )

    def _make_prompt_batch(self, prompt_ids: Sequence[int]) -> tuple[DataProto, DataProto]:
        rows = [self.train_dataset[self.prompt_position_by_id[int(prompt_id)]] for prompt_id in prompt_ids]
        batch_dict = self.collate_fn(rows)
        prompt_batch = DataProto.from_single_dict(batch_dict)
        actual_ids = list(map(int, prompt_batch.non_tensor_batch["index"]))
        if actual_ids != list(map(int, prompt_ids)):
            raise RuntimeError("dataset prompt order does not match the requested logical batch")
        prompt_batch.non_tensor_batch["uid"] = np.asarray(
            [f"r{self.agreement_state.round_id}-p{prompt_id}" for prompt_id in actual_ids],
            dtype=object,
        )
        generation_keys = ["input_ids", "attention_mask", "position_ids"]
        generation_non_tensor = ["raw_prompt_ids"]
        if "multi_modal_inputs" in prompt_batch.non_tensor_batch:
            generation_non_tensor.extend(["multi_modal_data", "multi_modal_inputs"])
        if "raw_prompt" in prompt_batch.non_tensor_batch:
            generation_non_tensor.append("raw_prompt")
        if "tools_kwargs" in prompt_batch.non_tensor_batch:
            generation_non_tensor.append("tools_kwargs")
        generation = prompt_batch.pop(
            batch_keys=generation_keys,
            non_tensor_batch_keys=generation_non_tensor,
        )
        return prompt_batch, generation

    def _generate_budgeted_batch(
        self,
        prompt_ids: Sequence[int],
        budgets: dict[int, int],
    ) -> tuple[DataProto, int, float]:
        prompt_batch, generation = self._make_prompt_batch(prompt_ids)
        generated_groups = []
        generation_seconds = 0.0
        for rollout_n in range(self.min_budget, self.max_budget + 1):
            positions = [index for index, prompt_id in enumerate(prompt_ids) if budgets[int(prompt_id)] == rollout_n]
            if not positions:
                continue
            selected_prompts = prompt_batch[positions]
            selected_generation = generation[positions]
            selected_generation.meta_info["rollout_seed"] = (
                int(self.allocation.seed) * 1_000_003
                + self.agreement_state.round_id * 10_007
                + self.agreement_state.batch_cursor * 101
                + rollout_n
            ) % (2**31)
            generation_start = time.perf_counter()
            output = self._generate_with_n(selected_generation, rollout_n)
            generation_seconds += time.perf_counter() - generation_start
            scored = self._score_rollouts(selected_prompts, output, rollout_n, "allocated")
            scored.non_tensor_batch["allocated_budget"] = np.full(len(scored), rollout_n, dtype=np.int64)
            generated_groups.append(scored)
        if not generated_groups:
            raise RuntimeError("logical batch has no generated trajectories")
        batch = DataProto.concat(generated_groups)
        if len(batch) != sum(budgets.values()):
            raise RuntimeError("generated rollout count does not match the fixed allocation")
        return batch, int(compute_response_mask(batch).sum().item()), generation_seconds

    def _decode_agreement(
        self,
        prompt_ids: Sequence[int],
        batch: DataProto,
    ) -> tuple[dict[int, AgreementLabel], dict[int, list[ParsedAnswer]], dict[int, dict]]:
        texts = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
        trajectory_prompt_ids = list(map(int, batch.non_tensor_batch["index"]))
        return agreement_targets(
            prompt_ids,
            trajectory_prompt_ids,
            texts,
            timeout_seconds=float(self.allocation.equivalence_timeout_seconds),
        )

    def _controller_update(
        self,
        prompt_ids: Sequence[int],
        round_id: int,
        labels: dict[int, AgreementLabel],
        pre_generation_predictions: dict[int, float],
    ) -> dict[str, float]:
        if not self._uses_controller:
            return {}
        coverage_threshold = float(self.allocation.coverage_threshold)
        usable_ids = [int(prompt_id) for prompt_id in prompt_ids if labels[int(prompt_id)].is_usable(coverage_threshold)]
        if not usable_ids:
            return {"controller/skipped_batch": 1, "controller/usable_prompts": 0}
        history, mask = self._history_features(usable_ids)
        if pre_generation_predictions:
            predictions = [pre_generation_predictions[prompt_id] for prompt_id in usable_ids]
        else:
            predictions = self._controller_predict(usable_ids, round_id)
        targets = [float(labels[prompt_id].agreement) for prompt_id in usable_ids]
        reliability = self.agreement_state.reliability.weights()
        sample_weights = [1.0 if round_id == 0 else reliability[labels[prompt_id].group_size] for prompt_id in usable_ids]
        update_metrics = self.actor_rollout_wg.update_agreement_controller(
            usable_ids,
            history,
            mask,
            self._round_progress(round_id),
            targets,
            sample_weights,
        )
        holdout = np.asarray([prompt_id in self.holdout_ids for prompt_id in usable_ids])
        errors = np.abs(np.asarray(predictions) - np.asarray(targets))
        metrics = {f"controller/{key}": value for key, value in update_metrics.items()}
        metrics["controller/mae"] = float(errors.mean())
        metrics["controller/holdout_mae"] = float(errors[holdout].mean()) if holdout.any() else math.nan
        metrics["controller/train_mae"] = float(errors[~holdout].mean()) if (~holdout).any() else math.nan
        metrics["controller/usable_prompts"] = len(usable_ids)
        return metrics

    def _update_labels(
        self,
        prompt_ids: Sequence[int],
        round_id: int,
        labels: dict[int, AgreementLabel],
        parsed: dict[int, list[ParsedAnswer]],
        relations: dict[int, dict],
    ) -> None:
        coverage_threshold = float(self.allocation.coverage_threshold)
        decay = float(self.allocation.history_decay)
        for prompt_id in prompt_ids:
            prompt_id = int(prompt_id)
            label = labels[prompt_id]
            if round_id == 0:
                self.agreement_state.reliability.add(parsed[prompt_id], relations[prompt_id])
            if not label.is_usable(coverage_threshold):
                continue
            self.agreement_state.history[prompt_id] = update_history(
                self.agreement_state.history.get(prompt_id, 0.5),
                float(label.agreement),
                prompt_id in self.agreement_state.history_mask,
                decay,
            )
            self.agreement_state.history_mask.add(prompt_id)

    def _pad_for_actor(self, batch: DataProto) -> tuple[DataProto, int]:
        real_size = len(batch)
        padded, pad_size = pad_dataproto_to_divisor(batch, self.actor_rollout_wg.world_size)
        padded.non_tensor_batch["compute_padding"] = np.asarray(
            [False] * real_size + [True] * pad_size,
            dtype=bool,
        )
        weights = group_trajectory_weights(batch.non_tensor_batch["uid"], total_size=len(padded))
        padded.batch["trajectory_weights"] = torch.tensor(
            weights + [0.0] * pad_size,
            dtype=padded.batch["advantages"].dtype,
        )
        padded.batch["advantages"] *= padded.batch["trajectory_weights"].unsqueeze(-1)
        padded.meta_info["strict_logical_batch_update"] = True
        padded.meta_info["logical_batch_local_denominator"] = len(padded) // self.actor_rollout_wg.world_size
        return padded, pad_size

    def _actor_update(self, batch: DataProto, metrics: dict[str, Any], timing_raw) -> DataProto:
        acc = torch.as_tensor(batch.non_tensor_batch.get("acc", batch.batch["token_level_scores"].sum(dim=-1)))
        acc = (acc >= 1).int()
        metrics, _ = our_group_reward(
            batch=batch,
            acc=acc,
            reward=torch.as_tensor(batch.non_tensor_batch["score"]),
            task_sampler=None,
            batch_dict=None,
            metrics=metrics,
        )
        batch.batch["response_mask"] = compute_response_mask(batch)
        with _timer("adv", timing_raw):
            batch = compute_advantage(
                batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                batch_std_in_grpo=self.config.algorithm.get("batch_std_in_grpo", False),
                config=self.config,
            )
        batch, pad_size = self._pad_for_actor(batch)
        metrics.update(
            {
                "allocation/compute_padding": pad_size,
                "allocation/trajectory_weight_mean": batch.batch["trajectory_weights"].mean().item(),
                "allocation/trajectory_weight_min": batch.batch["trajectory_weights"].min().item(),
                "allocation/trajectory_weight_max": batch.batch["trajectory_weights"].max().item(),
            }
        )
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics=metrics)
        batch.meta_info["global_token_num"] = batch.batch["attention_mask"].sum(dim=-1).tolist()

        with _timer("old_log_prob", timing_raw):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            if "entropys" in old_log_prob.batch:
                entropy = agg_loss(
                    loss_mat=old_log_prob.batch["entropys"],
                    loss_mask=batch.batch["response_mask"],
                    loss_agg_mode=self.config.actor_rollout_ref.actor.loss_agg_mode,
                )
                metrics["actor/entropy_loss"] = entropy.detach().item()
            batch = batch.union(old_log_prob)
        if self.use_reference_policy:
            with _timer("ref", timing_raw):
                batch = batch.union(self.ref_policy_wg.compute_ref_log_prob(batch))
        if self.use_critic:
            with _timer("values", timing_raw):
                batch = batch.union(self.critic_wg.compute_values(batch))
            with _timer("update_critic", timing_raw):
                critic_output = self.critic_wg.update_critic(batch)
            metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))
        if self.config.trainer.critic_warmup <= self.global_steps:
            with _timer("update_actor", timing_raw):
                actor_output = self.actor_rollout_wg.update_actor(batch)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

        real_positions = np.flatnonzero(~batch.non_tensor_batch["compute_padding"])
        return batch[real_positions.tolist()]

    def _trace_batch(
        self,
        prompt_ids: Sequence[int],
        budgets: dict[int, int],
        predictions: dict[int, float],
        labels: dict[int, AgreementLabel],
        parsed: dict[int, list[ParsedAnswer]],
    ) -> None:
        trace_dir = self.allocation.get("trace_dir", None)
        if not trace_dir:
            return
        output = Path(os.path.expanduser(str(trace_dir)))
        output.mkdir(parents=True, exist_ok=True)
        trace_file = output / f"step_{self.global_steps:06d}.jsonl"
        with trace_file.open("w", encoding="utf-8") as handle:
            for prompt_id in prompt_ids:
                label = labels[int(prompt_id)]
                record = {
                    "global_step": self.global_steps,
                    "round": self.agreement_state.round_id + 1,
                    "batch_index": self.agreement_state.batch_cursor,
                    "prompt_id": int(prompt_id),
                    "budget": int(budgets[prompt_id]),
                    "predicted_agreement": predictions.get(prompt_id),
                    "controller_holdout": prompt_id in self.holdout_ids if self._uses_controller else None,
                    **label.to_dict(),
                    "controller_label_used": label.is_usable(float(self.allocation.coverage_threshold)),
                    "reliability_weight": (
                        1.0
                        if self.agreement_state.round_id == 0
                        else self.agreement_state.reliability.weights()[label.group_size]
                    ),
                    "canonical_answers": [answer.canonical for answer in parsed[prompt_id]],
                }
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _record_manifest(self, prompt_ids: Sequence[int], budgets: dict[int, int]) -> None:
        if self.allocation_mode != "agreement_online" or self.manifest is None:
            return
        self.manifest.append(
            ManifestRecord(
                round_id=self.agreement_state.round_id,
                batch_index=self.agreement_state.batch_cursor,
                prompt_ids=tuple(map(int, prompt_ids)),
                budgets=tuple(int(budgets[prompt_id]) for prompt_id in prompt_ids),
            )
        )

    def _write_run_trace(self, name: str, record: dict[str, Any]) -> None:
        trace_dir = self.allocation.get("trace_dir", None)
        if not trace_dir:
            return
        output = Path(os.path.expanduser(str(trace_dir)))
        output.mkdir(parents=True, exist_ok=True)
        path = output / name
        path.write_text(
            json.dumps(
                record,
                ensure_ascii=True,
                sort_keys=True,
                default=lambda value: float(value.item()) if hasattr(value, "item") else str(value),
            )
            + "\n",
            encoding="utf-8",
        )

    def _agreement_checkpoint_dir(self) -> Path:
        return Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"

    def _save_checkpoint(self) -> None:
        super()._save_checkpoint()
        checkpoint_dir = self._agreement_checkpoint_dir()
        state = self.agreement_state.state_dict()
        state["prompt_ids"] = self.prompt_ids
        state["allocation_mode"] = self.allocation_mode
        state["holdout_ids"] = sorted(self.holdout_ids)
        torch.save(state, checkpoint_dir / "agreement_state.pt")
        if self._uses_controller:
            self.actor_rollout_wg.save_agreement_controller(str(checkpoint_dir / "agreement_controller.pt"))

    def _load_checkpoint(self):
        super()._load_checkpoint()
        if self.global_steps == 0:
            return
        checkpoint_dir = self._agreement_checkpoint_dir()
        state_path = checkpoint_dir / "agreement_state.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"agreement checkpoint state is missing: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if list(map(int, state.pop("prompt_ids"))) != self.prompt_ids:
            raise ValueError("checkpoint prompt ids do not match the training dataset")
        if state.pop("allocation_mode") != self.allocation_mode:
            raise ValueError("checkpoint allocation mode does not match the current run")
        self.holdout_ids = set(map(int, state.pop("holdout_ids")))
        self.agreement_state = AgreementRunState.from_state_dict(state)
        if self._uses_controller:
            self.actor_rollout_wg.load_agreement_controller(str(checkpoint_dir / "agreement_controller.pt"))

    def _validation_metrics(self, timing_raw):
        if self.val_reward_fn is None:
            return {}, timing_raw
        with _timer("testing", timing_raw):
            metrics, timing_raw = self._validate(timing_raw=timing_raw)
        acc_keys = [key for key in metrics if "acc/mean@" in key]
        if acc_keys:
            metrics["val/test_score/"] = float(np.mean([metrics[key] for key in acc_keys]))
        return metrics, timing_raw

    def fit(self):
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        self._init_controller()
        self._load_checkpoint()
        self._init_manifest()
        progress = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        recovery_interval = int(self.allocation.recovery_checkpoint_interval)

        while self.agreement_state.round_id < self.num_rounds:
            round_id = self.agreement_state.round_id
            if not self.agreement_state.round_batches:
                round_start = time.perf_counter()
                self._start_round(round_id)
                batching_seconds = time.perf_counter() - round_start
            else:
                batching_seconds = 0.0

            while self.agreement_state.batch_cursor < len(self.agreement_state.round_batches):
                cursor = self.agreement_state.batch_cursor
                prompt_ids = self.agreement_state.round_batches[cursor]
                timing_raw = defaultdict(float)
                metrics: dict[str, Any] = {}
                self.global_steps += 1
                with _timer("step", timing_raw):
                    with _timer("controller_predict_and_allocate", timing_raw):
                        budgets, predictions = self._batch_budgets(round_id, cursor)
                        if self._uses_controller and not predictions:
                            values = self._controller_predict(prompt_ids, round_id)
                            predictions = dict(zip(prompt_ids, values))
                    with _timer("gen_and_reward", timing_raw):
                        batch, step_tokens, generation_seconds = self._generate_budgeted_batch(prompt_ids, budgets)
                    with _timer("agreement", timing_raw):
                        labels, parsed, relations = self._decode_agreement(prompt_ids, batch)
                    batch = self._actor_update(batch, metrics, timing_raw)
                    metrics.update(self._controller_update(prompt_ids, round_id, labels, predictions))
                    self._update_labels(prompt_ids, round_id, labels, parsed, relations)

                step_rollouts = len(batch)
                expected_rollouts = sum(budgets.values())
                if step_rollouts != expected_rollouts:
                    raise RuntimeError("actor compute padding leaked into the real training batch")
                self.train_rollouts += step_rollouts
                self.train_completion_tokens += step_tokens
                self.agreement_state.round_usage += step_rollouts
                self._trace_batch(prompt_ids, budgets, predictions, labels, parsed)
                self._record_manifest(prompt_ids, budgets)
                self.agreement_state.batch_cursor += 1

                budget_counts = Counter(budgets.values())
                agreements = [float(label.agreement) for label in labels.values() if label.agreement is not None]
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/round": round_id + 1,
                        "training/round_batch": cursor + 1,
                        "train/n_rollouts": self.train_rollouts,
                        "train/generate_tokens": self.train_completion_tokens,
                        "train/step_rollouts": step_rollouts,
                        "train/step_generate_tokens": step_tokens,
                        "allocation/batch_usage": step_rollouts,
                        "allocation/batch_savings": 8 * len(prompt_ids) - step_rollouts,
                        "allocation/round_usage": self.agreement_state.round_usage,
                        "allocation/round_savings": 8 * sum(len(item) for item in self.agreement_state.round_batches[: cursor + 1]) - self.agreement_state.round_usage,
                        "allocation/agreement_mean": float(np.mean(agreements)) if agreements else math.nan,
                        "allocation/coverage_mean": float(np.mean([label.coverage for label in labels.values()])),
                        "allocation/invalid_rate": float(np.mean([label.invalid_rate for label in labels.values()])),
                        "allocation/unknown_pair_rate": float(np.mean([label.unknown_pair_rate for label in labels.values()])),
                        "allocation/batching_seconds": batching_seconds if cursor == 0 else 0.0,
                    }
                )
                for budget in range(2, 9):
                    metrics[f"allocation/budget_{budget}_fraction"] = budget_counts[budget] / len(prompt_ids)
                    metrics[f"controller/reliability_{budget}"] = self.agreement_state.reliability.weights()[budget]
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                metrics.update(
                    compute_throughout_metrics(
                        batch=batch,
                        timing_raw=timing_raw,
                        n_gpus=self.resource_pool_manager.get_n_gpus(),
                    )
                )
                self._write_run_trace(
                    f"training_step_{self.global_steps:06d}.json",
                    {
                        "type": "training_step",
                        "global_step": self.global_steps,
                        "round": round_id + 1,
                        "batch_index": cursor,
                        "cumulative_rollouts": self.train_rollouts,
                        "cumulative_completion_tokens": self.train_completion_tokens,
                        "step_rollouts": step_rollouts,
                        "step_completion_tokens": step_tokens,
                        "batch_usage": step_rollouts,
                        "batch_savings": 8 * len(prompt_ids) - step_rollouts,
                        "generation_seconds": generation_seconds,
                        "controller_seconds": timing_raw["controller_predict_and_allocate"],
                        "agreement_seconds": timing_raw["agreement"],
                    },
                )
                logger.log(data=metrics, step=self.global_steps)
                progress.update(1)

                if (
                    recovery_interval > 0
                    and self.agreement_state.batch_cursor % recovery_interval == 0
                    and self.agreement_state.batch_cursor < len(self.agreement_state.round_batches)
                ):
                    self._save_checkpoint()

            round_cap = 8 * len(self.prompt_ids)
            if self.agreement_state.round_usage > round_cap:
                raise RuntimeError(f"round {round_id + 1} exceeded its Uniform-8 cap")
            val_metrics, _ = self._validation_metrics(defaultdict(float))
            if val_metrics:
                logger.log(data=val_metrics, step=self.global_steps)
                pprint(f"Round {round_id + 1} validation metrics: {val_metrics}")
                self._write_run_trace(
                    f"validation_round_{round_id + 1:02d}.json",
                    {
                        "type": "validation",
                        "round": round_id + 1,
                        "global_step": self.global_steps,
                        "cumulative_rollouts": self.train_rollouts,
                        "cumulative_completion_tokens": self.train_completion_tokens,
                        "metrics": val_metrics,
                    },
                )
            self.agreement_state.round_id += 1
            self.agreement_state.batch_cursor = 0
            self.agreement_state.round_batches = []
            self.agreement_state.round_usage = 0
            self._save_checkpoint()

        progress.close()
