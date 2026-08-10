"""Agreement labels, deterministic batching, and fixed-cap rollout allocation."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .math_equivalence import (
    CANONICALIZER_VERSION,
    EQUIVALENCE_CHECKER_VERSION,
    INVALID_ANSWER,
    PairRelation,
    ParsedAnswer,
    equivalent,
    extract_final_answer,
    parse_answer,
    parse_response,
)


@dataclass(frozen=True)
class AgreementLabel:
    agreement: float | None
    coverage: float
    group_size: int
    invalid_rate: float
    unknown_pair_rate: float
    equal_pairs: int
    not_equal_pairs: int
    unknown_pairs: int
    canonicalizer_version: str = CANONICALIZER_VERSION
    equivalence_checker_version: str = EQUIVALENCE_CHECKER_VERSION

    def is_usable(self, coverage_threshold: float = 0.8) -> bool:
        return self.agreement is not None and self.coverage >= coverage_threshold

    def to_dict(self) -> dict:
        return asdict(self)


def relation_matrix(
    answers: Sequence[ParsedAnswer],
    *,
    timeout_seconds: float = 1.0,
) -> dict[tuple[int, int], PairRelation]:
    return {
        (left, right): equivalent(answers[left], answers[right], timeout_seconds=timeout_seconds)
        for left in range(len(answers))
        for right in range(left + 1, len(answers))
    }


def agreement_from_relations(
    answers: Sequence[ParsedAnswer],
    relations: dict[tuple[int, int], PairRelation],
    indices: Sequence[int] | None = None,
) -> AgreementLabel:
    positions = tuple(range(len(answers))) if indices is None else tuple(map(int, indices))
    if len(positions) < 2:
        raise ValueError("pairwise agreement requires at least two answers")
    counts = Counter(
        relations[(min(left, right), max(left, right))]
        for left, right in itertools.combinations(positions, 2)
    )
    equal_pairs = counts[PairRelation.EQUAL]
    not_equal_pairs = counts[PairRelation.NOT_EQUAL]
    unknown_pairs = counts[PairRelation.UNKNOWN]
    decided_pairs = equal_pairs + not_equal_pairs
    total_pairs = math.comb(len(positions), 2)
    invalid = sum(answers[index].kind == "invalid" for index in positions)
    return AgreementLabel(
        agreement=equal_pairs / decided_pairs if decided_pairs else None,
        coverage=decided_pairs / total_pairs,
        group_size=len(positions),
        invalid_rate=invalid / len(positions),
        unknown_pair_rate=unknown_pairs / total_pairs,
        equal_pairs=equal_pairs,
        not_equal_pairs=not_equal_pairs,
        unknown_pairs=unknown_pairs,
    )


def agreement_label(
    answers: Sequence[ParsedAnswer],
    *,
    timeout_seconds: float = 1.0,
) -> tuple[AgreementLabel, dict[tuple[int, int], PairRelation]]:
    relations = relation_matrix(answers, timeout_seconds=timeout_seconds)
    return agreement_from_relations(answers, relations), relations


def canonical_answer(answer: object) -> str:
    return parse_answer(answer).canonical


def canonical_answer_from_response(response: str) -> str:
    return parse_response(response).canonical


def pairwise_agreement(answers: Sequence[object]) -> float:
    parsed = [parse_answer(answer) for answer in answers]
    label, _ = agreement_label(parsed)
    return float(label.agreement) if label.agreement is not None else math.nan


def group_trajectory_weights(uids: Sequence[object], total_size: int | None = None) -> list[float]:
    """Weights whose mean gives an equal-weight mean over prompts."""
    counts = Counter(str(uid) for uid in uids)
    denominator = int(total_size) if total_size is not None else len(uids)
    if denominator < len(uids):
        raise ValueError("total_size cannot be smaller than the number of real trajectories")
    num_prompts = len(counts)
    return [denominator / (num_prompts * counts[str(uid)]) for uid in uids]


class AgreementController(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.embedding_norm = nn.LayerNorm(embedding_dim)
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            [
                self.embedding_norm(embeddings.float()),
                history.float().unsqueeze(-1),
                history_mask.float().unsqueeze(-1),
                progress.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.predictor(features).squeeze(-1)


def random_batches(prompt_ids: Sequence[int], batch_size: int, seed: int, round_id: int) -> list[list[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    shuffled = [int(value) for value in prompt_ids]
    random.Random((int(seed) << 16) ^ int(round_id)).shuffle(shuffled)
    return [shuffled[offset : offset + batch_size] for offset in range(0, len(shuffled), batch_size)]


def round_half_up(value: float) -> int:
    return math.floor(float(value) + 0.5)


def budget_from_agreement(agreement: float, min_budget: int = 2, max_budget: int = 8) -> int:
    if min_budget < 2 or max_budget < min_budget:
        raise ValueError("budgets must satisfy 2 <= min_budget <= max_budget")
    clipped = min(max(float(agreement), 0.0), 1.0)
    continuous = min_budget + (max_budget - min_budget) * (1.0 - clipped)
    return min(max(round_half_up(continuous), min_budget), max_budget)


def allocate_by_agreement(
    prompt_ids: Sequence[int],
    agreements: Sequence[float],
    min_budget: int = 2,
    max_budget: int = 8,
) -> dict[int, int]:
    if len(prompt_ids) != len(agreements):
        raise ValueError("prompt_ids and agreements must have equal length")
    return {
        int(prompt_id): budget_from_agreement(value, min_budget, max_budget)
        for prompt_id, value in zip(prompt_ids, agreements)
    }


def random_matched_allocation(
    prompt_ids: Sequence[int],
    source_budgets: Sequence[int],
    *,
    seed: int,
    round_id: int,
    batch_index: int,
) -> dict[int, int]:
    if len(prompt_ids) != len(source_budgets):
        raise ValueError("prompt ids and source budgets must have equal length")
    shuffled = list(map(int, source_budgets))
    random.Random((int(seed) << 24) ^ (int(round_id) << 12) ^ int(batch_index)).shuffle(shuffled)
    return dict(zip(map(int, prompt_ids), shuffled))


def uniform_cost_matched_allocation(
    prompt_ids: Sequence[int],
    total_budget: int,
    *,
    seed: int,
    round_id: int,
    batch_index: int,
    min_budget: int = 2,
    max_budget: int = 8,
) -> dict[int, int]:
    count = len(prompt_ids)
    if count == 0:
        return {}
    base, remainder = divmod(int(total_budget), count)
    if base < min_budget or base + bool(remainder) > max_budget:
        raise ValueError("matched total cannot be represented within the budget bounds")
    values = [base + 1] * remainder + [base] * (count - remainder)
    random.Random((int(seed) << 24) ^ (int(round_id) << 12) ^ int(batch_index)).shuffle(values)
    return dict(zip(map(int, prompt_ids), values))


@dataclass
class ReliabilityEstimator:
    """Accumulate Uniform-8 subset error without retaining response text."""

    coverage_threshold: float = 0.8
    squared_error_sum: dict[int, float] = field(default_factory=lambda: {size: 0.0 for size in range(2, 9)})
    sample_count: dict[int, int] = field(default_factory=lambda: {size: 0 for size in range(2, 9)})

    def add(self, answers: Sequence[ParsedAnswer], relations: dict[tuple[int, int], PairRelation]) -> None:
        if len(answers) != 8:
            raise ValueError("reliability calibration requires Uniform-8 groups")
        reference = agreement_from_relations(answers, relations)
        if not reference.is_usable(self.coverage_threshold):
            return
        for size in range(2, 9):
            for indices in itertools.combinations(range(8), size):
                candidate = agreement_from_relations(answers, relations, indices)
                if not candidate.is_usable(self.coverage_threshold):
                    continue
                error = float(candidate.agreement) - float(reference.agreement)
                self.squared_error_sum[size] += error * error
                self.sample_count[size] += 1

    def weights(self) -> dict[int, float]:
        return {
            size: max(0.0, 1.0 - self.squared_error_sum[size] / self.sample_count[size])
            if self.sample_count[size]
            else 1.0
            for size in range(2, 9)
        }

    def state_dict(self) -> dict:
        return {
            "coverage_threshold": self.coverage_threshold,
            "squared_error_sum": self.squared_error_sum,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_state_dict(cls, value: dict) -> ReliabilityEstimator:
        estimator = cls(coverage_threshold=float(value["coverage_threshold"]))
        estimator.squared_error_sum = {int(key): float(item) for key, item in value["squared_error_sum"].items()}
        estimator.sample_count = {int(key): int(item) for key, item in value["sample_count"].items()}
        return estimator


def update_history(previous: float, agreement: float, has_history: bool, decay: float = 0.8) -> float:
    return decay * previous + (1 - decay) * agreement if has_history else agreement


def mean_absolute_error(prediction: Sequence[float], target: Sequence[float]) -> float:
    if not prediction:
        return math.nan
    return float(np.mean(np.abs(np.asarray(prediction) - np.asarray(target))))


__all__ = [
    "AgreementController",
    "AgreementLabel",
    "INVALID_ANSWER",
    "PairRelation",
    "ParsedAnswer",
    "ReliabilityEstimator",
    "agreement_from_relations",
    "agreement_label",
    "allocate_by_agreement",
    "budget_from_agreement",
    "canonical_answer",
    "canonical_answer_from_response",
    "extract_final_answer",
    "group_trajectory_weights",
    "pairwise_agreement",
    "parse_response",
    "random_batches",
    "random_matched_allocation",
    "round_half_up",
    "uniform_cost_matched_allocation",
    "update_history",
]
