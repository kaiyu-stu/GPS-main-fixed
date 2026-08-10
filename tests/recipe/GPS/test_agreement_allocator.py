import math

import pytest
import torch

from recipe.GPS.agreement_allocator import (
    AgreementController,
    ReliabilityEstimator,
    agreement_label,
    allocate_by_agreement,
    budget_from_agreement,
    canonical_answer,
    group_trajectory_weights,
    pairwise_agreement,
    random_batches,
    random_matched_allocation,
    uniform_cost_matched_allocation,
)
from recipe.GPS.math_equivalence import INVALID_ANSWER, PairRelation, equivalent, parse_answer, parse_response


@pytest.mark.parametrize(
    ("answer", "expected_kind", "expected"),
    [
        (None, "invalid", INVALID_ANSWER),
        (" 0.5 ", "number", "number:1/2"),
        ("50%", "number", "number:1/2"),
        (r"\frac{2}{4}", "number", "number:1/2"),
        (r"\boxed{\frac{2}{4}}.", "number", "number:1/2"),
        ("1,000.", "number", "number:1000/1"),
        ("(c)", "multiple_choice", "choice:C"),
        (r"\{2,1\}", "set", "set:number:1/1|number:2/1"),
        ("(1,2)", "ordered_tuple", "ordered_tuple:number:1/1|number:2/1"),
        ("[1,2]", "interval", "interval:number:1/1|number:2/1"),
    ],
)
def test_typed_canonicalizer(answer, expected_kind, expected):
    parsed = parse_answer(answer)
    assert parsed.kind == expected_kind
    assert parsed.canonical == expected
    assert canonical_answer(answer) == expected


def test_response_extraction_uses_last_answer_then_boxed_fallback():
    assert parse_response("Answer: 1\nwork\nAnswer: 2").canonical == "number:2/1"
    assert parse_response(r"work \boxed{\frac{3}{6}}").canonical == "number:1/2"
    assert parse_response("no final answer").kind == "invalid"


def test_pathological_numeric_answers_do_not_abort_parsing():
    oversized = parse_response(f"Answer: {'9' * 5000}")
    assert oversized.kind == "invalid"
    assert oversized.canonical == INVALID_ANSWER

    large_power = parse_response("Answer: 10^5000")
    assert large_power.kind == "expression"
    assert large_power.canonical == "expression:10^5000"
    assert large_power.value is None


def test_three_value_equivalence_is_conservative():
    assert equivalent(parse_answer("0.5"), parse_answer("2/4")) is PairRelation.EQUAL
    assert equivalent(parse_answer("A"), parse_answer("B")) is PairRelation.NOT_EQUAL
    assert equivalent(parse_answer("x+1"), parse_answer("1+x")) is PairRelation.EQUAL
    assert equivalent(parse_answer(r"\sin x"), parse_answer(r"\cos x")) is PairRelation.UNKNOWN


def test_equivalence_respects_units_and_real_expression_domains():
    pytest.importorskip("pint")
    assert equivalent(parse_answer("100 cm"), parse_answer("1 m")) is PairRelation.EQUAL
    assert (
        equivalent(parse_answer(r"\sin^{2}(x)+\cos^{2}(x)"), parse_answer("1"))
        is PairRelation.EQUAL
    )
    assert (
        equivalent(parse_answer(r"\frac{x^2-1}{x-1}"), parse_answer("x+1"))
        is PairRelation.NOT_EQUAL
    )


def test_pairwise_label_separates_invalid_and_unknown_pairs():
    answers = [parse_answer("1"), parse_answer("1"), parse_answer(None), parse_answer(r"\sin x")]
    label, relations = agreement_label(answers)
    assert label.equal_pairs == 1
    assert label.not_equal_pairs >= 3
    assert label.equal_pairs + label.not_equal_pairs + label.unknown_pairs == 6
    assert label.invalid_rate == 0.25
    assert label.coverage == pytest.approx((label.equal_pairs + label.not_equal_pairs) / 6)
    assert len(relations) == 6
    assert pairwise_agreement(["a", "a", None, None]) == pytest.approx(1 / 6)


def test_prompt_balanced_weights_account_for_compute_padding():
    uids = ["a"] * 2 + ["b"] * 5 + ["c"] * 8
    weights = group_trajectory_weights(uids, total_size=16)
    totals = {
        uid: sum(weight for item, weight in zip(uids, weights) if item == uid)
        for uid in set(uids)
    }
    assert len({round(value, 8) for value in totals.values()}) == 1
    assert sum(weights) / 16 == pytest.approx(1)
    assert all(math.isfinite(value) for value in weights)


def test_batching_is_deterministic_without_loss_or_duplication():
    prompt_ids = list(range(103))
    first = random_batches(prompt_ids, 20, 42, 1)
    second = random_batches(prompt_ids, 20, 42, 1)
    flattened = [item for batch in first for item in batch]
    assert first == second
    assert len(first[-1]) == 3
    assert len(flattened) == len(set(flattened)) == len(prompt_ids)
    assert random_batches(prompt_ids, 20, 42, 1) != random_batches(prompt_ids, 20, 42, 2)


def test_linear_mapping_endpoints_rounding_and_bounds():
    assert budget_from_agreement(0) == 8
    assert budget_from_agreement(1) == 2
    assert budget_from_agreement(0.25) == 7
    assert budget_from_agreement(0.75) == 4
    budgets = allocate_by_agreement(range(101), [index / 100 for index in range(101)])
    assert set(budgets.values()) <= set(range(2, 9))
    assert sum(budgets.values()) <= 8 * len(budgets)


def test_cost_matched_allocations_preserve_histogram_or_total():
    prompt_ids = list(range(7))
    source = [2, 3, 4, 5, 6, 7, 8]
    random_matched = random_matched_allocation(prompt_ids, source, seed=3, round_id=1, batch_index=2)
    assert sorted(random_matched.values()) == source
    assert random_matched == random_matched_allocation(prompt_ids, source, seed=3, round_id=1, batch_index=2)
    uniform = uniform_cost_matched_allocation(
        prompt_ids,
        sum(source),
        seed=3,
        round_id=1,
        batch_index=2,
    )
    assert sum(uniform.values()) == sum(source)
    assert max(uniform.values()) - min(uniform.values()) <= 1


def test_uniform8_subsets_produce_bounded_reliability_weights():
    answers = [parse_answer("1")] * 4 + [parse_answer("2")] * 4
    label, relations = agreement_label(answers)
    assert label.group_size == 8
    estimator = ReliabilityEstimator(coverage_threshold=0.8)
    estimator.add(answers, relations)
    weights = estimator.weights()
    assert weights[8] == 1
    assert 0 <= weights[2] <= 1
    assert weights[2] < weights[8]


def test_controller_shape_and_range():
    controller = AgreementController(embedding_dim=8, hidden_dim=4, dropout=0)
    output = controller(
        torch.randn(3, 8),
        torch.tensor([0.5, 0.2, 0.8]),
        torch.tensor([0, 1, 1]),
        torch.tensor([1 / 3] * 3),
    )
    assert output.shape == (3,)
    assert torch.all((0 <= output) & (output <= 1))
