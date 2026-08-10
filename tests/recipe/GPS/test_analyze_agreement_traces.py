import json

from recipe.GPS.analyze_agreement_traces import analyze


def test_trace_analysis_reports_controller_and_allocation_metrics(tmp_path):
    records = [
        {
            "round": 2,
            "budget": budget,
            "group_size": budget,
            "predicted_agreement": prediction,
            "agreement": target,
            "controller_label_used": True,
            "controller_holdout": holdout,
            "coverage": 1.0,
            "invalid_rate": 0.0,
            "unknown_pair_rate": 0.0,
        }
        for budget, prediction, target, holdout in [
            (2, 0.9, 1.0, False),
            (5, 0.4, 0.5, False),
            (8, 0.1, 0.0, True),
        ]
    ]
    path = tmp_path / "step_000001.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    (tmp_path / "training_step_000001.json").write_text(
        json.dumps(
            {
                "type": "training_step",
                "cumulative_completion_tokens": 100,
                "generation_seconds": 2.0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "validation_round_01.json").write_text(
        json.dumps(
            {
                "type": "validation",
                "cumulative_completion_tokens": 100,
                "metrics": {"acc": 0.5},
            }
        ),
        encoding="utf-8",
    )
    report = analyze(str(tmp_path))
    assert report["controller"]["all"]["count"] == 3
    assert report["controller"]["holdout"]["count"] == 1
    assert report["allocation_by_round"]["2"]["usage"] == 15
    assert report["allocation_by_round"]["2"]["savings"] == 9
    assert report["latency"]["generation_p95_seconds"] == 2.0
    assert report["token_aligned_validation"][0]["metrics"]["acc"] == 0.5
