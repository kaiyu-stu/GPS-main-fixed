"""Aggregate controller, label, and allocation diagnostics from rollout traces."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


def _calibration_error(predictions: np.ndarray, targets: np.ndarray, bins: int = 10) -> float:
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    total = len(predictions)
    error = 0.0
    for index in range(bins):
        upper_inclusive = index == bins - 1
        mask = (predictions >= boundaries[index]) & (
            predictions <= boundaries[index + 1] if upper_inclusive else predictions < boundaries[index + 1]
        )
        if mask.any():
            error += mask.sum() / total * abs(predictions[mask].mean() - targets[mask].mean())
    return float(error)


def _prediction_metrics(records: list[dict]) -> dict:
    usable = [
        record
        for record in records
        if record.get("predicted_agreement") is not None
        and record.get("agreement") is not None
        and record.get("controller_label_used", False)
    ]
    if not usable:
        return {"count": 0}
    prediction = np.asarray([record["predicted_agreement"] for record in usable], dtype=float)
    target = np.asarray([record["agreement"] for record in usable], dtype=float)
    errors = prediction - target
    spearman = float(spearmanr(prediction, target).statistic)
    kendall = float(kendalltau(prediction, target).statistic)
    return {
        "count": len(usable),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "spearman": spearman if math.isfinite(spearman) else None,
        "kendall": kendall if math.isfinite(kendall) else None,
        "calibration_error_10_bin": _calibration_error(prediction, target),
    }


def analyze(trace_dir: str) -> dict:
    paths = sorted(Path(trace_dir).glob("step_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no step traces found in {trace_dir}")
    records = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_size: dict[int, list[dict]] = defaultdict(list)
    by_round: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_size[int(record["group_size"])].append(record)
        by_round[int(record["round"])].append(record)

    allocation = {}
    for round_id, values in sorted(by_round.items()):
        histogram = Counter(int(record["budget"]) for record in values)
        allocation[str(round_id)] = {
            "prompts": len(values),
            "usage": sum(int(record["budget"]) for record in values),
            "savings": 8 * len(values) - sum(int(record["budget"]) for record in values),
            "budget_histogram": {str(size): histogram[size] for size in range(2, 9)},
            "coverage_mean": float(np.mean([record["coverage"] for record in values])),
            "invalid_rate_mean": float(np.mean([record["invalid_rate"] for record in values])),
            "unknown_pair_rate_mean": float(np.mean([record["unknown_pair_rate"] for record in values])),
        }

    holdout = [record for record in records if record.get("controller_holdout") is True]
    train = [record for record in records if record.get("controller_holdout") is False]
    training_steps = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(trace_dir).glob("training_step_*.json"))
    ]
    validation_points = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(trace_dir).glob("validation_round_*.json"))
    ]
    generation_seconds = np.asarray([record["generation_seconds"] for record in training_steps], dtype=float)
    return {
        "trace_files": len(paths),
        "records": len(records),
        "controller": {
            "all": _prediction_metrics(records),
            "train": _prediction_metrics(train),
            "holdout": _prediction_metrics(holdout),
            "by_group_size": {str(size): _prediction_metrics(values) for size, values in sorted(by_size.items())},
        },
        "allocation_by_round": allocation,
        "latency": {
            "generation_p50_seconds": float(np.quantile(generation_seconds, 0.5)) if len(generation_seconds) else None,
            "generation_p95_seconds": float(np.quantile(generation_seconds, 0.95)) if len(generation_seconds) else None,
        },
        "token_aligned_training_steps": training_steps,
        "token_aligned_validation": validation_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace_dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = analyze(args.trace_dir)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
