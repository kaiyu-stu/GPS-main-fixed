from pathlib import Path

import datasets

from recipe.GPS.data_preprocess.dapo_math import _load_source, prepare_datasets


def test_prepare_datasets_keeps_math500_out_of_train_and_dev(tmp_path: Path):
    dapo_rows = [
        {"problem": "Locked evaluation problem", "answer": "1", "extra_info": {"index": "locked"}},
        {"problem": "Training problem alpha", "answer": "2", "extra_info": {"index": "alpha"}},
        {"problem": "Training problem alpha", "answer": "2", "extra_info": {"index": "alpha"}},
        {"problem": "Training problem alpha", "answer": "2", "extra_info": {"index": "alpha-copy"}},
        {"problem": "Training problem beta", "answer": "3", "extra_info": {"index": "beta"}},
        {"problem": "Training problem gamma", "answer": "4", "extra_info": {"index": "gamma"}},
    ]
    math_rows = [{"problem": "Locked evaluation problem", "answer": "1"}]
    dapo_file = tmp_path / "dapo.parquet"
    math_file = tmp_path / "math.parquet"
    datasets.Dataset.from_list(dapo_rows).to_parquet(str(dapo_file))
    datasets.Dataset.from_list(math_rows).to_parquet(str(math_file))

    output_dir = tmp_path / "output"
    report = prepare_datasets(
        str(dapo_file),
        str(math_file),
        str(output_dir),
        allocator_dev_size=1,
        seed=7,
        near_duplicate_threshold=1.0,
    )

    assert report["exact_duplicates_removed"] == 1
    assert report["source_repetitions_removed"] == 1
    assert report["duplicate_source_prompts_removed"] == 1
    assert report["dapo_unique_rows"] == 4
    assert report["train_rows"] == 2
    assert report["allocator_dev_rows"] == 1
    train = datasets.load_dataset(
        "parquet", data_files=str(output_dir / "dapo_math_17k" / "train.parquet"), split="train"
    )
    dev = datasets.load_dataset(
        "parquet", data_files=str(output_dir / "dapo_math_17k" / "allocator_dev.parquet"), split="train"
    )
    test = datasets.load_dataset(
        "parquet", data_files=str(output_dir / "math500" / "test.parquet"), split="train"
    )
    assert len(train) == 2
    assert len(dev) == 1
    assert len(test) == 1
    assert all(row["data_source"] == "math_dapo" for row in [*train, *dev, *test])
    assert all("Locked evaluation problem" not in row["prompt"][0]["content"] for row in [*train, *dev])
    assert 'after "Answer:"' in test[0]["prompt"][0]["content"]


def test_local_snapshot_ignores_dataset_metadata_json(tmp_path: Path):
    snapshot = tmp_path / "MATH-500"
    snapshot.mkdir()
    (snapshot / "dataset_infos.json").write_text('{"default": {"features": {}}}', encoding="utf-8")
    (snapshot / "test.jsonl").write_text(
        '{"problem": "A problem", "answer": "5", "solution": "Answer"}\n', encoding="utf-8"
    )

    loaded = _load_source(str(snapshot), "test")
    assert len(loaded) == 1
    assert loaded[0]["problem"] == "A problem"
