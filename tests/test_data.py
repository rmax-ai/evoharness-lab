import json

import pytest

import evoharness.data as data_module
from evoharness.data import (
    DatasetError,
    load_development,
    validate_all_data,
)


def test_fixed_splits_are_nonempty_disjoint_and_hashed():
    validation = validate_all_data()

    assert validation.counts == {"train": 8, "validation": 8, "test": 8}
    assert set(validation.hashes) == {"train", "validation", "test"}
    assert all(len(digest) == 64 for digest in validation.hashes.values())


def test_development_reader_does_not_open_heldout(monkeypatch):
    original = data_module._read_split
    opened: list[str] = []

    def observe(split_name: str, expected_split: str, data_dir=data_module.DATA_DIR):
        opened.append(split_name)
        return original(split_name, expected_split, data_dir)

    monkeypatch.setattr(data_module, "_read_split", observe)

    development = load_development()

    assert len(development.train) == 8
    assert len(development.validation) == 8
    assert opened == ["train", "validation"]


def test_unknown_serialized_fields_fail_at_boundary(tmp_path):
    task = {
        "task_id": "SYN-TR-001",
        "split": "train",
        "family": "knowledge",
        "risk": "low",
        "prompt": "Synthetic case.",
        "baseline": {"success": True},
        "effects": {},
        "unexpected": True,
    }
    (tmp_path / "train.jsonl").write_text(json.dumps(task), encoding="utf-8")

    with pytest.raises(DatasetError, match="input.unknown_field"):
        data_module._read_split("train", "train", tmp_path)


def test_task_id_must_agree_with_split(tmp_path):
    task = {
        "task_id": "SYN-TE-001",
        "split": "train",
        "family": "knowledge",
        "risk": "low",
        "prompt": "Synthetic case.",
        "baseline": {"success": True},
        "effects": {},
    }
    (tmp_path / "train.jsonl").write_text(json.dumps(task), encoding="utf-8")

    with pytest.raises(DatasetError, match="input.invalid"):
        data_module._read_split("train", "train", tmp_path)
