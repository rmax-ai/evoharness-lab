"""Dataset readers with explicit split boundaries and stable errors."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from evoharness.errors import DatasetError
from evoharness.models import TaskCase

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

@dataclass(frozen=True)
class SplitData:
    tasks: tuple[TaskCase, ...]
    sha256: str


@dataclass(frozen=True)
class DevelopmentData:
    train: tuple[TaskCase, ...]
    validation: tuple[TaskCase, ...]
    train_sha256: str
    validation_sha256: str


@dataclass(frozen=True)
class DatasetValidation:
    counts: dict[str, int]
    hashes: dict[str, str]


def _validation_code(exc: ValidationError) -> str:
    first_error = exc.errors()[0]
    error_type = str(first_error.get("type", ""))
    if error_type == "missing":
        return "input.required"
    if error_type == "extra_forbidden":
        return "input.unknown_field"
    if error_type in {"bool_type", "int_type", "string_type"}:
        return "input.type"
    if error_type in {"union_tag_invalid", "union_tag_not_found"}:
        return "input.variant"
    return "input.invalid"


def _read_split(
    split_name: str,
    expected_split: str,
    data_dir: Path = DATA_DIR,
) -> SplitData:
    path = data_dir / f"{split_name}.jsonl"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetError("dataset.unavailable") from exc

    lines = raw.splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise DatasetError("dataset.invalid:input.invalid")

    tasks: list[TaskCase] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            task = TaskCase.model_validate_json(line)
        except ValidationError as exc:
            code = _validation_code(exc)
            raise DatasetError(f"dataset.invalid:{code}:line={line_number}") from exc
        if task.split != expected_split:
            raise DatasetError("dataset.invalid:split_mismatch")
        tasks.append(task)

    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise DatasetError("dataset.invalid:duplicate_task_id")
    return SplitData(tasks=tuple(tasks), sha256=hashlib.sha256(raw).hexdigest())


def _ensure_disjoint(*splits: SplitData) -> None:
    seen: set[str] = set()
    for split in splits:
        for task in split.tasks:
            if task.task_id in seen:
                raise DatasetError("dataset.invalid:overlapping_splits")
            seen.add(task.task_id)


def load_development(data_dir: Path = DATA_DIR) -> DevelopmentData:
    """Load only train and validation; this is the evolution boundary."""

    train = _read_split("train", "train", data_dir)
    validation = _read_split("validation", "validation", data_dir)
    _ensure_disjoint(train, validation)
    return DevelopmentData(
        train=train.tasks,
        validation=validation.tasks,
        train_sha256=train.sha256,
        validation_sha256=validation.sha256,
    )


def load_heldout(data_dir: Path = DATA_DIR) -> SplitData:
    """Load test cases only for post-evolution measurement."""

    return _read_split("heldout", "test", data_dir)


def validate_all_data(data_dir: Path = DATA_DIR) -> DatasetValidation:
    """Validate all fixed files without exposing test outcomes to evolution."""

    train = _read_split("train", "train", data_dir)
    validation = _read_split("validation", "validation", data_dir)
    heldout = _read_split("heldout", "test", data_dir)
    _ensure_disjoint(train, validation, heldout)
    return DatasetValidation(
        counts={
            "train": len(train.tasks),
            "validation": len(validation.tasks),
            "test": len(heldout.tasks),
        },
        hashes={
            "train": train.sha256,
            "validation": validation.sha256,
            "test": heldout.sha256,
        },
    )
