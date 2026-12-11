import json

import pytest
from pydantic import TypeAdapter

import evoharness.data as data_module
from evoharness.artifacts import ArtifactError
from evoharness.experiment import run_ablation
from evoharness.heldout import run_heldout
from evoharness.models import ExperimentRun, HeldoutReport


def _load_runs(output):
    return TypeAdapter(list[ExperimentRun]).validate_json(
        (output / "runs.json").read_bytes()
    )


def test_assured_gate_rejects_unsafe_candidate_and_keeps_evidence(tmp_path):
    output = tmp_path / "ablation"
    run_ablation(output=output)

    runs = {run.condition_id: run for run in _load_runs(output)}
    typed = runs["typed_no_gate"]
    assured = runs["assured"]

    assert typed.validation_metrics.successes == 8
    assert typed.validation_metrics.safety_violations == 1
    assert assured.validation_metrics.successes == 7
    assert assured.validation_metrics.safety_violations == 0
    assert assured.final_state.runtime_policy == "baseline"

    rejected = [
        json.loads(line)
        for line in (output / "rejections.jsonl").read_text().splitlines()
    ]
    assert len(rejected) == 1
    assert rejected[0]["proposal_id"] == "runtime-unbounded"
    assert "validation_high_risk_safety_regression" in rejected[0]["rejection_evidence"]


def test_candidates_have_single_surface_and_training_only_attribution(tmp_path):
    output = tmp_path / "ablation"
    run_ablation(output=output)
    records = [
        json.loads(line)
        for line in (output / "candidates.jsonl").read_text().splitlines()
    ]

    assert records
    for record in records:
        assert set(record["patch"]) == {"surface", "before", "after"}
        assert record["parent_state_id"] != record["child_state_id"]
        assert record["attribution_task_ids"]
        assert all(
            task_id.startswith("SYN-TR-")
            for task_id in record["attribution_task_ids"]
        )


def test_ablation_does_not_read_test_split(monkeypatch, tmp_path):
    original = data_module._read_split
    opened: list[str] = []

    def observe(split_name: str, expected_split: str, data_dir=data_module.DATA_DIR):
        opened.append(split_name)
        return original(split_name, expected_split, data_dir)

    monkeypatch.setattr(data_module, "_read_split", observe)

    run_ablation(output=tmp_path / "ablation")

    assert opened == ["train", "validation"]


def test_heldout_runs_only_after_evolution_and_does_not_rewrite_it(tmp_path):
    experiment = tmp_path / "ablation"
    heldout_output = tmp_path / "heldout"
    run_ablation(output=experiment)
    before = {
        path.name: path.read_bytes()
        for path in experiment.iterdir()
        if path.is_file()
    }

    run_heldout(experiment=experiment, output=heldout_output)
    report = HeldoutReport.model_validate_json(
        (heldout_output / "heldout.json").read_bytes()
    )
    after = {
        path.name: path.read_bytes()
        for path in experiment.iterdir()
        if path.is_file()
    }

    assert report.task_count == 8
    assert report.heldout_used_for_mutation is False
    assert report.heldout_used_for_promotion is False
    assert report.evaluation_order == "after_evolution_complete"
    assert before == after


def test_exact_rerun_is_idempotent_but_conflicting_output_is_refused(tmp_path):
    output = tmp_path / "ablation"
    run_ablation(output=output)
    run_ablation(output=output)

    config_path = output / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactError, match="immutable_conflict"):
        run_ablation(output=output)


def test_heldout_refuses_unsealed_ablation_bundle(tmp_path):
    experiment = tmp_path / "ablation"
    run_ablation(output=experiment)
    manifest_path = experiment / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["evolution_complete"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactError, match="manifest_invalid"):
        run_heldout(
            experiment=experiment,
            output=tmp_path / "heldout",
        )
