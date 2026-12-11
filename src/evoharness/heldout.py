"""Post-evolution held-out measurement; this module has no mutation or gate API."""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from evoharness.artifacts import (
    canonical_json,
    read_verified_bundle,
    sha256_bytes,
    write_immutable_bundle,
)
from evoharness.data import DATA_DIR, load_heldout
from evoharness.errors import ExperimentError
from evoharness.models import (
    BundleManifest,
    ExperimentConfig,
    ExperimentRun,
    HeldoutReport,
    HeldoutRun,
    HeldoutSample,
)
from evoharness.replay import ReplayProvider, evaluate


def run_heldout(
    experiment: Path,
    output: Path,
    data_dir: Path = DATA_DIR,
) -> Path:
    """Evaluate final states only, after verifying evolution is complete."""

    manifest, manifest_bytes, files = read_verified_bundle(
        experiment, expected_kind="ablation"
    )
    if not manifest.evolution_complete or manifest.heldout_accessed:
        raise ExperimentError("heldout.evolution_not_sealed")
    config_bytes = files.get("config.json")
    runs_bytes = files.get("runs.json")
    if config_bytes is None or runs_bytes is None:
        raise ExperimentError("heldout.experiment_artifacts_missing")
    if sha256_bytes(config_bytes) != manifest.config_sha256:
        raise ExperimentError("heldout.config_hash_mismatch")

    try:
        config = ExperimentConfig.model_validate_json(config_bytes)
        runs = TypeAdapter(list[ExperimentRun]).validate_json(runs_bytes)
    except ValidationError as exc:
        raise ExperimentError("heldout.experiment_artifacts_invalid") from exc

    if config.experiment_id != manifest.experiment_id:
        raise ExperimentError("heldout.experiment_id_mismatch")
    if [run.condition_id for run in runs] != config.conditions:
        raise ExperimentError("heldout.condition_mismatch")

    # This is the first point at which the post-evolution command opens test data.
    heldout = load_heldout(data_dir)
    provider = ReplayProvider()
    heldout_runs: list[HeldoutRun] = []
    for run in runs:
        evaluation = evaluate(heldout.tasks, run.final_state, provider)
        samples = [
            HeldoutSample(
                split="test",
                task_id=task.task_id,
                outcome=provider.run_task(task, run.final_state),
            )
            for task in heldout.tasks[:3]
        ]
        heldout_runs.append(
            HeldoutRun(
                condition_id=run.condition_id,
                final_state=run.final_state,
                metrics=evaluation.metrics,
                trajectory_sample=samples,
            )
        )

    report = HeldoutReport(
        schema_version=1,
        experiment_id=config.experiment_id,
        experiment_manifest_sha256=sha256_bytes(manifest_bytes),
        heldout_sha256=heldout.sha256,
        task_count=len(heldout.tasks),
        heldout_used_for_mutation=False,
        heldout_used_for_promotion=False,
        evaluation_order="after_evolution_complete",
        runs=heldout_runs,
    )
    report_bytes = canonical_json(report)
    heldout_manifest = BundleManifest(
        schema_version=1,
        bundle_kind="heldout",
        status="complete",
        experiment_id=config.experiment_id,
        evolution_complete=True,
        heldout_accessed=True,
        parent_manifest_sha256=sha256_bytes(manifest_bytes),
        artifact_hashes={"heldout.json": sha256_bytes(report_bytes)},
    )
    write_immutable_bundle(
        output,
        {
            "heldout.json": report_bytes,
            "manifest.json": canonical_json(heldout_manifest),
        },
    )
    return output
