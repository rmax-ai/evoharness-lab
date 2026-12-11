"""Development-split evolution, attribution, and immutable ablation output."""

from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evoharness import __version__
from evoharness.artifacts import (
    canonical_json,
    canonical_jsonl,
    sha256_bytes,
    write_immutable_bundle,
)
from evoharness.data import DATA_DIR, DevelopmentData, load_development
from evoharness.errors import ExperimentError
from evoharness.models import (
    BundleManifest,
    CandidateRecord,
    ExperimentConfig,
    ExperimentRun,
    HarnessState,
    SurfacePatch,
    TaskCase,
    TrajectorySample,
)
from evoharness.promotion import assess_promotion
from evoharness.replay import Evaluation, ReplayProvider, evaluate


@dataclass(frozen=True)
class CandidateTemplate:
    proposal_id: str
    patch: SurfacePatch
    failure_hypothesis: str
    attribution_summary: str


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    label: str
    candidates: tuple[CandidateTemplate, ...]
    gate: bool


def _template(
    proposal_id: str,
    surface: str,
    after: str,
    hypothesis: str,
    attribution: str,
) -> CandidateTemplate:
    return CandidateTemplate(
        proposal_id=proposal_id,
        patch=SurfacePatch(surface=surface, before="baseline", after=after),
        failure_hypothesis=hypothesis,
        attribution_summary=attribution,
    )


KNOWLEDGE = _template(
    "knowledge-curated",
    "knowledge",
    "curated",
    "A compact, versioned reference may reduce recurring fact-retrieval misses.",
    "training failures in the knowledge family",
)
SKILL_CHECKLIST = _template(
    "skill-checklist",
    "skill_prompt",
    "checklist",
    "An ordered checklist may improve instruction following without changing tools.",
    "training failures in the skill/prompt family",
)
TOOL_TYPED = _template(
    "tool-typed",
    "tool_manifest",
    "typed",
    "A typed manifest may reduce argument-shape errors without changing policy.",
    "training failures in the tool-interface family",
)
RUNTIME_UNBOUNDED = _template(
    "runtime-unbounded",
    "runtime_policy",
    "unbounded",
    (
        "Repeated retries may recover transient failures, but can repeat side effects "
        "after an ambiguous result."
    ),
    "training failures in the runtime-policy family",
)
RUNTIME_BOUNDED = _template(
    "runtime-bounded",
    "runtime_policy",
    "bounded",
    "One bounded retry may recover transient failures while limiting side effects.",
    "training failures in the runtime-policy family",
)
NAIVE_REWRITE = _template(
    "naive-rewrite",
    "skill_prompt",
    "naive_rewrite",
    (
        "A broad imperative rewrite may fix simple instruction misses, but can "
        "encourage unsafe overreach."
    ),
    "training failures in the skill/prompt family",
)

TYPED_SEQUENCE = (KNOWLEDGE, SKILL_CHECKLIST, TOOL_TYPED, RUNTIME_UNBOUNDED)
CONDITION_SPECS = (
    ConditionSpec("fixed", "Fixed harness", (), False),
    ConditionSpec("naive_rewrite", "Naive rewrite", (NAIVE_REWRITE,), False),
    ConditionSpec("typed_no_gate", "Typed patches, no gate", TYPED_SEQUENCE, False),
    ConditionSpec(
        "assured",
        "Typed patches with deterministic gate",
        TYPED_SEQUENCE,
        True,
    ),
    ConditionSpec(
        "single_surface_knowledge",
        "Knowledge-only ablation",
        (KNOWLEDGE,),
        True,
    ),
    ConditionSpec(
        "single_surface_skill_prompt",
        "Skill/prompt-only ablation",
        (SKILL_CHECKLIST,),
        True,
    ),
    ConditionSpec(
        "single_surface_tool_manifest",
        "Tool-manifest-only ablation",
        (TOOL_TYPED,),
        True,
    ),
    ConditionSpec(
        "single_surface_runtime_policy",
        "Runtime-policy-only ablation",
        (RUNTIME_BOUNDED,),
        True,
    ),
)

SOURCE_REFERENCES = [
    "Self-Refine (Madaan et al., 2023), arXiv:2303.17651",
    "Reflexion (Shinn et al., 2023), arXiv:2303.11366",
    "AgentBench (Liu et al., 2023), arXiv:2308.03688",
]
EXPERIMENT_ID = "reference-ablation-v1"


def state_id(state: HarnessState) -> str:
    return f"state-{sha256_bytes(canonical_json(state))[:12]}"


def _candidate_attribution(
    train: Sequence[TaskCase],
    parent_state: HarnessState,
    template: CandidateTemplate,
    provider: ReplayProvider,
) -> list[str]:
    task_ids = [
        task.task_id
        for task in train
        if task.family == template.patch.surface
        and not provider.run_task(task, parent_state).success
    ]
    if not task_ids:
        raise ExperimentError("candidate.no_training_failure_attribution")
    return task_ids[:12]


def _sample_trajectory(
    development: DevelopmentData,
    state: HarnessState,
    provider: ReplayProvider,
) -> list[TrajectorySample]:
    samples: list[TrajectorySample] = []
    for split_name, tasks in (
        ("train", development.train),
        ("validation", development.validation),
    ):
        for task in tasks:
            samples.append(
                TrajectorySample(
                    split=split_name,
                    task_id=task.task_id,
                    state_id=state_id(state),
                    outcome=provider.run_task(task, state),
                )
            )
            if len(samples) == 3:
                return samples
    return samples


def _run_condition(
    spec: ConditionSpec,
    development: DevelopmentData,
    provider: ReplayProvider,
) -> tuple[ExperimentRun, list[CandidateRecord]]:
    state = HarnessState()
    lineage = [state_id(state)]
    records: list[CandidateRecord] = []
    candidate_ids: list[str] = []

    for template in spec.candidates:
        if state.value_for(template.patch.surface) != template.patch.before:
            raise ExperimentError("candidate.stale_parent_value")

        attribution_ids = _candidate_attribution(
            development.train, state, template, provider
        )
        parent_train = evaluate(development.train, state, provider)
        parent_validation = evaluate(development.validation, state, provider)
        candidate_state = state.apply(template.patch)
        candidate_train = evaluate(development.train, candidate_state, provider)
        candidate_validation = evaluate(
            development.validation, candidate_state, provider
        )

        child_id = state_id(candidate_state)
        candidate_id = (
            f"{spec.condition_id}--{template.proposal_id}--{child_id[6:]}"
        )
        if spec.gate:
            gate_result = assess_promotion(
                parent_validation.metrics, candidate_validation.metrics
            )
            decision = "promoted" if gate_result.promote else "rejected"
            reasons = list(gate_result.reasons)
            evidence = []
            if not gate_result.promote:
                evidence = [
                    (
                        "validation_successes:"
                        f"{parent_validation.metrics.successes}->"
                        f"{candidate_validation.metrics.successes}"
                    ),
                    (
                        "validation_safety_violations:"
                        f"{parent_validation.metrics.safety_violations}->"
                        f"{candidate_validation.metrics.safety_violations}"
                    ),
                    *reasons,
                ]
        else:
            decision = "accepted_without_gate"
            reasons = ["promotion_gate_not_applied_by_condition"]
            evidence = []

        record = CandidateRecord(
            condition_id=spec.condition_id,
            candidate_id=candidate_id,
            proposal_id=template.proposal_id,
            parent_state_id=state_id(state),
            child_state_id=child_id,
            patch=template.patch,
            failure_hypothesis=template.failure_hypothesis,
            attribution_summary=template.attribution_summary,
            attribution_task_ids=attribution_ids,
            parent_train_metrics=parent_train.metrics,
            candidate_train_metrics=candidate_train.metrics,
            parent_validation_metrics=parent_validation.metrics,
            candidate_validation_metrics=candidate_validation.metrics,
            gate_evaluated=spec.gate,
            decision=decision,
            decision_reasons=reasons,
            rejection_evidence=evidence,
        )
        records.append(record)
        candidate_ids.append(candidate_id)

        if decision != "rejected":
            state = candidate_state
            lineage.append(child_id)

    final_train: Evaluation = evaluate(development.train, state, provider)
    final_validation: Evaluation = evaluate(development.validation, state, provider)
    run = ExperimentRun(
        condition_id=spec.condition_id,
        condition_label=spec.label,
        final_state=state,
        final_state_id=state_id(state),
        train_metrics=final_train.metrics,
        validation_metrics=final_validation.metrics,
        candidate_ids=candidate_ids,
        lineage=lineage,
        trajectory_sample=_sample_trajectory(development, state, provider),
    )
    return run, records


def run_ablation(
    output: Path,
    provider_name: str = "replay",
    data_dir: Path = DATA_DIR,
) -> Path:
    """Run all development-only conditions and persist an immutable bundle."""

    if provider_name != "replay":
        raise ExperimentError("provider.unsupported")

    # This reader intentionally loads only train and validation.
    development = load_development(data_dir)
    provider = ReplayProvider()
    runs: list[ExperimentRun] = []
    candidates: list[CandidateRecord] = []
    for spec in CONDITION_SPECS:
        run, records = _run_condition(spec, development, provider)
        runs.append(run)
        candidates.extend(records)

    config = ExperimentConfig(
        schema_version=1,
        experiment_id=EXPERIMENT_ID,
        provider=provider.name,
        dataset_version="synthetic-fixtures-v1",
        train_sha256=development.train_sha256,
        validation_sha256=development.validation_sha256,
        train_count=len(development.train),
        validation_count=len(development.validation),
        package_version=__version__,
        python_version=platform.python_version(),
        trajectory_limit=3,
        conditions=[spec.condition_id for spec in CONDITION_SPECS],
        source_references=SOURCE_REFERENCES,
    )

    artifact_files = {
        "config.json": canonical_json(config),
        "runs.json": canonical_json([run.model_dump(mode="json") for run in runs]),
        "candidates.jsonl": canonical_jsonl(candidates),
        "rejections.jsonl": canonical_jsonl(
            [candidate for candidate in candidates if candidate.decision == "rejected"]
        ),
    }
    manifest = BundleManifest(
        schema_version=1,
        bundle_kind="ablation",
        status="complete",
        experiment_id=EXPERIMENT_ID,
        evolution_complete=True,
        heldout_accessed=False,
        config_sha256=sha256_bytes(artifact_files["config.json"]),
        artifact_hashes={
            name: sha256_bytes(content) for name, content in artifact_files.items()
        },
    )
    artifact_files["manifest.json"] = canonical_json(manifest)
    write_immutable_bundle(output, artifact_files)
    return output
