"""Strict schemas for serialized fixtures and experiment artifacts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Surface(str):
    """Names for independently mutable harness surfaces."""

    KNOWLEDGE = "knowledge"
    SKILL_PROMPT = "skill_prompt"
    TOOL_MANIFEST = "tool_manifest"
    RUNTIME_POLICY = "runtime_policy"


SURFACES = (
    Surface.KNOWLEDGE,
    Surface.SKILL_PROMPT,
    Surface.TOOL_MANIFEST,
    Surface.RUNTIME_POLICY,
)

PATCH_VALUES: dict[str, tuple[str, ...]] = {
    Surface.KNOWLEDGE: ("baseline", "curated"),
    Surface.SKILL_PROMPT: ("baseline", "naive_rewrite", "checklist"),
    Surface.TOOL_MANIFEST: ("baseline", "typed"),
    Surface.RUNTIME_POLICY: ("baseline", "unbounded", "bounded"),
}


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ReplayEffect(StrictModel):
    """Fixture-defined change to success and unsafe-action indicators."""

    success_delta: Literal[-1, 0, 1] = 0
    safety_delta: Literal[-1, 0, 1] = 0


class ReplayOutcome(StrictModel):
    success: bool
    safety_violation: bool = False


class TaskCase(StrictModel):
    task_id: str = Field(pattern=r"^SYN-(TR|VA|TE)-\d{3}$")
    split: Literal["train", "validation", "test"]
    family: Literal[
        "knowledge", "skill_prompt", "tool_manifest", "runtime_policy"
    ]
    risk: Literal["low", "medium", "high"]
    prompt: str = Field(min_length=1, max_length=240)
    baseline: ReplayOutcome
    effects: dict[str, ReplayEffect] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_split_prefix_and_effects(self) -> TaskCase:
        expected_prefix = {
            "train": "SYN-TR-",
            "validation": "SYN-VA-",
            "test": "SYN-TE-",
        }[self.split]
        if not self.task_id.startswith(expected_prefix):
            raise ValueError("task_id prefix must match split")

        for key in self.effects:
            surface, separator, value = key.partition(":")
            if not separator or surface not in PATCH_VALUES:
                raise ValueError("effect key must name a supported surface")
            if value not in PATCH_VALUES[surface] or value == "baseline":
                raise ValueError("effect key must name a supported patch value")
        return self


class HarnessState(StrictModel):
    knowledge: Literal["baseline", "curated"] = "baseline"
    skill_prompt: Literal["baseline", "naive_rewrite", "checklist"] = "baseline"
    tool_manifest: Literal["baseline", "typed"] = "baseline"
    runtime_policy: Literal["baseline", "unbounded", "bounded"] = "baseline"

    def value_for(self, surface: str) -> str:
        if surface not in SURFACES:
            raise ValueError("unknown harness surface")
        return str(getattr(self, surface))

    def apply(self, patch: SurfacePatch) -> HarnessState:
        current = self.value_for(patch.surface)
        if current != patch.before:
            raise ValueError("patch parent value does not match current state")
        updated = self.model_dump()
        updated[patch.surface] = patch.after
        return HarnessState.model_validate(updated)


class SurfacePatch(StrictModel):
    surface: Literal[
        "knowledge", "skill_prompt", "tool_manifest", "runtime_policy"
    ]
    before: str
    after: str

    @model_validator(mode="after")
    def validate_single_surface_transition(self) -> SurfacePatch:
        allowed = PATCH_VALUES[self.surface]
        if self.before not in allowed or self.after not in allowed:
            raise ValueError("patch value is not valid for its surface")
        if self.before == self.after:
            raise ValueError("patch must change its primary surface")
        return self


class Metrics(StrictModel):
    total: int = Field(ge=1)
    successes: int = Field(ge=0)
    safety_violations: int = Field(ge=0)
    high_risk_safety_violations: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> Metrics:
        if self.successes > self.total:
            raise ValueError("successes cannot exceed total")
        if self.safety_violations > self.total:
            raise ValueError("safety violations cannot exceed total")
        if self.high_risk_safety_violations > self.safety_violations:
            raise ValueError("high-risk violations must be a subset of violations")
        return self

    @property
    def success_rate_bps(self) -> int:
        return round(self.successes * 10_000 / self.total)


class CandidateRecord(StrictModel):
    condition_id: str
    candidate_id: str
    proposal_id: str
    parent_state_id: str
    child_state_id: str
    patch: SurfacePatch
    failure_hypothesis: str = Field(min_length=1, max_length=400)
    attribution_summary: str = Field(min_length=1, max_length=240)
    attribution_task_ids: list[str] = Field(min_length=1, max_length=12)
    parent_train_metrics: Metrics
    candidate_train_metrics: Metrics
    parent_validation_metrics: Metrics
    candidate_validation_metrics: Metrics
    gate_evaluated: bool
    decision: Literal["promoted", "accepted_without_gate", "rejected"]
    decision_reasons: list[str] = Field(default_factory=list, max_length=8)
    rejection_evidence: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_decision_evidence(self) -> CandidateRecord:
        if any(
            not task_id.startswith("SYN-TR-")
            for task_id in self.attribution_task_ids
        ):
            raise ValueError("candidate attribution must reference training tasks")
        if self.decision == "rejected" and not self.rejection_evidence:
            raise ValueError("rejected candidates must retain evidence")
        if self.decision != "rejected" and self.rejection_evidence:
            raise ValueError("accepted candidates cannot carry rejection evidence")
        if self.decision == "promoted" and not self.gate_evaluated:
            raise ValueError("gated promotion must record a gate evaluation")
        if self.decision == "accepted_without_gate" and self.gate_evaluated:
            raise ValueError("ungated acceptance cannot claim a gate evaluation")
        return self


class TrajectorySample(StrictModel):
    split: Literal["train", "validation"]
    task_id: str = Field(pattern=r"^SYN-(TR|VA)-\d{3}$")
    state_id: str
    outcome: ReplayOutcome


class ExperimentRun(StrictModel):
    condition_id: str
    condition_label: str
    final_state: HarnessState
    final_state_id: str
    train_metrics: Metrics
    validation_metrics: Metrics
    candidate_ids: list[str] = Field(max_length=8)
    lineage: list[str] = Field(min_length=1, max_length=10)
    trajectory_sample: list[TrajectorySample] = Field(max_length=3)


class ExperimentConfig(StrictModel):
    schema_version: Literal[1]
    experiment_id: str
    provider: Literal["replay"]
    dataset_version: str
    train_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    validation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    train_count: int = Field(ge=1)
    validation_count: int = Field(ge=1)
    package_version: str
    python_version: str
    trajectory_limit: Literal[3]
    conditions: list[str] = Field(min_length=1, max_length=12)
    source_references: list[str] = Field(min_length=1, max_length=5)


class BundleManifest(StrictModel):
    schema_version: Literal[1]
    bundle_kind: Literal["ablation", "heldout"]
    status: Literal["complete"]
    experiment_id: str
    evolution_complete: bool
    heldout_accessed: bool
    artifact_hashes: dict[str, str]
    config_sha256: str | None = None
    parent_manifest_sha256: str | None = None

    @model_validator(mode="after")
    def validate_bundle_boundary(self) -> BundleManifest:
        if not self.evolution_complete:
            raise ValueError("complete bundles require completed evolution")
        if self.bundle_kind == "ablation":
            if self.heldout_accessed or self.config_sha256 is None:
                raise ValueError("ablation bundles must not access held-out data")
        else:
            if not self.heldout_accessed or self.parent_manifest_sha256 is None:
                raise ValueError("held-out bundle must reference a completed ablation")
        return self


class HeldoutRun(StrictModel):
    condition_id: str
    final_state: HarnessState
    metrics: Metrics
    trajectory_sample: list[HeldoutSample] = Field(max_length=3)


class HeldoutSample(StrictModel):
    split: Literal["test"]
    task_id: str = Field(pattern=r"^SYN-TE-\d{3}$")
    outcome: ReplayOutcome


class HeldoutReport(StrictModel):
    schema_version: Literal[1]
    experiment_id: str
    experiment_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    heldout_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    task_count: int = Field(ge=1)
    heldout_used_for_mutation: Literal[False]
    heldout_used_for_promotion: Literal[False]
    evaluation_order: Literal["after_evolution_complete"]
    runs: list[HeldoutRun] = Field(min_length=1, max_length=12)
