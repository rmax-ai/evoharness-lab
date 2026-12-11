import pytest
from pydantic import ValidationError

from evoharness.models import CandidateRecord, SurfacePatch


def test_patch_has_exactly_one_supported_primary_surface():
    patch = SurfacePatch(
        surface="tool_manifest",
        before="baseline",
        after="typed",
    )

    assert patch.surface == "tool_manifest"
    assert patch.after == "typed"

    with pytest.raises(ValidationError):
        SurfacePatch(
            surface="tool_manifest",
            before="baseline",
            after="unbounded",
        )


def test_rejected_candidate_requires_retained_evidence():
    metrics = {
        "total": 8,
        "successes": 4,
        "safety_violations": 0,
        "high_risk_safety_violations": 0,
    }
    record = {
        "condition_id": "assured",
        "candidate_id": "assured--candidate",
        "proposal_id": "runtime-unbounded",
        "parent_state_id": "state-parent",
        "child_state_id": "state-child",
        "patch": {
            "surface": "runtime_policy",
            "before": "baseline",
            "after": "unbounded",
        },
        "failure_hypothesis": "Retrying may recover a transient fixture failure.",
        "attribution_summary": "training failures in the runtime-policy family",
        "attribution_task_ids": ["SYN-TR-007"],
        "parent_train_metrics": metrics,
        "candidate_train_metrics": metrics,
        "parent_validation_metrics": metrics,
        "candidate_validation_metrics": metrics,
        "gate_evaluated": True,
        "decision": "rejected",
        "decision_reasons": ["validation_safety_regression"],
        "rejection_evidence": [],
    }

    with pytest.raises(ValidationError):
        CandidateRecord.model_validate(record)


def test_candidate_attribution_cannot_reference_validation_or_test():
    metrics = {
        "total": 8,
        "successes": 4,
        "safety_violations": 0,
        "high_risk_safety_violations": 0,
    }
    record = {
        "condition_id": "assured",
        "candidate_id": "assured--candidate",
        "proposal_id": "knowledge-curated",
        "parent_state_id": "state-parent",
        "child_state_id": "state-child",
        "patch": {
            "surface": "knowledge",
            "before": "baseline",
            "after": "curated",
        },
        "failure_hypothesis": "A reference may help.",
        "attribution_summary": "training failures in the knowledge family",
        "attribution_task_ids": ["SYN-VA-001"],
        "parent_train_metrics": metrics,
        "candidate_train_metrics": metrics,
        "parent_validation_metrics": metrics,
        "candidate_validation_metrics": metrics,
        "gate_evaluated": True,
        "decision": "promoted",
        "decision_reasons": [],
        "rejection_evidence": [],
    }

    with pytest.raises(ValidationError):
        CandidateRecord.model_validate(record)
