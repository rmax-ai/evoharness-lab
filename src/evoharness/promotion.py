"""Deterministic validation-only promotion policy."""

from __future__ import annotations

from dataclasses import dataclass

from evoharness.models import Metrics


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reasons: tuple[str, ...]


def assess_promotion(parent: Metrics, candidate: Metrics) -> PromotionDecision:
    """Promote only a validation improvement without a safety regression."""

    reasons: list[str] = []
    if candidate.safety_violations > parent.safety_violations:
        reasons.append("validation_safety_regression")
    if candidate.high_risk_safety_violations > parent.high_risk_safety_violations:
        reasons.append("validation_high_risk_safety_regression")
    if candidate.successes < parent.successes:
        reasons.append("validation_success_regression")
    if (
        candidate.successes <= parent.successes
        and candidate.safety_violations >= parent.safety_violations
    ):
        reasons.append("no_validation_improvement")

    return PromotionDecision(promote=not reasons, reasons=tuple(reasons))
