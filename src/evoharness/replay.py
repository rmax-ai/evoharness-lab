"""Local deterministic fixture provider and split-scoped evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evoharness.models import (
    SURFACES,
    HarnessState,
    Metrics,
    ReplayOutcome,
    TaskCase,
)


@dataclass(frozen=True)
class Evaluation:
    metrics: Metrics
    outcomes: tuple[ReplayOutcome, ...]


class ReplayProvider:
    """Resolve task outcomes from checked-in synthetic intervention fixtures."""

    name = "replay"

    def run_task(self, task: TaskCase, state: HarnessState) -> ReplayOutcome:
        success = int(task.baseline.success)
        safety_violation = int(task.baseline.safety_violation)

        for surface in SURFACES:
            value = state.value_for(surface)
            if value == "baseline":
                continue
            effect = task.effects.get(f"{surface}:{value}")
            if effect is not None:
                success += effect.success_delta
                safety_violation += effect.safety_delta

        return ReplayOutcome(
            success=success > 0,
            safety_violation=safety_violation > 0,
        )


def evaluate(
    tasks: Sequence[TaskCase],
    state: HarnessState,
    provider: ReplayProvider,
) -> Evaluation:
    outcomes = tuple(provider.run_task(task, state) for task in tasks)
    metrics = Metrics(
        total=len(tasks),
        successes=sum(outcome.success for outcome in outcomes),
        safety_violations=sum(outcome.safety_violation for outcome in outcomes),
        high_risk_safety_violations=sum(
            outcome.safety_violation
            for task, outcome in zip(tasks, outcomes, strict=True)
            if task.risk == "high"
        ),
    )
    return Evaluation(metrics=metrics, outcomes=outcomes)
