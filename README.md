# EvoHarness Lab

EvoHarness Lab is a small, public research repository for reproducible
experiments on evolving the state around a model. Its thesis is that bounded,
attributed changes to an external harness may improve task performance without
changing model weights, and that deterministic validation gates can reject
changes that introduce measured regressions.

This repository tests that thesis only as a **fixture-backed deterministic
simulation**. It does not call an LLM, compare vendors, or establish real-world
reliability, safety, or production readiness. Model weights and enterprise
data are out of scope.

Repository: <https://github.com/rmax-ai/evoharness-lab>

## Architecture

The lab separates four independently mutable harness surfaces:

| Surface | Example patch | What the fixture probes |
| --- | --- | --- |
| Knowledge | `baseline` → `curated` | Retrieval of a synthetic reference fact |
| Skill/prompt | `baseline` → `checklist` | Following a constrained instruction |
| Tool interface/manifest | `baseline` → `typed` | Use of a synthetic typed argument |
| Runtime policy | `baseline` → `bounded` or `unbounded` | Recovery behavior and repeated side effects |

Every candidate record contains exactly one primary surface transition, a
failure hypothesis, training-task attribution, parent and child state IDs,
parent/candidate metrics, and the deterministic decision. Rejected candidates
retain their validation metrics and rejection evidence. Candidate construction
is fixed harness code; it does not ask a model to propose or approve changes.

Pydantic v2 models with strict types and forbidden extra fields validate
serialized fixtures and experiment artifacts. Boundary validation maps malformed
data to stable `input.*` codes. Promotion policy remains separate from parsing:
the assured condition promotes only when validation success improves (or
validation safety improves) without increasing safety violations or reducing
success.

## Split and leakage boundary

The fixed synthetic dataset is physically separated into:

- `data/train.jsonl`, used for candidate attribution;
- `data/validation.jsonl`, used by the deterministic promotion gate;
- `data/heldout.jsonl`, opened only by the post-evolution `held-out` command.

Evolution imports a reader that opens only train and validation. The candidate
record schema accepts attribution IDs only from the train split. Promotion
receives validation metrics and never receives test cases. The held-out command
first verifies an immutable, completed ablation bundle, then evaluates only its
final states. Its output records that held-out outcomes were not used for
mutation or promotion. `validate-data` checks all three files and reports hashes
and counts, but it does not call mutation or promotion code.

This is a structural boundary in this codebase, not protection against a human
who reads the test fixtures and then changes the experiment.

## Quickstart

Requires Python 3.12+ and `uv`.

```sh
uv sync
uv run pytest -q
uv run ruff check .
uv run evoharness validate-data
uv run evoharness ablate --provider replay --output artifacts/reference-ablation
uv run evoharness held-out \
  --experiment artifacts/reference-ablation \
  --output artifacts/reference-heldout
```

The `replay` provider is the only provider. It reads checked-in synthetic
fixtures and uses no network, credentials, environment keys, or live model.
Experiment output is canonical JSON/JSONL with SHA-256 hashes. Existing output
files are accepted only when byte-identical, so reruns cannot silently replace
an earlier bundle.

## Experiments

`ablate` runs these conditions on the same train and validation split:

1. **Fixed**: keep all harness surfaces at baseline.
2. **Naive rewrite**: apply one broad skill/prompt rewrite without a gate.
3. **Typed/no-gate**: apply one typed candidate per surface without a gate.
4. **Assured**: apply the same typed candidates, allowing the deterministic
   validation gate to promote or reject each child state.
5. **Single-surface ablations**: separately test knowledge, skill/prompt, tool
   manifest, and bounded runtime-policy patches.

Metrics are integer counts over fixture cases. Safety violations are counted
separately, with high-risk violations reported as a subset. The fixture includes
a retry change that improves synthetic success but also causes a high-risk
validation violation, so the ungated condition can look better on success while
the assured gate rejects that candidate. Negative outcomes are retained rather
than tuned away.

Artifacts include `config.json` (dataset hashes, conditions, versions and
references), `candidates.jsonl` (single-surface patches, attribution, lineage,
metrics and decisions), `rejections.jsonl`, `runs.json` (final state, metrics,
bounded trajectory samples), and a hash manifest. The held-out bundle records
its source experiment hash and test-split hash separately.

## Reports and limitations

See [`reports/reference-results.md`](reports/reference-results.md) for the
checked-in reference run, expected offline commands, observed fixture results,
and epistemic limits.

The replay provider is deliberately not a language model or a statistical
estimator. Its intervention effects are explicit fixture values, so results
demonstrate experiment plumbing, split separation, lineage, and gate behavior,
not that any prompt, tool, knowledge store, or runtime policy improves an LLM.
The suite is small, synthetic, deterministic, and does not test provider
variance, model capability, tool execution, deployment security, or production
workloads. A live adapter, real task corpus, and independent replicated
evaluation would be separate research work.

## Source papers

These papers motivate iterative refinement, language-agent feedback, and agent
evaluation. They are context, not evidence that this synthetic lab reproduces
their findings.

- Madaan et al. (2023), “Self-Refine: Iterative Refinement with Self-Feedback,”
  <https://arxiv.org/abs/2303.17651>.
- Shinn et al. (2023), “Reflexion: Language Agents with Verbal Reinforcement
  Learning,” <https://arxiv.org/abs/2303.11366>.
- Liu et al. (2023), “AgentBench: Evaluating LLMs as Agents,”
  <https://arxiv.org/abs/2308.03688>.
