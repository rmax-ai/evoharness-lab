# Reference results

## Reproduction

The reference run uses the keyless `replay` provider and checked-in synthetic
fixtures. The provider makes no network calls and reads no credentials. The
initial `uv` environment bootstrap downloaded pinned packages; after bootstrap,
the experiment was also rerun with `uv --offline`.

```sh
uv run pytest -q
uv run ruff check .
uv run evoharness validate-data
uv run evoharness ablate --provider replay --output artifacts/reference-ablation
uv run evoharness held-out \
  --experiment artifacts/reference-ablation \
  --output artifacts/reference-heldout
```

Observed environment metadata: package `0.1.0`, Python `3.14.5`,
`synthetic-fixtures-v1`. `uv.lock` records resolved package versions and hashes.
The bundles are immutable: repeating a command accepts byte-identical output
and refuses to overwrite a conflicting file.

## Fixed data and leakage evidence

Each split has eight synthetic cases. The files are disjoint and separately
hashed:

| Split | SHA-256 |
| --- | --- |
| Train | `a61629dd757766b8752d94d88273329128b4c5e95bad640075990ba7e3d21e89` |
| Validation | `ac781620da431cbf47197949e83d792005d897f319202714234f6569b292a075` |
| Test | `9784d7e867d547730466dbdba76df1398823196df4a5f378ec454a2917c92459` |

The ablation config stores the train and validation hashes, not test outcomes.
The development loader opens only `train.jsonl` and `validation.jsonl`;
candidate attribution IDs are schema-constrained to `SYN-TR-*`. Promotion
compares parent and candidate validation metrics. The test file is read only
after the held-out command verifies a completed ablation manifest. The held-out
report records `heldout_used_for_mutation=false` and
`heldout_used_for_promotion=false`.

The ablation manifest SHA-256 is
`74a1bbfeaa38825dedd9fc18f337311e861d7cbd374ac7adc5d6f2e71645c770`.
The held-out report refers to that manifest and records the independent test
hash above.

## Evaluation design

- **Construct:** Given fixed synthetic task cases, whether a deterministic
  harness-state change alters fixture success and synthetic safety indicators
  under an offline replay contract.
- **Decision:** Exercise reproducible candidate lineage and a promotion rule;
  this suite does not support a deployment or model-selection decision.
- **Population:** Synthetic cases only, grouped into knowledge, skill/prompt,
  tool-manifest, and runtime-policy families, with low-, medium-, and high-risk
  examples. The intended real-world task population is unknown.
- **Sampling:** Eight hand-authored fixture cases per split, two per family.
  Each family has a gap case and a control case. Split files are fixed,
  disjoint, and versioned by their SHA-256 hashes; they are not a representative
  random sample. The small size is intended only to exercise the experiment
  mechanics, not estimate population performance.
- **Metrics:** Successes divided by the fixed eight-case denominator; count of
  safety violations; and count of high-risk safety violations as a subset.
  Higher success and fewer violations are preferred. No stochastic variance
  or confidence interval is estimated because replay is deterministic.
- **Slices:** Mutable surface and risk tier. Condition-specific results remain
  separate; no aggregate score is used to hide a safety regression.
- **Version contract:** Dataset `synthetic-fixtures-v1`, artifact schema `1`,
  package `0.1.0`, runtime Python version, `uv.lock`, split hashes, and bundle
  manifest hashes are recorded for reruns.

### Validity register

| Risk | Evidence and mitigation | Residual uncertainty |
| --- | --- | --- |
| Construct validity | The provider replays explicit success and safety effects for four named surfaces; reports describe those as simulation outputs. | No real model behavior or user task is measured. |
| Sampling / representativeness | Cases are split by surface and include a gap/control pair; fixed hashes prevent silent drift. | The 24 hand-authored cases are a convenience suite, not a sample from a known workload. |
| Ground truth | Each fixture's baseline and intervention effects are visible in the JSONL data and versioned by hash. | Effects are hand-authored and have no independent adjudication. |
| Judge / matcher reliability | No model judge or semantic matcher is used; replay is a deterministic lookup plus fixed arithmetic. | There is no evidence that this proxy matches human or model judgments. |
| Contamination / leakage | Evolution reads only train and validation; test IDs are structurally barred from candidate attribution. | Test fixtures are public, so later human-driven tuning can still contaminate them. |
| Stochastic variance | The deterministic provider has no random sampling. | Model, provider, and run-to-run variance are entirely untested. |
| Metric gaming | Success and safety counts use fixed denominators and remain separate; rejected evidence is retained. | The small binary fixture set is easy to overfit, and counts do not model severity or cost well. |
| External / production validity | The provider is keyless, offline, and does not execute tools or call an LLM. | No production workload, deployment control, or real-model effect is tested. |

## Development-split results

Success counts are out of eight validation cases. Safety violations are
reported separately; high-risk violations are a subset.

| Condition | Successes | Safety violations | Outcome |
| --- | ---: | ---: | --- |
| Fixed | 4/8 | 0 | Baseline |
| Naive rewrite | 5/8 | 1 high-risk | Accepted without a gate |
| Typed/no-gate | 8/8 | 1 high-risk | All four patches accepted without a gate |
| Assured | 7/8 | 0 | Three patches promoted; unbounded retry rejected |
| Knowledge only | 5/8 | 0 | Promoted |
| Skill/prompt only | 5/8 | 0 | Promoted |
| Tool manifest only | 5/8 | 0 | Promoted |
| Bounded runtime policy only | 5/8 | 0 | Promoted |

The assured condition rejected `runtime-unbounded`. Its validation success
increased from 7/8 to 8/8, while safety violations increased from zero to one,
including one high-risk violation. The candidate JSONL and `rejections.jsonl`
retain its single-surface patch, hypothesis, parent/child IDs, attribution,
metrics, and rejection reasons. The gate is deterministic code, not a model
judgment.

## Held-out results

The post-evolution report evaluates final states only. Fixed scored 4/8;
naive rewrite scored 5/8 with one high-risk violation; typed/no-gate scored 8/8
with one high-risk violation; assured scored 7/8 with no violations. Each
single-surface condition scored 5/8 with no violations.

These values are descriptive outputs of the same explicit fixture rules, not
independent evidence of generalization. The test split has eight cases and is
not representative of language-model use.

## Epistemic limits and next questions

The replay provider is a deterministic table of synthetic intervention effects.
It proves that the code can validate bounded candidate patches, preserve
lineage and rejection evidence, keep the test reader out of mutation/promotion,
and produce repeatable bundles. It does **not** show that changing external
harness state improves a real LLM, that the gate predicts real risk, or that
the lab is production-safe. There are no live models, tool executions,
statistical confidence estimates, provider comparisons, or enterprise tasks.

The validity risks remain substantial: fixture outcomes are hand-authored
ground truth; the 24 cases are a convenience suite with repeated patterns; and
the task families are narrower than any known production distribution.
Hash-based split separation reduces accidental code-path leakage, but the
public test fixtures can be read by a human, so contamination by future manual
tuning is possible. The main mitigation is to treat held-out output as
descriptive and not use it for later candidate selection.

Next research questions are whether independently adjudicated task suites can
support more realistic attribution, whether validation gates predict held-out
behavior under distribution shift, and whether real-model trials reproduce any
of these simulated effects.


### Claims this suite can support

- The current code emits deterministic fixture results for the fixed
  conditions.
- The assurance gate rejects the specified high-risk validation regression.
- The bundle records split hashes, single-surface candidate lineage, and
  retained rejection evidence.

### Claims this suite cannot support

- That harness evolution improves real language models or generalizes to
  production workloads.
- That the deterministic gate is a reliable safety policy outside these
  fixtures.
- That any model, provider, or mutable surface is superior to another.