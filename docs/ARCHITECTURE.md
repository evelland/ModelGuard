# Platform architecture (faculty and engineering overview)

## Problem and thesis

Specializing an agent is currently a technical process: write a large prompt/harness, build training examples, validate quality, fine-tune and figure out serving. **Hypothesis:** a user can express intent via `SKILL.md` or natural-language harness, and a compiler can transform that intent into a **measurably useful smaller specialist**, while controlling errors, regressions, cost and deployment complexity.

This is a hypothesis, not a demonstrated arbitrary-skill compiler.

## User journey / service boundaries

```text
  SKILL.md ───┐
              ├─> UI / CLI ─> API / orchestration ─> SkillSpec (hash/version)
  harness ────┘                      │
                                    ▼
          Skill compiler: parse → dimensions → scenarios → teacher labels
                                    │
                   deterministic checks + independent verification
                                    │
                           human approval / dataset manifest
                                    │
                    ┌───────────────┴───────────────┐
                    │ fine-tuning: LoRA/QLoRA       │
                    │ weight-space: research only    │
                    │ prompt-only control            │
                    └───────────────┬───────────────┘
                                    ▼
            paired DEV / sealed TEST evaluation / regressions / cost
                                    │
                           explicit release approval
                                    ▼
                        adapter / prompt / agent bundle
```

## Hard boundaries

1. **Presentation (`apps/`):** browser, CLI and API share one contract, do not implement their own training logic.
2. **Orchestration:** owns run state, budgets, cancellation and human gates; never implicitly starts a billed run.
3. **Compiler:** skills and tool outputs are untrusted input; generated examples have provenance and verification status; no arbitrary skill execution.
4. **Adaptation:** LoRA and weight-space are separate interchangeable **research candidates**, not both assumed useful.
5. **Evaluation:** independent of adaptation, matches baselines/inputs, seals test sets, captures actual agent tool outcomes where relevant.
6. **Delivery:** packages only compatible and approved artifacts, with a model card and rollback/limitations.

## Key entities / persistent artifacts

- **SkillSpec**: source text hash, source kind, creator-approved requirements, target runtime, model compatibility.
- **DatasetManifest**: source hashes, generation/judge versions, approvals, train/dev/test split and leakage checks.
- **ExperimentRun**: model revision, adaptation method, hyperparams, seed, environment, input/output hashes, elapsed time and actual cost.
- **EvaluationReport**: paired task IDs, per-case pass/fail, regression, cost, latency, judge limitations, immutable test hash.
- **DeliveryBundle**: prompt, adapter or patch, matching base checkpoint, licenses, eval report and model card.

These are **target contracts** for teams to implement. Only the lightweight preview structure in `src/modelguard/contracts.py` exists today.

## Current implementation versus plans

**Available today:** legacy SAE/BANKING77 scripts under `prototype/`; local preview web/API/CLI and contract tests; on a separate unmerged PR, a dependency-free real-agent outcome evaluator. A local `skill-to-lora` prototype has executed staged LoRA and teacher-generation experiments, but its source has not been imported into this GitHub repo.

**Not implemented here:** real agent tool execution, generic skill verification, secure hosted accounts, costed async compiler jobs, automatic training selection, direct weight patching and production delivery.

## Why keep weight editing separate?

Weight deltas, sparse autoencoders and activation-level interventions are active hypotheses. A stable modular interface lets the team test them without blocking a simpler product built on prompted skills + LoRA. The competitive baseline is a general model with the full skill; if specialization loses task quality, recommend that baseline rather than shipping a worse adapter.

See [component contracts](CONTRACTS.md), [workstream ownership](WORKSTREAMS.md) and [research status](RESEARCH_STATUS.md).
