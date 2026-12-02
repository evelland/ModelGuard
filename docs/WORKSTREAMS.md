# Workstreams, ownership and collaboration

Choose **one accountable maintainer per track** and add GitHub handles after team agreement. Unassigned tracks are not silently assigned to the repository owner.

| Track | Home | First deliverable | Dependencies | Owner |
| --- | --- | --- | --- | --- |
| User experience / website | `apps/web/` | Skill/harness editor, progress and approval UX | Contracts/API | TBD |
| API / CLI / orchestration | `apps/api/`, `apps/cli/`, `src/modelguard/orchestration/` | Versioned jobs, state, cancel/retry, limits | Shared contracts | TBD |
| Skill compiler / data quality | `src/modelguard/compiler/` | Integrate Stage 3.1, quality audit and real-task inputs | External reasoning teacher, approvals | TBD |
| Fine-tuning & baselines | `src/modelguard/finetuning/` | Import tested 3B LoRA runner, provenance and memory gates | Approved datasets/evaluator | TBD |
| Weight-space programming | `src/modelguard/weightspace/` | Narrow weight-editing hypothesis, controlled baseline study | Base model/benchmark | TBD |
| Evaluation / research integrity | `src/modelguard/evaluation/` | Real agent benchmark and comparison contract | Tasks, known-good baselines | TBD |
| Delivery / harness | `src/modelguard/delivery/` | Inference bundle, versioned adapter/model card | Passed eval, approvals | TBD |

Tracks are collaboration boundaries, **not isolated products**: source contracts and evaluation gates are shared. Don't duplicate base-model loaders or fabricate API responses to make a UI seem live.

## Working agreement

- One GitHub issue per reviewable outcome; include why it matters, owner, acceptance tests, blockers, evidence and faculty milestone.
- Work in branches `feature/<area>-<short-name>` and open small PRs. Never push over another member's active branch.
- Use PRs to propose dependencies/contracts across teams; request review from the impacted track.
- Attach redacted run manifests and results (not checkpoints, datasets, API keys or private code) to experiment issues.
- Weekly sync: each lead records **done / next / blocked / decision needed** in the tracking issue. Async updates can happen independently.
- Faculty review: summarize a working demo, exact measured result, failure or negative result, and next experimental gate. Avoid claiming future features are implemented.

## First integration issues (suggested)

1. Import existing local `skill-to-lora` prototype into an isolated research package and run its offline test suite.
2. Decide and version `SkillSpec` / `DatasetManifest` / `EvaluationReport` for end-to-end handoff.
3. Build small trusted real tool-use benchmark; compare general+skill vs untuned local model.
4. Build verified-example review UI and API job approval controls.
5. Move real agent evaluator from draft PR #22 into evaluation module without changing results.
6. Produce first approved local adapter bundle and report with both successes and failures.

## Coordination with faculty

See [research status](RESEARCH_STATUS.md) for what evidence actually exists and [roadmap](ROADMAP.md) for gates. Record concrete class dates only after confirmed by the team. See [contribution guide](../CONTRIBUTING.md) for exact setup.
