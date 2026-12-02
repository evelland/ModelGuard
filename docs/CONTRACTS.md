# Cross-component contracts

## Running v0 preview contract

`POST /v1/skills/inspect` or `POST /v1/compilations/plan`:

```json
{"kind":"skill","text":"# Review patch\n...","method":"auto"}
```

`kind`: `skill` or `harness`. `method`: `auto`, `prompt`, `lora`, `weightspace`. The response includes a `schema_version`, a SHA256 digest, a status of `inspected_only` or `plan_only` and, for `plan`, **unstarted** steps. This is not a compilation job API.

```bash
PYTHONPATH=src python -m modelguard.cli plan examples/skills/patch-review/SKILL.md
```

## Target v1 interfaces (design, not implemented)

```text
SkillSpec          {id, source_kind, source_sha256, skill_text, harness, approval_status}
CandidateExample   {id, prompt, response, scenario_dimensions, source, teacher_revision, verification}
DatasetManifest    {id, skill_sha256, train/dev/test_sha256, approvals, model_access_policy}
AdaptationRequest  {dataset_id, base_model_revision, method, hyperparams, budgets}
ArtifactManifest   {method, base_revision, file_hashes, run_id, toolchain, license}
EvaluationReport   {task_ids, task_success, regressions, errors, latency, cost, split_hash}
DeliveryBundle     {artifact, compatible_runtime, model_card, eval_report, rollback}
```

### Guarantees expected from every module

- Refuse mismatched base model revisions or changed content hashes.
- Make runs idempotent and resumable without silently overwriting artifacts.
- Prevent train/dev/test leakage across task families and source groups.
- Distinguish model-judged from independently verified examples.
- Include cost tokens and actual bills (when available); default to explicit budgets.
- Changes to contracts must add tests, update this document and coordinate with impacted owners.

## Research comparison protocol

Run the same independent held-out cases for (1) general model with full skill, (2) untuned small model, (3) compact prompt/heuristic, (4) LoRA specialist, and (5) weight-space method **only when implemented**. Measure final task outcome, not just JSON shape or verbal similarity. The evaluation owner controls test access.
