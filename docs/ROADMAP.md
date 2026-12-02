# ModelGuard roadmap — agent-specialization platform

Course dates/owners remain TBD until confirmed. Each technical gate requires evidence, not a slide mockup.

| Gate | Milestone | Completion criteria |
| --- | --- | --- |
| P0 | Shared architecture and ownership | Monorepo scaffold + faculty overview + owners and PR rules agreed |
| P1 | Validated input | Skill/harness input from web and CLI yields same versioned spec; clear errors |
| P2 | Teacher data engine | Imported Stage 3.1 with provenance, scenario diversity, controlled counterfactuals and approval |
| P3 | Real-task evaluation | Paired task success on source-separated outcomes; prompting, script, untuned small model baselines |
| P4 | First end-to-end LoRA | Skill → approved data → compatible adapter → sealed eval; real error and cost accounting |
| P5 | Delivery | Local agent bundle or CLI hook + model card + rollback; measured latency/cost |
| P6 | Weight-space research | Tested direct patching/diffing against LoRA and prompt baselines, or document negative result |
| P7 | Faculty demonstration | Reproducible demo, limitations, architecture, team contributions and report |

### Default scope

**Must-have demo:** input a skill/harness, preview requirements, inspect and approve examples, train or select an appropriate route, and compare final agent outcomes. **Fallback:** if weight-based specialization fails, show reliable prompt-only baseline with an honest negative result.

**Research stretch:** weight-space programming, autonomous verifier calibration, multi-model export and hosted deployment. Do not block P2–P5 on speculative weight edits.

### Meeting and deliverable cadence

Keep academic deadlines in the shared team tracker with confirmed dates (none inferred here). Suggested review checkpoints: draft T−7d, team review T−3d, rehearsal T−1d. GitHub Issues track technical acceptance evidence; faculty materials reference the evidence, not a model-generated claim.
