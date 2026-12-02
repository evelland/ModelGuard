# Decisions Log

## 2026-12-01 — Platform refocus and team boundaries
- **Status:** Accepted direction for a draft architecture; implementation/research methods remain under evaluation.
- **Decision:** Reframe ModelGuard as a human-accessible agent-specialization platform. Input is a `SKILL.md` or harness description; candidate adaptation paths are prompting, LoRA, and separately evaluated weight-space approaches.
- **Reason:** The earlier SAE-preservation hypothesis did not establish stable behavioral controls; synthetic Skill-to-LoRA experiments support a more promising product hypothesis, but not real-world reliability.
- **Scope:** Separate website, CLI/API, compiler and verification, fine-tuning, weight-space research, evaluation, orchestration, and delivery. Preserve historical work and require independent benchmarks before claims.
- **Status caveat:** GitHub PR #23 scaffolds a local preview only. The local `skill-to-lora` implementation and draft agent_lab PR #22 are not merged into `main`.
- **Open decisions:** workstream maintainers, approved dataset contracts, first real agent benchmark, API/compute budget, delivery target, and official faculty deadlines.

## Historical decisions (retained)

Do not treat open hypotheses as confirmed decisions. Add a dated entry when the team agrees to a consequential choice.

## Accepted context (from initial proposal)
- Problem: behavioral regressions after language-model fine-tuning.
- Two avenues: diagnosis through model diffs/SAE features and intervention via selective preservation.
- Research must compare with established continual-learning controls and behavioral evaluations.
- Interpretability methods are incomplete; SAE feature changes are hypotheses, not causal guarantees.

## Team decisions — pending
| Date | Topic | Status | Decision / rationale | Owner |
|---|---|---|---|---|
| TBD | Scope approval | Open | Approve MVP, research objective and stretch boundary | TBD |
| TBD | Initial model and SAE | Open | Check compatibility, compute and licenses | TBD |
| TBD | New task and protected capability | Open | Require baseline strength and measurable forgetting | TBD |
| TBD | Experiment metrics and baselines | Open | Define before running final comparisons | TBD |
| TBD | Shared project board and calendar | Open | Assign setup owner and invite members | TBD |
| TBD | Due dates and workstream leads | Open | Align with course rubric and team availability | TBD |

## Entry template
### YYYY-MM-DD — Short decision title
- **Status:** Accepted / Revised / Rejected
- **Decision:**
- **Alternatives:**
- **Reason / evidence:**
- **Consequences and follow-ups:**
- **Participants:**
