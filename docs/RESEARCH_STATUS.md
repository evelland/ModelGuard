# Research status — what is proven, what is still a hypothesis

**Date:** 2026-12-01. This is a source-aware summary for advisers and teammates, not a commercial performance claim.

## Previous research tracks

- **SAE + anti-forgetting:** initial ModelGuard investigation of activation drift and preservation. Reproducible original scripts remain in `prototype/`; stronger, stable activation-to-behavior mapping was **not established**.
- **Synthetic Skill-to-LoRA:** a separate **local** prototype demonstrated that a Qwen2.5-3B adapter can learn a deterministic synthetic runbook more effectively on some generalization suites than smaller alternatives. On the inspected Stage 2.3 synthetic benchmark, the 3B/1,200 arm reached 80% paraphrase exact accuracy, 52.5% composition, 20% combined, 25% override, and 41.7% counterfactual-case exact accuracy. It passed **only 3/24 counterfactual pairs completely**. These were not real-world tool tasks and test cases were inspected; they do not demonstrate arbitrary skill compilation.
- **Teacher-generation pilot:** local Stage 3 produced a 12-case code-review skill pilot, with 11/12 model-verifier passes; not proof of correctness or approved training data.
- **Stage 3.1:** behavioral dimensions, controlled counterfactuals, evidence-aware checks and a proposed 50-case pilot; real acceptance/generalization outcomes not yet established here.
- **Agent outcomes:** PR #22 introduces an agent-outcome evaluator as a draft, with no model-backed experiments claimed and no merge into `main`.

## Next falsifiable claim

Can a verified skill-derived dataset let a smaller specialist reach **noninferior real task completion** compared with general-model-plus-skill and untuned smaller baselines, with lower repeat cost or latency? Test on source-separated, genuinely unseen cases and at least one different skill.

## Evidence standards

- Publish task IDs, test source/split hashes, base-model revision, adapter settings, cost methodology, and uncertainty/variance.
- Count incorrect outputs and regressions, not just pass rate. Show counterfactual *pair* success, not only individual-case success.
- Label all teacher-generated responses as candidates until a suitable independent verifier or human review accepts them.
- If baseline competence is weak, or if the prompted model is stronger/cheaper, report a negative result rather than claiming a useful specialist.

## Presentation script

1. **Problem:** current agent specialization is too complex to be accessible to skill authors.
2. **Research question:** when does compilation into weights outperform keeping a skill in context?
3. **Architecture:** user intent → verified examples → candidate specialization → independent outcome evaluation → delivery.
4. **Evidence:** synthetic-stage comparisons and their limitations; real task pilot when available.
5. **Open challenge:** data correctness, generalization, cost amortization and portability.

Research results and raw local runs are NOT incorporated into this platform branch; refer to separately versioned artifacts and source experiment reports when citing figures.
