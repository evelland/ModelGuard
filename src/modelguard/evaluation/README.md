# Agent and model evaluation

**Owner workstream: independent evidence and go/no-go gates.**

Maintain sealed split provenance, matched baselines, task success, regressions, latency, dollar cost and ambiguity/abstention measures. Keep metrics general enough for both prompt-only and weight-based specialists.

Agent outcome evaluator on [draft PR #22](https://github.com/evelland/ModelGuard/pull/22) is **not merged**; integrate it here only after review, preserving its integrity guards and tests. LLM-as-judge is a supplemental assessment, not ground truth.

Provide a `score(run_manifest, test_set)` contract; publish only if independent tasks and baseline competence allow meaningful conclusions.
