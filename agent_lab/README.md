# ModelGuard Agent Lab — v0

**Question:** Can a repetitive agent subtask be performed by a simpler local policy at lower cost **without losing successful task completion**?

**First task:** tool selection and structured arguments in a sandboxed tool-using agent. Use real, attributable trajectories and outcome-based grading. Consider BFCL (https://gorilla.cs.berkeley.edu/leaderboard.html) for tool-call correctness and tau2-bench (https://github.com/sierra-research/tau2-bench) for later end-to-end validation; tool-call imitation is not end-to-end success.

**Methods to compare, in order:** original general-purpose agent; rule/script alternative; untuned small local model; prompted small local model; and, **only when adequate verified traces exist**, LoRA-fine-tuned local model. Use the same cases. Make no model-performance claims before actual runs.

**Four research gates:**

1. Integrity: same task IDs, no split leakage, recorded model revision, device, evaluator version, run ID, and cost/latency methodology. Keep test split sealed. The v0 evaluator only checks IDs and split separation; experiment runners must record the remaining metadata.
2. Competence: baseline success must be high enough to measure regression. Invalid baselines abort.
3. Value: compare paired task completion, regressions/gains, latency and measured costs. Require a benefit over simply using a smaller existing model.
4. Portability: repeat on a new task family or model before external claims.

## Score actual agent outcomes

Requires Python 3.11+ with no dependencies. JSONL case records need fields id, split (dev or test), and family; result records need fields id, variant, ok (boolean), seconds, and cost_usd (nonnegative numbers). Supply one result per case per variant.

Command from repo root:

    python -m agent_lab.eval --cases cases.jsonl --results results.jsonl --out results/summary.json

This **only evaluates supplied outcomes**; it neither generates agent trajectories nor fine-tunes models. It rejects missing cases, duplicates, invalid scores, and low baseline competence. Default is DEV; --split test is an explicit final-evaluation action. For local workflows with zero API cost, measured speedup substitutes for dollar savings in the exploratory threshold. Status meets_dev_thresholds is not a deployment authorization.

## Autonomous loop

- GitHub CI validates the evaluator on every relevant PR, with no paid services or GPU required.
- A scheduled research review proposes or implements one small improvement per cycle as a draft PR; team retains control of merges.
- GPU-backed model experiments require a compute runner and spending limit; do not provision one implicitly.

**Scope rules:** no dashboard, no SAE dependencies, no bespoke LLM trainer, no agents generating unchecked claims. Preserve the previous work; keep this an isolated replacement track.
