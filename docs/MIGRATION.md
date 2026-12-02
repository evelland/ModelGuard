# Migration without breaking earlier experiments

## Existing sources

- `main/prototype/`: SAE, BANKING77 and related scripts, kept at their original paths. Do not move/remove until archived tests and links are updated.
- Draft [PR #22](https://github.com/evelland/ModelGuard/pull/22): `agent_lab/` evaluator, based on `main`; keep open and merge/rebase separately.
- Local `~/Downloads/skill-to-lora/`: Stage 1–3.1 CLI, datasets, runs and 3B model artifacts. **Not in this GitHub repository.** This branch cannot copy it automatically from another machine.

## Safe import plan (dedicated future PR)

1. Keep a complete local backup, capture `git status`, commit hashes and package versions. Never overwrite or delete `runs/`.
2. Copy **source and tests only** from the working local `skill-to-lora` folder into `research/skill-to-lora/` as a preserved snapshot on an isolated branch. Exclude `.venv`, models, datasets, keys and large checkpoints. Keep original entry points working in that research snapshot.
3. Run the original offline tests. Compare file checksums against local source and document any differences.
4. In a separate PR, adapt only stable pieces into `src/modelguard/compiler/` and `src/modelguard/finetuning/` behind the shared contracts, without conflating synthetic and real data.
5. After merge/review of PR #22, integrate its evaluator into `src/modelguard/evaluation/` with unchanged test behavior.
6. Prefer one real vertical slice with provenance and budget/cancel before changing repo-wide tooling or build stack.

## What this refactor does

- Adds a full-stack **directory layout**, clear documentation, shared contracts and a working local no-ML preview.
- Preserves old tracked code and prior research PRs, avoiding an unreviewable wholesale rewrite.
- Does **not** import local Skill-to-LoRA code, run experiments, create any training jobs or package trained adapters.

## Avoiding bloat

No paid backend, hosted GPU, database, Redis or frontend framework is introduced just to create an architectural impression. Add each only when a working vertical slice needs it, with explicit performance and operational reasons.
