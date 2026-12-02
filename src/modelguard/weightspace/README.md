# Weight-space research (experimental)

**Owner workstream: model diffing, direct weight adjustment and patch composition.**

Explore whether capability-specific weight deltas can be extracted, compared, edited or composed without a full retraining loop. This is **not** a validated alternative to LoRA and not a default user-facing compilation mode.

Proposed interfaces: `WeightPatch` (base model revision, compatible tensor keys/shapes, method, provenance, safety checks) and `apply_patch(base, patch)`. Run controlled unit/integration and regression tests against LoRA baselines. No uncontrolled manipulation of a released model.

The historical SAE/anti-forgetting experiments remain intact in `prototype/` and older research branches.
