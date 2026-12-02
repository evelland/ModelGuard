# Fine-tuning engines

**Owner workstream: parameter-efficient adaptation, baselines and training reproducibility.**

Start with LoRA on a fixed base model, frozen datasets, explicit hyperparameters and dev-only checkpoint selection. Evaluate against the prompted original model, an untuned small model and simple non-training solutions. Maintain per-run seed/model revision/device, memory estimates, and checkpoint manifests.

**Current status:** research prototypes exist locally in `skill-to-lora` (0.5B and 3B Qwen); they are not yet merged into this GitHub repository. Import via a separate tested PR. Keep the M2/MLX and CUDA backends modular. Never mix adapters across incompatible base model revisions.
