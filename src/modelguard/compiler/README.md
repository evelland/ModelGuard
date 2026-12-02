# Skill-to-training-data compiler

**Owner workstream: data generation and teacher verification.**

Input: versioned `SkillSpec` from a `SKILL.md` or harness description. Output: a dataset manifest and candidate examples with provenance, covering scenario dimensions, controlled counterfactuals, labels, structural checks, independent model checks, and human approval.

**Current status:** integration pending. The local `skill-to-lora` Stage 3/3.1 pipeline must be imported in a dedicated PR, with original tests and exact source hashes. Do not silently copy its files into the production API or claim it compiles arbitrary skills reliably.

Interfaces and data governance: [contracts](../../../docs/CONTRACTS.md); [migration](../../../docs/MIGRATION.md). No teacher-generated label should become trusted by model agreement alone.
