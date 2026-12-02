# Research tracks and reproducibility

The public-facing product workflow lives in `src/modelguard/`. Separate speculative investigations from validated functionality:

- **SAE/forgetting (legacy):** original `prototype/` and the `feature/sae-v2-banking77` branch.
- **Sequential training and controls:** older `experiment/*` branches and open draft PRs. Do not merge them implicitly.
- **Agent specialization outcome measurement:** [draft PR #22](https://github.com/evelland/ModelGuard/pull/22).
- **Skill-to-LoRA 0–3.1:** developed in a **separate local folder**; see [migration](../docs/MIGRATION.md) before importing.

Use versioned configs, dataset manifests, immutable run directories, independent dev/test, and explicit `synthetic` versus `real-world` labels. Negative results are valuable; don't rewrite prior results to support a pivot.
