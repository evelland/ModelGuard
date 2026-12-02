# Delivery and agent integration

**Owner workstream: specialist packaging, deployment and inference.**

Future products may deliver: prompt-only harness, LoRA adapter + compatible base, validated weight patch, or an agent bundle. Every output should include immutable model revision, provenance, test results, compatible runtime, rollback plan, and explicit limitations.

No deployment implementation exists yet. Never return `ready` unless independent evaluation and human approval gates pass. Local model serving, packaged tools and a versioned Model Card are planned.
