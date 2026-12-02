# Web interface

**Now:** dependency-free static preview page served by the local API at `http://127.0.0.1:8000`. Paste a skill or harness description, choose a proposed strategy, and inspect the dry-run plan.

**Not yet:** authenticated accounts, uploads, live training, progress tracking, production deployment. Do not treat the current page as a public service.

**For UI contributors:** use the shared request format in [contracts](../../docs/CONTRACTS.md); do not invent web-only pipeline states. When adding a real frontend framework, isolate it in this folder and propose the build/deployment changes in a dedicated PR.
