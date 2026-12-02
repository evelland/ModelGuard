# ModelGuard — make agent specialization human

**Describe a behavior. Test it. Compile a specialist.** ModelGuard is a Penn Senior Design research platform exploring whether developers can specialize small agents by providing a `SKILL.md` or describing an agent harness—without hand-authoring a fine-tuning dataset.

> **Status: platform scaffold and research prototypes, not a production specialization service.** The website/API/CLI currently **inspect inputs and preview a plan only**. Generation, training, weight editing and deployment are separate experimental workstreams. No claim of arbitrary-skill compilation or automatic verified adaptation is made.

## The intended user journey

1. **Describe** desired behavior: upload `SKILL.md` or write a harness description.
2. **Understand**: extract requirements, constraints, tools, and success criteria.
3. **Demonstrate**: use a stronger teacher to propose varied cases and candidate answers.
4. **Verify**: validate structure, behavior, evidence, and counterfactuals; human-review uncertain data.
5. **Specialize**: compare prompting vs LoRA vs experimental weight-space methods against the same baseline.
6. **Evaluate & deliver**: only ship when held-out quality, regression, latency and cost gates pass. Return an adapter/bundle with a model card and reproducible run manifest.

### Architecture at a glance

```text
apps/web + apps/cli  ──> apps/api (local preview)
             │                    │
             └── shared contracts / skill inspection
                         │
          compiler (teacher → data → verification)
                         │
                 evaluation gates
                         │
       ┌─────────────────┴──────────────────┐
       │ finetuning: LoRA          weightspace: research │
       └─────────────────┬──────────────────┘
                         │
                delivery + agent harness
```

## Repository guide

| Where | Purpose | Status |
| --- | --- | --- |
| [`apps/web/`](apps/web/) | User-facing browser entry point | Local preview |
| [`apps/api/`](apps/api/) | HTTP entry point and orchestration boundary | Local preview |
| [`apps/cli/`](apps/cli/) | Terminal workflow | Local preview |
| [`src/modelguard/contracts.py`](src/modelguard/contracts.py) | Shared request, plan and manifest format | Implemented v0 |
| [`src/modelguard/compiler/`](src/modelguard/compiler/) | Skill analysis, case generation, verification | Planned integration |
| [`src/modelguard/finetuning/`](src/modelguard/finetuning/) | LoRA/QLoRA and baselines | Prototype integration pending |
| [`src/modelguard/weightspace/`](src/modelguard/weightspace/) | Model diffing, patching, direct weight edits | Research |
| [`src/modelguard/evaluation/`](src/modelguard/evaluation/) | Behavior, regressions, cost, latency | Research integration |
| [`src/modelguard/delivery/`](src/modelguard/delivery/) | Adapter packaging, inference harness, model card | Planned |
| [`src/modelguard/orchestration/`](src/modelguard/orchestration/) | Run state, budgets, approval gates | Planned |
| [`research/`](research/) | Earlier SAE work and experiments, without conflating them with product | Historical / active research |
| [`prototype/`](prototype/) | Original SAE/BANKING77 prototype, intentionally **unchanged** | Legacy reproducibility |
| [`docs/`](docs/) | Faculty-facing architecture, roadmap, collaboration and reproducibility | Documentation |

## Five-minute local demo (Python 3.11+, no required pip dependencies)

```bash
git clone https://github.com/evelland/ModelGuard.git
cd ModelGuard
git checkout refactor/agent-specialization-platform   # until the PR is merged
PYTHONPATH=src python -m modelguard.cli inspect examples/skills/patch-review/SKILL.md
PYTHONPATH=src python -m modelguard.cli plan examples/skills/patch-review/SKILL.md
PYTHONPATH=src python -m modelguard.cli serve
# Open http://127.0.0.1:8000
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demonstration only analyzes the text and generates a **dry-run compilation plan**. It does not call an LLM, train weights, execute tools, or upload data.

## Where should I start?

**Team:** [workstreams and ownership](docs/WORKSTREAMS.md) · [contributing guide](CONTRIBUTING.md) · [interfaces](docs/CONTRACTS.md) · [integration plan](docs/MIGRATION.md)

**Faculty:** [research thesis and measured evidence](docs/RESEARCH_STATUS.md) · [architecture](docs/ARCHITECTURE.md) · [roadmap](docs/ROADMAP.md)

**Research context:** the older SAE work stays in `prototype/`; a separate agent-outcome evaluator exists in [draft PR #22](https://github.com/evelland/ModelGuard/pull/22). Recent local `skill-to-lora` Stage 3.1 experiments **have not been imported into GitHub** and should be integrated through an isolated PR, not silently treated as part of this scaffold.

## Scientific standard

The primary benchmark is **real task success and correctness on held-out tasks**, with regression rate, price/latency and portability. A model judge is not a correctness oracle; teacher-generated labels require an appropriate independent review path. Improvements must beat prompting, simple scripts, and untuned small-model baselines. No claim of a frontier breakthrough is required for a useful platform.
