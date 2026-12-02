# Contributing

## Setup

Python 3.11+ is the only prerequisite for the **local scaffold**. GPU and API credentials are only needed for explicit future compiler/training experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
modelguard plan examples/skills/patch-review/SKILL.md
modelguard serve
```

Avoid running `pip install` inside your existing `skill-to-lora` working environment merely for this scaffold; use a separate venv.

## PR conventions

- Keep PRs focused on one track; link an issue and document downstream interface changes.
- Include **what changed, how tested, limitations, risks, reproducible steps**.
- Update the component README and [contracts](docs/CONTRACTS.md) when crossing workstreams.
- Don't change historical experiments in `prototype/` while restructuring the platform.
- Never commit keys, customer data, model binaries, large datasets, `.venv`, or local generated runs.
- For a new endpoint or user action, specify whether it is a dry run, a billed request, or actual execution.

## Definition of done

Code passes local CI, examples are reproducible, failure cases are covered, no undisclosed API calls occur, run artifacts have provenance, and faculty-facing claims distinguish implemented features from planned research. Team owner and reviewer are recorded in the PR.

## Useful links

[architecture](docs/ARCHITECTURE.md) · [workstreams](docs/WORKSTREAMS.md) · [research integrity](docs/RESEARCH_STATUS.md) · [migration](docs/MIGRATION.md).
