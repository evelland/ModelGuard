# Terminal interface

One Python CLI shares contract validation with the web/API; see `src/modelguard/cli.py`.

```bash
PYTHONPATH=src python -m modelguard.cli inspect examples/skills/patch-review/SKILL.md
PYTHONPATH=src python -m modelguard.cli plan examples/skills/patch-review/SKILL.md
PYTHONPATH=src python -m modelguard.cli plan --harness "Read tickets; route urgent payment incidents to a human."
PYTHONPATH=src python -m modelguard.cli serve
```

This is a **dry-run preview**, not a trained-agent compiler. Future CLI commands should call the same orchestrator as the API.
