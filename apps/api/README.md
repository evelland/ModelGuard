# API boundary

**Now:** local-only standard-library HTTP server implemented at `src/modelguard/api.py`, exposed by `modelguard serve`.

- `GET /health` → local preview status.
- `POST /v1/skills/inspect` → parse/inspect input text, no model invocation.
- `POST /v1/compilations/plan` → preview intended stages, no work queued or run.

Request JSON: `{"kind":"skill"|"harness","text":"...","method":"auto"|"prompt"|"lora"|"weightspace"}`.

**Next:** authenticated job creation, persistence, queue/worker integration, consent gates, polling/events, budgets, cancellation and artifact metadata. Explicitly version any API change. This is not production-hardened; don't open it to the network or submit sensitive customer input.
