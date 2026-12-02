# Orchestration and safety gates

**Owner workstream: run lifecycle, budget limits, state and parallel work.**

Future job lifecycle: `proposed → analyzing → generating → awaiting_review → training → evaluating → awaiting_release → delivered` with terminal `failed`/`cancelled`. These are **planned** states; the current preview returns only `inspected_only` and `plan_only`.

Own cancellation, idempotency, provenance, storage, queue workers and concurrency locks. API/CLI/website must not bypass approvals or run expensive background jobs without an explicit user action and quota.
