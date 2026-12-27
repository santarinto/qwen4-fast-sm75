# Diagnostics / model-workbench foundation (offline)

This branch adds the offline developer-diagnostics foundation and a small Local Chat placeholder fix. It is intentionally bounded: there is no live model loading, GPU/engine execution, production server rewrite, or network deployment in these sources.

## Included foundation

| Area | Source | What is included |
|---|---|---|
| Typed contract | `diagnostics/registry.py`, `diagnostics/models.py`, `diagnostics/generated/` | One operation registry drives JSON Schemas, OpenAPI, TypeScript bindings and stdio MCP tool schemas for the `diag_v1_*` operations. Capabilities, runs, status, cancel, events, and result are implemented against the simulator; import/compare/profile/reload remain unavailable future operations. |
| Local service clients | `diagnostics/app.py`, `diagnostics/client.py`, `diagnostics/cli.py`, `diagnostics/mcp_server.py` | Loopback HTTP service, CLI and stdio MCP clients share the typed registry and fail closed with a safe unavailable error when the service is absent. |
| IQ worker protocol adapter | `diagnostics/adapters/iq_stdio/`, `diagnostics/tests/slice/`, `diagnostics/tests/harness/` | Deterministic fake/scripted child-process protocol tests for the raw-ID stdin/stdout worker boundary. No real engine binary or model is launched. |
| Inspector frontend | `web/src/diagnostics/`, `web/lab.html`, `web/vite.inspector.config.ts` | Reusable diagnostics panel and a separate local lab build. The public web entry remains independent. |
| Fixture-only Local Chat Inspector | `tools/chat_ui.html`, `diagnostics/tests/harness/fixture_app.py`, `web/tests/diagnostics/` | The actual Local Chat shell mounts an Inspector drawer only when the disposable fixture app sends its explicit fixture-only enablement header. Normal health responses hide the entry and request no diagnostic assets. |
| Offline fixtures/tests | `diagnostics/fixture.py`, `diagnostics/tests/`, `web/tests/diagnostics/` | Simulator/fixed-CPU fake runs, wire parity, browser CDP harnesses, negative/offline cases, and cleanup checks. Everything runs loopback-only without model weights or GPU access. |

`tools/serve.py` keeps its existing routing, authentication, chat streaming and process ownership. No production diagnostic control listener, LAN route, nginx configuration, or deployment script is part of this branch.

## Composer placeholder and backend identity

The Local Chat composer starts with the generic placeholder `Message…`. The shell keeps `state.backendModel` (backend-confirmed display identity) separate from `state.model` (outgoing request model, falling back to `qwen4-35b-a3b` when no current confirmation exists):

- Identity and availability updates from `/health` and `/v1/telemetry` share a request-freshness order applied after body parsing and on errors. A stale response cannot overwrite a newer confirmed, unloaded, or unavailable state.
- Only a current HTTP-OK JSON response with `status: "ok"`, not `offline: true`, and a non-empty string `model` confirms a model. That confirmation updates both the `Message <model>…` placeholder and the outgoing request model label.
- Explicit unload/degraded/unavailable statuses, contradictory offline bodies, HTTP 401/403, failed health checks, and transport/parse failures clear the displayed identity and restore the neutral placeholder and request fallback. Invalid response bodies never change the request model.
- A valid `status: "ok"` response with no model clears confirmed identity while keeping the backend online (bare liveness). Optional telemetry absence (`404`) does not clear health-confirmed identity or mark the backend offline.
- The backend-reported model name is configuration/health metadata only; it is not proof that weights are resident in VRAM. The page never infers identity from the request label.
- While a reply is in flight, the composer keeps its neutral queue placeholder (`Type to queue a follow-up…`).

Covered offline through the actual shell entry by `diagnostics/tests/harness/test_workbench_placeholder.py` and `web/tests/diagnostics/workbench_placeholder_cdp.mjs`, including both health/telemetry completion orders, delayed success after unload, delayed failure after a newer confirmation, valid model switches, degraded/unloaded/contradictory responses, cold 503/offline, 401, transport failure, optional telemetry 404, and the actual outgoing request model label.

## Offline verification

Prerequisites already used by the existing development environment: Python 3.13.14 with Pydantic 2.14.4, Starlette 1.10.0, Uvicorn 0.57.0, httpx 0.29.0, and MCP SDK 1.30.0; Node v26.2.0 / npm 11.13.0 with `web/node_modules` present (Vite 6.4.6); Chromium 158.0.8127.107 for CDP. No dependency installs are required beyond that environment. The Python diagnostic dependencies currently come from that shared environment rather than a repository lockfile; record and pin equivalent versions when creating a reproducible distribution environment. `web/package-lock.json` and the project `LICENSE` are unchanged; preserve existing third-party notices (including `caniuse-lite` attribution) when distributing built web assets.

```bash
# TypeScript, Vite build (public + Inspector; build:inspector builds only the Inspector), web tests
cd web
./node_modules/.bin/tsc --noEmit
npm run build
node --experimental-strip-types --test tests/diagnostics.test.mjs
node --test tests/diagnostics/lab_contract.test.mjs tests/diagnostics/inspector_contract.test.mjs

# Python offline service, worker, harness and placeholder suites
cd ..
python -B -m unittest discover -s diagnostics/tests/slice -v
python -B -m unittest discover -s diagnostics/tests/harness -v
python -B -m unittest tests.test_serve_auth tests.test_serve_health \
  tests.test_serve_post_framing tests.test_serve_stream tests.test_chat_ui_preview_csp -v
```

The browser harness starts a disposable loopback fixture server and headless Chrome profile, runs the shell at `/`, and cleans up its Chrome/fixture processes. Tests must not contact a real model service, external/private service, GPU, or network route.

## Out of scope here

- Q4SM-158–Q4SM-162 import, compare, profiling, layer capture, and reload features.
- Live worker/model loading, GPU execution, or live chat-to-run correlation.
- Production 8080 Inspector mounting or any LAN/VPN deployment, nginx route, or privileged control exposure.
- The future model-testing Workbench / model-loader / Connect Agents redesign.

Deployment is a separate operator step after review. Keep host-specific nginx configs, addresses, backups, and research evidence outside source control.

## Q4SM-166 offline bound chat reply profiling (fixture only)

Q4SM-166 adds one explicit, single-use binding between a foreground Local Chat
reply and one diagnostic run in the disposable offline CPU fixture. There is no
real model, GPU, worker binary, external service or production chat correlation.

| Surface | Addition |
|---|---|
| Typed registry | Three additive operations while preserving the existing seven: `POST /diag/v1/chat/arms` (`diag_v1_chat_arm`), `POST /diag/v1/chat/runs` (`diag_v1_chat_start`, separate `chat.invoke` credential required) and `GET /diag/v1/chat/runs/{run_id}` (`diag_v1_chat_read`). JSON Schemas, OpenAPI, TypeScript bindings and stdio MCP tools are generated together. |
| Fixture profile | `offline_fake_chat_cpu_v1` generation `chat-fixture-gen-1`, preset `chat_two_token_v1`, one user text turn mapped deterministically to `[101,102,103]`, one Q157 fake CPU child `GEN nospec` producing `[201,202]`, greedy nospec, ≤16 input IDs, ≤8 output IDs, 30 s total and bounded cleanup/reap. |
| Binding | Arm handles are short-lived (≤30 s), opaque, in-memory, one-use and scoped to principal, attempt/request ID, payload digest, profile generation, profile digest and capture preset; one outstanding arm per principal. The same admission path reserves a run, binding, worker generation/ordinal/incarnation and chat completion ID before HTTP success, SSE role or child `GEN`. Replays/altered payloads/busy slots/stale generations/foreign principals reject before spawn; busy responses omit the occupant run ID for foreign principals. The Inspector verifies the saved reply's exact immutable binding before showing evidence or enabling actions and fails closed on missing, pending or mismatched lookups; cancellation may carry expected-binding headers checked atomically in the cancel transaction. |
| Credentials | Diagnostic capability/session (`diag.read`, `diag.capture`, `diag.control`) stays separate from chat invocation credentials (`Authorization: Bearer` on `/v1/chat/completions`; `X-Q4SM-Chat-Authorization`/`Authorization` chat credential on typed start). The diagnostic cookie remains `Path=/diag/v1`; browser diagnostics writes use CSRF; chat paths receive no diagnostic CSRF or cookie, and diagnostics paths receive no chat credential. Persistent run/journal/binding reads are principal-scoped. |
| Streaming and delivery | `tools/serve.py` accepts a disabled-by-default `binding_seam` on `make_handler`. The existing streaming serializer remains the only chat emitter; bound responses carry `X-Q4SM-Run-Id` and `X-Q4SM-Chat-Id`, and every SSE chunk identity matches the bound completion ID. Generation terminal state and assistant delivery status are distinct; overflow, sink failure, truncation, foreign chunk IDs, disconnect, Stop and cancellation never certify complete delivery and preserve valid compute outcome separately. |
| Shell UI | Test, Models, Runs and Agents navigation; configured fixture identity; visible effective settings, adjustable output limit, Stop and a one-shot **Profile this reply** opt-in for the next immediate foreground send; **Inspect** on bound assistant messages; empty Inspector missing-evidence reasons; Muse Glimmer 1.5 explicitly unavailable. Ordinary sends and compaction never inherit an arm. With no fixture signal, typing and sending produce zero diagnostic/lab/Inspector-asset traffic. |
| Offline fixture | `diagnostics/tests/q166/server.py` composes the public ASGI fixture around the real `serve.make_handler` internal loopback server and real diagnostics app. It is test-only; no `serve.main` path is invoked. Deterministic test-only faults/controls cover grouped/split writes, barriers, errors, overflow, sink failure, delivery faults, truncation and two-principal negatives. |

Verification lives in `diagnostics/tests/q166/` and
`web/tests/diagnostics/chat_binding_cdp.mjs` / `chat_binding_fox_regression_cdp.mjs` /
`chat_ui_edge_cdp.mjs`, with evidence frozen outside source control under
`.research/web-debug-ui/chat-binding/` and its correction receipt under
`.research/web-debug-ui/chat-binding-correction/`. Known gaps remain intentionally
explicit: synthetic fixture only, no native layer/device timing, no prompt text
or credentials in projection/logs, no model lifecycle/load/switch/unload
(Q167), and no production/LAN/live path change.
