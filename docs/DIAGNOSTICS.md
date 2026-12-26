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
