"""Regression tests for the four blocking findings in architecture/reviews/156.md."""
from __future__ import annotations

import asyncio
import json
import time
import unittest
from pathlib import Path

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics import models as m
from diagnostics.app import SSEStreamResponse, StreamRegistry
from diagnostics.errors import ServiceError
from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps
from diagnostics.registry import mcp_tools
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.support import (
    canonical_digest,
    http_client,
    mcp_params,
    post_start,
    run_cli,
    start_service,
    stop_process,
    temp_workdir,
    wait_for_terminal,
    wait_for_token1,
    wait_until,
)


def parse_sse_blocks(raw: bytes) -> list[dict[str, str]]:
    text = raw.decode("utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip() and not b.startswith(":")]
    out: list[dict[str, str]] = []
    for block in blocks:
        item: dict[str, str] = {}
        for line in block.split("\n"):
            if ": " in line:
                key, value = line.split(": ", 1)
                item[key] = value
        out.append(item)
    return out


class AdmissionAndWriterSupervisionTests(unittest.TestCase):
    def test_review_oversized_limits_rejected_before_admission_and_boundary(self) -> None:
        with temp_workdir("fix-admission-") as td:
            (td / "release").write_text("release\n", encoding="utf-8")
            with start_service(td) as service:
                client = http_client()
                try:
                    # Review reproduction 1: 65-char request id + max_event_bytes 512
                    r = post_start(
                        client,
                        service,
                        "s" * 65,
                        max_event_bytes=512,
                        deadline_ms=150,
                        cleanup_grace_ms=100,
                    )
                    self.assertEqual(r.status_code, 400)
                    err = r.json()["error"]
                    self.assertEqual(err["code"], "limits_infeasible")
                    self.assertEqual(err["request_id"], "s" * 65)
                    self.assertGreater(err["details"]["required_max_event_bytes"], 512)
                    # Review reproduction 2: cap2 + max_event_bytes 720
                    r2 = post_start(client, service, "cap2", max_event_bytes=720)
                    self.assertEqual(r2.status_code, 400)
                    self.assertEqual(r2.json()["error"]["code"], "limits_infeasible")
                    self.assertEqual(r2.json()["error"]["details"]["required_max_event_bytes"], 892)
                    # Nothing was admitted; the slot is free, not busy.
                    runs = client.get(service.base_url + "/runs", headers=service.headers()).json()
                    self.assertEqual(runs["total"], 0)
                    # Boundary for a fresh request id: one byte below minimum rejected, exact minimum accepted and finishes.
                    probe = post_start(client, service, "boundary-ok", max_event_bytes=512)
                    self.assertEqual(probe.status_code, 400)
                    boundary = probe.json()["error"]["details"]["required_max_event_bytes"]
                    too_small = post_start(client, service, "boundary-ok", max_event_bytes=boundary - 1)
                    self.assertEqual(too_small.status_code, 400)
                    self.assertEqual(too_small.json()["error"]["code"], "limits_infeasible")
                    ok = post_start(client, service, "boundary-ok", max_event_bytes=boundary)
                    self.assertEqual(ok.status_code, 202)
                    rid = ok.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid)
                    self.assertEqual(snap["state"], "succeeded")
                    events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    self.assertEqual(len(events["items"]), 15)
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                    self.assertEqual(client.get(service.base_url + "/runs", headers=service.headers()).json()["total"], 1)
                finally:
                    client.close()

    def test_review_writer_failure_supervision_one_failure_slot_release_restart(self) -> None:
        with temp_workdir("fix-writerfail-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            runtime = td / "runtime"
            # First run gets an injected writer failure after 2 queued commits.
            cm = start_service(td, runtime_dir=runtime, barrier_file=release, writer_fail_after_events=2)
            service = cm.__enter__()
            client = http_client()
            try:
                ref = post_start(client, service, "wf-1").json()
                rid = ref["run_id"]
                snap = wait_for_terminal(client, service, rid, timeout=5.0)
                self.assertEqual(snap["state"], "failed")
                self.assertEqual(snap["terminal_reason"], "writer_error")
                self.assertTrue(snap["terminal"])
                events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                terminals = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                self.assertEqual(len(terminals), 1)
                self.assertEqual(terminals[0]["payload"]["state"], "failed")
                result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["result"]["state"], "failed")
                # Slot released: a new start after recoverable failure succeeds.
                ok = post_start(client, service, "wf-2")
                self.assertEqual(ok.status_code, 202)
                snap2 = wait_for_terminal(client, service, ok.json()["run_id"], timeout=5.0)
                self.assertEqual(snap2["state"], "succeeded")
                # Stop/restart: failed terminal persists, result readable, new start works.
                stop_process(service)
                self.assertFalse((runtime / "endpoint.json").exists())
            finally:
                client.close()
                cm.__exit__(None, None, None)

            cm2 = start_service(td, runtime_dir=runtime, barrier_file=release)
            service2 = cm2.__enter__()
            client2 = http_client()
            try:
                snap_after = client2.get(service2.base_url + f"/runs/{rid}", headers=service2.headers()).json()
                self.assertEqual(snap_after["state"], "failed")
                self.assertTrue(snap_after["terminal"])
                events_after = client2.get(service2.base_url + f"/runs/{rid}/events", headers=service2.headers()).json()
                self.assertEqual(
                    sum(1 for e in events_after["items"] if e["kind"] == "state" and e["payload"]["terminal"]), 1
                )
                result_after = client2.get(service2.base_url + f"/runs/{rid}/result", headers=service2.headers()).json()
                self.assertEqual(result_after["result"]["state"], "failed")
                r3 = post_start(client2, service2, "wf-3")
                self.assertEqual(r3.status_code, 202)
                self.assertEqual(wait_for_terminal(client2, service2, r3.json()["run_id"], timeout=5.0)["state"], "succeeded")
            finally:
                client2.close()
                cm2.__exit__(None, None, None)

    def test_review_unusable_store_is_explicitly_quarantined(self) -> None:
        class AlwaysFailAppendStore(JournalStore):
            def append_event(self, run_id: str, event: m.AnyEvent):
                raise RuntimeError("simulated journal write failure")

        with temp_workdir("fix-quarantine-") as td:
            store = AlwaysFailAppendStore(td)
            manager = RunManager(store)
            try:
                req = m.RunStartRequest.model_validate(
                    {
                        "request_id": "quar-1",
                        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                        "preset": "sim_two_token_v1",
                    }
                )
                ref, created = manager.start_run(req)
                self.assertTrue(created)
                wait_until(lambda: store.quarantined is not None, timeout=3.0, label="store quarantine")
                self.assertIn("emergency_terminal_failed", store.quarantined or "")
                worker = manager._workers[ref.run_id]
                if worker.thread is not None:
                    worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive() if worker.thread else False)
                with self.assertRaises(ServiceError) as ctx:
                    manager.start_run(
                        m.RunStartRequest.model_validate(
                            {
                                "request_id": "quar-2",
                                "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                "preset": "sim_two_token_v1",
                            }
                        )
                    )
                self.assertEqual(ctx.exception.status, 503)
                self.assertEqual(ctx.exception.code, "store_quarantined")
            finally:
                manager.shutdown()
                store.close()


class CancelDeadlineArbitrationTests(unittest.TestCase):
    def test_review_cancel_arbitrates_at_commit_before_queued_tokens_and_success(self) -> None:
        with temp_workdir("fix-cancel-race-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            writer_gate = td / "writer-release"
            with start_service(
                td,
                barrier_file=release,
                writer_barrier_file=writer_gate,
                writer_barrier_after_events=7,
            ) as service:
                client = http_client()
                try:
                    r = post_start(client, service, "race-cancel-1")
                    self.assertEqual(r.status_code, 202)
                    rid = r.json()["run_id"]
                    # Deterministic writer barrier: accepted + 7 queued events (through token 1) commit, then hold.
                    wait_until(
                        lambda: len(
                            client.get(
                                service.base_url + f"/runs/{rid}/events",
                                headers=service.headers(),
                                params={"after": "0", "limit": "64", "wait_ms": "0"},
                            ).json()["items"]
                        )
                        == 8,
                        timeout=5.0,
                        label="7 queued events committed before writer barrier",
                    )
                    pre = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    self.assertEqual([e["seq"] for e in pre["items"]], [str(i) for i in range(1, 9)])
                    self.assertEqual(pre["items"][-1]["kind"], "token")
                    self.assertEqual(pre["items"][-1]["payload"]["token_id"], 201)
                    cancel = client.post(
                        service.base_url + f"/runs/{rid}/cancel",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=b'{"request_id":"race-cancel-ack"}',
                    )
                    self.assertEqual(cancel.status_code, 200)
                    self.assertEqual(cancel.json()["state"], "cancelling")
                    self.assertFalse(cancel.json()["terminal"])
                    cancelling_seq = int(cancel.json()["cursors"]["high_seq"])
                    self.assertEqual(cancelling_seq, 9)
                    # Release writer: queued layers/copy/token2 must be dropped, queued success converted to cancelled.
                    writer_gate.write_text("go\n", encoding="utf-8")
                    snap = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(snap["state"], "cancelled")
                    self.assertEqual(snap["terminal_reason"], "cancelled")
                    events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    self.assertEqual(events["items"][-1]["kind"], "state")
                    self.assertEqual(events["items"][-1]["payload"]["state"], "cancelled")
                    terminals = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                    self.assertEqual(len(terminals), 1)
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in events["items"]))
                    self.assertFalse(
                        any(e["kind"] == "token" and int(e["seq"]) > cancelling_seq for e in events["items"])
                    )
                    self.assertFalse(
                        any(e["kind"] == "token" and e["payload"]["token_id"] == 202 for e in events["items"])
                    )
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "cancelled")
                    self.assertEqual(result["result"]["output_ids"], [201])
                    # Slot released and writer joined before new work.
                    r2 = post_start(client, service, "race-cancel-2")
                    self.assertEqual(r2.status_code, 202)
                    snap2 = wait_for_terminal(client, service, r2.json()["run_id"], timeout=5.0)
                    self.assertEqual(snap2["state"], "succeeded")
                finally:
                    client.close()

    def test_review_deadline_arbitrates_at_commit_before_queued_tokens_and_success(self) -> None:
        with temp_workdir("fix-deadline-race-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            writer_gate = td / "writer-release"
            with start_service(
                td,
                barrier_file=release,
                writer_barrier_file=writer_gate,
                writer_barrier_after_events=7,
            ) as service:
                client = http_client()
                try:
                    t0 = time.monotonic()
                    r = post_start(client, service, "race-deadline-1", deadline_ms=250, cleanup_grace_ms=2000)
                    self.assertEqual(r.status_code, 202)
                    rid = r.json()["run_id"]
                    wait_until(
                        lambda: len(
                            client.get(
                                service.base_url + f"/runs/{rid}/events",
                                headers=service.headers(),
                                params={"after": "0", "limit": "64", "wait_ms": "0"},
                            ).json()["items"]
                        )
                        == 8,
                        timeout=5.0,
                        label="token1 committed before writer barrier",
                    )
                    # Hold writer past the absolute deadline, then release: queued success/token2 must lose.
                    remaining = (t0 + 0.36) - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                    writer_gate.write_text("go\n", encoding="utf-8")
                    snap = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(snap["state"], "timed_out")
                    self.assertEqual(snap["terminal_reason"], "deadline_exceeded")
                    events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    terminals = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                    self.assertEqual(len(terminals), 1)
                    self.assertEqual(terminals[0]["payload"]["state"], "timed_out")
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in events["items"]))
                    self.assertFalse(any(e["kind"] == "token" and e["payload"]["token_id"] == 202 for e in events["items"]))
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "timed_out")
                    self.assertEqual(result["result"]["output_ids"], [201])
                    r2 = post_start(client, service, "race-deadline-2")
                    self.assertEqual(r2.status_code, 202)
                    self.assertEqual(wait_for_terminal(client, service, r2.json()["run_id"], timeout=5.0)["state"], "succeeded")
                finally:
                    client.close()

    def test_review_exact_delayed_writer_cancel_and_timeout_races(self) -> None:
        # Review reproduction: --test-writer-delay-ms 45, cancel about 110 ms after start.
        with temp_workdir("fix-delay-cancel-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            with start_service(td, barrier_file=release, writer_delay_ms=45) as service:
                client = http_client()
                try:
                    r = post_start(client, service, "delay-cancel-1")
                    self.assertEqual(r.status_code, 202)
                    rid = r.json()["run_id"]
                    time.sleep(0.11)
                    cancel = client.post(
                        service.base_url + f"/runs/{rid}/cancel",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=b'{"request_id":"delay-cancel-ack"}',
                    )
                    self.assertEqual(cancel.status_code, 200)
                    self.assertIn(cancel.json()["state"], ("cancelling", "cancelled"))
                    snap = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(snap["state"], "cancelled")
                    events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    terminals = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                    self.assertEqual(len(terminals), 1)
                    self.assertEqual(terminals[0]["payload"]["state"], "cancelled")
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in events["items"]))
                    cancel_events = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["state"] == "cancelling"]
                    if cancel_events:
                        cseq = int(cancel_events[0]["seq"])
                        self.assertFalse(any(e["kind"] == "token" and int(e["seq"]) > cseq for e in events["items"]))
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "cancelled")
                    # New work is not stranded after the race.
                    r2 = post_start(client, service, "delay-cancel-2")
                    self.assertEqual(r2.status_code, 202)
                    self.assertEqual(wait_for_terminal(client, service, r2.json()["run_id"], timeout=5.0)["state"], "succeeded")
                finally:
                    client.close()

        # Review reproduction: deadline_ms 100, cleanup_grace_ms 200, writer delay 45 ms.
        with temp_workdir("fix-delay-timeout-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            with start_service(td, barrier_file=release, writer_delay_ms=45) as service:
                client = http_client()
                try:
                    r = post_start(client, service, "delay-timeout-1", deadline_ms=100, cleanup_grace_ms=200)
                    self.assertEqual(r.status_code, 202)
                    rid = r.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(snap["state"], "timed_out")
                    self.assertEqual(snap["terminal_reason"], "deadline_exceeded")
                    events = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    terminals = [e for e in events["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                    self.assertEqual(len(terminals), 1)
                    self.assertEqual(terminals[0]["payload"]["state"], "timed_out")
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in events["items"]))
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "timed_out")
                    r2 = post_start(client, service, "delay-timeout-2")
                    self.assertEqual(r2.status_code, 202)
                    self.assertEqual(wait_for_terminal(client, service, r2.json()["run_id"], timeout=5.0)["state"], "succeeded")
                finally:
                    client.close()


class PagingSseAndUiBackendTests(unittest.TestCase):
    def test_review_limit_filter_paging_http_mcp_cli_and_sse_checkpoints(self) -> None:
        with temp_workdir("fix-paging-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            with start_service(td, barrier_file=release) as service:
                client = http_client()
                try:
                    r = post_start(client, service, "page-run-1")
                    rid = r.json()["run_id"]
                    wait_for_terminal(client, service, rid)
                    # HTTP limit=1 pages all 15 in order, no duplicates, advancing cursor.
                    after = "0"
                    seen: list[str] = []
                    pages = 0
                    while True:
                        page = client.get(
                            service.base_url + f"/runs/{rid}/events",
                            headers=service.headers(),
                            params={"after": after, "limit": "1", "wait_ms": "0"},
                        ).json()
                        pages += 1
                        self.assertLessEqual(len(page["items"]), 1)
                        self.assertEqual(page["next_cursor"], page["scanned_through"])
                        self.assertEqual(page["scanned_through"], page["items"][-1]["seq"] if page["items"] else after)
                        seen.extend(e["seq"] for e in page["items"])
                        after = page["next_cursor"]
                        if page["complete"]:
                            break
                        self.assertLess(pages, 20)
                    self.assertEqual(seen, [str(i) for i in range(1, 16)])
                    self.assertEqual(pages, 15)
                    # after=3 limit=2 -> exactly 4,5 (then 6,7).
                    p1 = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "3", "limit": "2", "wait_ms": "0"},
                    ).json()
                    self.assertEqual([e["seq"] for e in p1["items"]], ["4", "5"])
                    self.assertEqual(p1["next_cursor"], "5")
                    self.assertFalse(p1["complete"])
                    p2 = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "5", "limit": "2", "wait_ms": "0"},
                    ).json()
                    self.assertEqual([e["seq"] for e in p2["items"]], ["6", "7"])
                    # kind=token filter limit=1 must return one token per page, advancing through filters.
                    t1 = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "0", "limit": "1", "kind": "token", "wait_ms": "0"},
                    ).json()
                    self.assertEqual([e["seq"] for e in t1["items"]], ["8"])
                    self.assertEqual(t1["next_cursor"], "13")
                    self.assertEqual(t1["scanned_through"], "13")
                    self.assertFalse(t1["complete"])
                    t2 = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": t1["next_cursor"], "limit": "1", "kind": "token", "wait_ms": "0"},
                    ).json()
                    self.assertEqual([e["seq"] for e in t2["items"]], ["14"])
                    self.assertEqual(t2["next_cursor"], "15")
                    self.assertTrue(t2["complete"])
                    # phase filter limit=2
                    pf = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "0", "limit": "2", "phase": "decode", "wait_ms": "0"},
                    ).json()
                    self.assertEqual(len(pf["items"]), 2)
                    self.assertTrue(all(e["phase"] == "decode" for e in pf["items"]))
                    # Real MCP and CLI honor limit/filter too.
                    async def mcp_paging() -> None:
                        async with stdio_client(mcp_params(service)) as (rstream, wstream):
                            async with ClientSession(rstream, wstream) as session:
                                await session.initialize()
                                m1 = await session.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "3", "limit": 2, "wait_ms": 0},
                                )
                                self.assertFalse(m1.isError)
                                self.assertEqual([e["seq"] for e in m1.structuredContent["items"]], ["4", "5"])
                                m2 = await session.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "0", "limit": 1, "kind": "token", "wait_ms": 0},
                                )
                                self.assertFalse(m2.isError)
                                self.assertEqual([e["seq"] for e in m2.structuredContent["items"]], ["8"])
                                self.assertFalse(m2.structuredContent["complete"])

                    anyio.run(mcp_paging)
                    c1 = run_cli(service, "events", rid, "--after", "3", "--limit", "2")
                    self.assertEqual(c1.returncode, 0, c1.stderr)
                    self.assertEqual([e["seq"] for e in json.loads(c1.stdout)["items"]], ["4", "5"])
                    c2 = run_cli(service, "events", rid, "--after", "0", "--limit", "1", "--kind", "token")
                    self.assertEqual(c2.returncode, 0, c2.stderr)
                    c2j = json.loads(c2.stdout)
                    self.assertEqual([e["seq"] for e in c2j["items"]], ["8"])
                    self.assertFalse(c2j["complete"])

                    # Healthy backlog catch-up with subscriber_queue_records=1 (fast replay must not overflow).
                    rq = post_start(client, service, "page-cap1-run", subscriber_queue_records=1)
                    rid_cap = rq.json()["run_id"]
                    wait_for_terminal(client, service, rid_cap)
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid_cap}/stream",
                        headers=service.headers(),
                        params={"after": "0"},
                    ) as stream:
                        self.assertEqual(stream.status_code, 200)
                        raw = b"".join(stream.iter_bytes())
                    blocks = parse_sse_blocks(raw)
                    self.assertEqual([b.get("id") for b in blocks], [str(i) for i in range(1, 16)])
                    self.assertEqual([b.get("event") for b in blocks][-1], "state")
                    snap_cap = client.get(service.base_url + f"/runs/{rid_cap}", headers=service.headers()).json()
                    self.assertEqual(snap_cap["stats"]["subscriber_queue_records"], 1)
                    self.assertLessEqual(snap_cap["stats"]["peak_subscriber_queue_depth"], 1)
                    self.assertEqual(snap_cap["stats"]["subscriber_overflow_disconnects"], 0)
                    self.assertEqual(snap_cap["stats"]["subscriber_stall_disconnects"], 0)
                    self.assertEqual(snap_cap["stats"]["subscriber_records_dropped"], 0)

                    # Filtered SSE emits id-bearing checkpoints and terminal complete=true at seq15.
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(),
                        params={"after": "0", "kind": "token"},
                    ) as filtered:
                        self.assertEqual(filtered.status_code, 200)
                        fraw = b"".join(filtered.iter_bytes())
                    fblocks = parse_sse_blocks(fraw)
                    self.assertEqual([b.get("id") for b in fblocks], [str(i) for i in range(1, 16)])
                    for block in fblocks:
                        self.assertIn("id", block)
                        self.assertIn("event", block)
                    event_blocks = [b for b in fblocks if b.get("event") == "token"]
                    self.assertEqual([b.get("id") for b in event_blocks], ["8", "14"])
                    self.assertEqual(json.loads(event_blocks[0]["data"])["payload"]["token_id"], 201)
                    self.assertEqual(json.loads(event_blocks[1]["data"])["payload"]["token_id"], 202)
                    checkpoints = [b for b in fblocks if b.get("event") == "checkpoint"]
                    self.assertEqual(len(checkpoints), 13)  # all non-token events, including terminal seq 15
                    for block in checkpoints:
                        data = json.loads(block["data"])
                        self.assertEqual(data["scanned_through"], block["id"])
                        self.assertIsInstance(data["complete"], bool)
                    self.assertEqual(checkpoints[-1]["id"], "15")
                    self.assertTrue(json.loads(checkpoints[-1]["data"])["complete"])
                    # Healthy replay did not mutate run loss due to checkpoint or backlog yield.
                    snap_cap2 = client.get(service.base_url + f"/runs/{rid_cap}", headers=service.headers()).json()
                    self.assertEqual(snap_cap2["stats"]["subscriber_overflow_disconnects"], 0)
                    self.assertEqual(snap_cap2["stats"]["subscriber_records_dropped"], 0)
                finally:
                    client.close()

    def test_review_byte_bounded_paging_no_skip_unit(self) -> None:
        with temp_workdir("fix-bytepaging-") as td:
            store = JournalStore(td, service_limits=m.ServiceLimits(max_page_bytes=1600))
            manager = RunManager(store)
            try:
                req = m.RunStartRequest.model_validate(
                    {
                        "request_id": "byte-paging",
                        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                        "preset": "sim_two_token_v1",
                    }
                )
                ref, _ = manager.start_run(req)
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="byte-paging terminal")
                after = "0"
                seen: list[str] = []
                pages = 0
                while True:
                    page = store.get_events(
                        m.EventsReadRequest(run_id=ref.run_id, after=after, limit=64, wait_ms=0)
                    )
                    pages += 1
                    page_bytes = sum(
                        len(canonical_json_bytes(item.model_dump(mode="json"))) for item in page.items
                    )
                    self.assertLessEqual(page_bytes, 1600)
                    self.assertEqual(page.next_cursor, page.scanned_through)
                    self.assertGreaterEqual(int(page.scanned_through), int(after))
                    seen.extend(item.seq for item in page.items)
                    after = page.next_cursor
                    if page.complete:
                        break
                    self.assertLess(pages, 30)
                self.assertGreater(pages, 1)
                self.assertEqual(seen, [str(i) for i in range(1, 16)])
                self.assertEqual(len(seen), len(set(seen)))
            finally:
                manager.shutdown()
                store.close()

    def test_review_healthy_sse_catchup_and_slow_reader_stall_are_separate(self) -> None:
        with temp_workdir("fix-sse-reader-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                req = m.RunStartRequest.model_validate(
                    {
                        "request_id": "sse-reader",
                        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                        "preset": "sim_two_token_v1",
                    }
                )
                ref, _ = manager.start_run(req)
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="sse run terminal")

                async def healthy() -> bytes:
                    chunks: list[bytes] = []

                    async def send(msg: dict) -> None:
                        if msg.get("type") == "http.response.body" and msg.get("more_body") and msg.get("body"):
                            chunks.append(msg["body"])

                    async def receive() -> dict:
                        await asyncio.Event().wait()
                        return {}

                    reg = StreamRegistry(4)
                    self.assertTrue(reg.acquire(ref.run_id))
                    resp = SSEStreamResponse(
                        store=store,
                        run_id=ref.run_id,
                        after=0,
                        filters={"kind": None, "phase": None, "position": None, "layer": None, "rank": None},
                        limits=m.RunLimits(subscriber_queue_records=1, subscriber_stall_timeout_ms=200),
                        service_limits=m.ServiceLimits(),
                        registry=reg,
                    )
                    await resp({}, receive, send)
                    return b"".join(chunks)

                raw = asyncio.run(healthy())
                blocks = parse_sse_blocks(raw)
                self.assertEqual([b.get("id") for b in blocks], [str(i) for i in range(1, 16)])
                snap_healthy = store.get_snapshot(ref.run_id)
                self.assertLessEqual(snap_healthy.stats.peak_subscriber_queue_depth, 1)
                self.assertEqual(snap_healthy.stats.subscriber_overflow_disconnects, 0)
                self.assertEqual(snap_healthy.stats.subscriber_stall_disconnects, 0)
                self.assertEqual(snap_healthy.stats.subscriber_records_dropped, 0)

                # Separate slow-reader test: stalled send closes and counts stall, not hydration overflow.
                async def slow() -> None:
                    async def slow_send(msg: dict) -> None:
                        if msg.get("type") == "http.response.start":
                            return
                        if msg.get("type") == "http.response.body" and msg.get("more_body"):
                            await asyncio.sleep(1.0)
                            return
                        return

                    async def receive() -> dict:
                        await asyncio.Event().wait()
                        return {}

                    reg = StreamRegistry(4)
                    self.assertTrue(reg.acquire(ref.run_id))
                    resp = SSEStreamResponse(
                        store=store,
                        run_id=ref.run_id,
                        after=0,
                        filters={"kind": None, "phase": None, "position": None, "layer": None, "rank": None},
                        limits=m.RunLimits(subscriber_queue_records=1, subscriber_stall_timeout_ms=50),
                        service_limits=m.ServiceLimits(),
                        registry=reg,
                    )
                    started = time.monotonic()
                    await resp({}, receive, slow_send)
                    self.assertLess(time.monotonic() - started, 1.0)

                asyncio.run(slow())
                snap_slow = store.get_snapshot(ref.run_id)
                self.assertEqual(snap_slow.stats.subscriber_stall_disconnects, 1)
                self.assertEqual(snap_slow.stats.subscriber_overflow_disconnects, 0)
                self.assertEqual(snap_slow.stats.subscriber_records_dropped, 0)
            finally:
                manager.shutdown()
                store.close()


if __name__ == "__main__":
    unittest.main()
