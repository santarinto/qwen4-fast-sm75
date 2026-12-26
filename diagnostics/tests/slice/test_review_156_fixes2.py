"""Regression tests for the three blocking findings in architecture/reviews/156-fixes.md."""
from __future__ import annotations

import asyncio
import json
import time
import unittest

from diagnostics import models as m
from diagnostics.app import SSEStreamResponse, StreamRegistry
from diagnostics.errors import ServiceError
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.support import (
    http_client,
    post_start,
    start_service,
    temp_workdir,
    wait_for_terminal,
    wait_until,
)

NO_FILTERS = {"kind": None, "phase": None, "position": None, "layer": None, "rank": None}


def parse_sse_block(raw_frame: bytes) -> dict[str, str]:
    item: dict[str, str] = {}
    for line in raw_frame.decode("utf-8").split("\n"):
        if ": " in line:
            key, value = line.split(": ", 1)
            item[key] = value
    return item


def parse_sse_frames(raw: bytes) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    for block in raw.split(b"\n\n"):
        if not block.strip():
            continue
        parsed = parse_sse_block(block)
        if parsed:
            frames.append(parsed)
    return frames


def run_start_request(request_id: str, **limits: object) -> m.RunStartRequest:
    data: dict[str, object] = {
        "request_id": request_id,
        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
        "preset": "sim_two_token_v1",
    }
    if limits:
        data["limits"] = limits
    return m.RunStartRequest.model_validate(data)


class LiveSseRetentionTests(unittest.TestCase):
    def _live_retention_case(self, *, filter_kind: str | None) -> None:
        with temp_workdir("fix2-live-retention-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            writer_gate = td / "writer-gate"  # deliberately absent until seq 2 has been read
            with start_service(
                td,
                barrier_file=release,
                writer_barrier_file=writer_gate,
                writer_barrier_after_events=1,
            ) as service:
                client = http_client()
                try:
                    started = post_start(
                        client,
                        service,
                        f"live-ret-{filter_kind or 'all'}",
                        journal_event_limit=8,
                        subscriber_queue_records=1,
                    )
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    params = {"after": "0"}
                    if filter_kind is not None:
                        params["kind"] = filter_kind
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(),
                        params=params,
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        iterator = response.iter_bytes()
                        buffer = b""
                        before_release: list[bytes] = []
                        while len(before_release) < 2:
                            chunk = next(iterator)
                            if chunk:
                                buffer += chunk
                            while b"\n\n" in buffer and len(before_release) < 2:
                                frame, buffer = buffer.split(b"\n\n", 1)
                                if frame.strip():
                                    before_release.append(frame)
                        before = [parse_sse_block(frame) for frame in before_release]
                        self.assertEqual([frame.get("id") for frame in before], ["1", "2"])
                        if filter_kind is None:
                            self.assertEqual([frame.get("event") for frame in before], ["state", "state"])
                        else:
                            self.assertEqual([frame.get("event") for frame in before], ["checkpoint", "checkpoint"])
                        # Release immediately after the complete seq 2 frame has been read.
                        writer_gate.write_text("go\n", encoding="utf-8")
                        remainder = buffer + b"".join(iterator)
                    all_raw = b"\n\n".join(before_release) + b"\n\n" + remainder
                    frames = parse_sse_frames(all_raw)
                    ids = [frame.get("id") for frame in frames]
                    gaps = [frame for frame in frames if frame.get("event") == "gap"]
                    if gaps:
                        # Explicit retention gap path: missing 3..7 is reported once with recovery cursor.
                        self.assertEqual(len(gaps), 1)
                        self.assertEqual(ids, ["1", "2", "7", "8", "9", "10", "11", "12", "13", "14", "15"])
                        self.assertFalse(any(frame.get("id") in {"3", "4", "5", "6"} for frame in frames))
                        self.assertEqual(frames.index(gaps[0]), 2)
                        self.assertEqual(gaps[0].get("id"), "7")
                        gap = json.loads(gaps[0]["data"])
                        self.assertEqual(gap["scope"], "stream")
                        self.assertEqual(gap["reason"], "journal_retention")
                        self.assertEqual(gap["from_seq"], "3")
                        self.assertEqual(gap["to_seq"], "7")
                        self.assertEqual(gap["missing_from_seq"], "3")
                        self.assertEqual(gap["missing_to_seq"], "7")
                        self.assertEqual(gap["dropped_count"], 5)
                        self.assertEqual(gap["recovery_cursor"], "7")
                        self.assertEqual(gap["next_cursor"], "7")
                        self.assertEqual(gap["low_seq"], "8")
                        self.assertEqual(gap["high_seq"], "15")
                    else:
                        # Contiguous all-frames case is also valid when the reader caught up before eviction.
                        self.assertEqual(ids, [str(i) for i in range(1, 16)])
                    if filter_kind is None:
                        self.assertTrue(all(frame.get("event") != "checkpoint" for frame in frames))
                        tokens = [
                            json.loads(frame["data"])["payload"]["token_id"]
                            for frame in frames
                            if frame.get("event") == "token"
                        ]
                        self.assertEqual(tokens, [201, 202])
                        last = frames[-1]
                        self.assertEqual(last.get("event"), "state")
                        self.assertEqual(json.loads(last["data"])["payload"]["state"], "succeeded")
                    else:
                        tokens = [
                            (frame.get("id"), json.loads(frame["data"])["payload"]["token_id"])
                            for frame in frames
                            if frame.get("event") == "token"
                        ]
                        self.assertEqual(tokens, [("8", 201), ("14", 202)])
                        checkpoints = [frame for frame in frames if frame.get("event") == "checkpoint"]
                        expected_checkpoints = (
                            ["1", "2", "9", "10", "11", "12", "13", "15"]
                            if gaps
                            else [str(i) for i in range(1, 16) if i not in {8, 14}]
                        )
                        self.assertEqual([frame.get("id") for frame in checkpoints], expected_checkpoints)
                        self.assertEqual(json.loads(frames[-1]["data"])["complete"], True)
                        self.assertEqual(frames[-1].get("event"), "checkpoint")

                    snapshot = client.get(service.base_url + f"/runs/{rid}", headers=service.headers()).json()
                    self.assertEqual(snapshot["state"], "succeeded")
                    self.assertEqual(snapshot["cursors"]["low_seq"], "8")
                    self.assertEqual(snapshot["stats"]["subscriber_overflow_disconnects"], 0)
                    self.assertEqual(snapshot["stats"]["subscriber_stall_disconnects"], 0)
                    self.assertEqual(snapshot["stats"]["subscriber_records_dropped"], 0)
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])

                    # Cursor after=2 has the same shared stale semantics as the stream gap.
                    stale = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "2", "wait_ms": "0"},
                    )
                    self.assertEqual(stale.status_code, 410)
                    err = stale.json()["error"]
                    self.assertEqual(err["code"], "stale_cursor")
                    self.assertEqual(err["details"]["recovery_cursor"], "7")
                    self.assertEqual(err["details"]["missing_from"], "3")
                    self.assertEqual(err["details"]["missing_to"], "7")

                    # Reconnect with Last-Event-ID at recovery cursor 7 resumes 8..15 without duplicates.
                    reconnect_params = {"kind": filter_kind} if filter_kind is not None else None
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(**{"Last-Event-ID": "7"}),
                        params=reconnect_params,
                    ) as reconnect:
                        self.assertEqual(reconnect.status_code, 200)
                        reconnect_raw = b"".join(reconnect.iter_bytes())
                    reconnect_frames = parse_sse_frames(reconnect_raw)
                    self.assertEqual([frame.get("id") for frame in reconnect_frames], [str(i) for i in range(8, 16)])
                    self.assertTrue(all(frame.get("event") != "gap" for frame in reconnect_frames))
                    self.assertEqual(len({frame.get("id") for frame in reconnect_frames}), 8)

                    # Boundary: last delivered retained event cursor 8 resumes at 9, no duplicate 8.
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(**{"Last-Event-ID": "8"}),
                        params={"kind": filter_kind} if filter_kind is not None else None,
                    ) as reconnect8:
                        reconnect8_raw = b"".join(reconnect8.iter_bytes())
                    reconnect8_frames = parse_sse_frames(reconnect8_raw)
                    self.assertEqual([frame.get("id") for frame in reconnect8_frames], [str(i) for i in range(9, 16)])

                    # Earlier stale reconnect is explicitly rejected with recovery cursor instead of silently jumping.
                    stale_reconnect = client.get(
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(**{"Last-Event-ID": "2"}),
                    )
                    self.assertEqual(stale_reconnect.status_code, 410)
                    stale_err = stale_reconnect.json()["error"]
                    self.assertEqual(stale_err["code"], "stale_cursor")
                    self.assertEqual(stale_err["details"]["recovery_cursor"], "7")
                    self.assertEqual(stale_err["details"]["missing_from"], "3")
                    self.assertEqual(stale_err["details"]["missing_to"], "7")
                finally:
                    client.close()

    def test_review_live_retention_unfiltered_actual_http_stream(self) -> None:
        self._live_retention_case(filter_kind=None)

    def test_review_live_retention_filtered_actual_http_stream(self) -> None:
        self._live_retention_case(filter_kind="token")

    def test_shared_cursor_window_commit_atomic_boundary(self) -> None:
        with temp_workdir("fix2-cursor-window-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                ref, _ = manager.start_run(
                    run_start_request("cursor-boundary", journal_event_limit=8)
                )
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="terminal")
                # Exactly recovery_cursor (low_seq - 1) is valid and yields retained rows.
                window = store.get_cursor_window(ref.run_id, 7)
                self.assertEqual((window.low_seq, window.high_seq, window.terminal_seq), (8, 15, 15))
                self.assertEqual([row[0] for row in window.rows], [8, 9, 10, 11, 12, 13, 14, 15])
                # One cursor earlier is stale and reports the exact missing range.
                with self.assertRaises(ServiceError) as ctx:
                    store.get_cursor_window(ref.run_id, 6)
                self.assertEqual(ctx.exception.code, "stale_cursor")
                self.assertEqual(ctx.exception.details["recovery_cursor"], "7")
                self.assertEqual(ctx.exception.details["missing_from"], "7")
                self.assertEqual(ctx.exception.details["missing_to"], "7")
                self.assertTrue(ctx.exception.details["low_seq"] == "8")
                # Compatibility helper uses the same low-water validation.
                with self.assertRaises(ServiceError) as legacy_ctx:
                    store.get_event_rows_after(ref.run_id, 6)
                self.assertEqual(legacy_ctx.exception.code, "stale_cursor")
            finally:
                manager.shutdown()
                store.close()


    def test_contiguous_all_frames_stream_without_eviction(self) -> None:
        with temp_workdir("fix2-contiguous-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            with start_service(td, barrier_file=release) as service:
                client = http_client()
                try:
                    started = post_start(client, service, "contiguous-stream", subscriber_queue_records=1)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    wait_for_terminal(client, service, rid)
                    with client.stream(
                        "GET",
                        service.base_url + f"/runs/{rid}/stream",
                        headers=service.headers(),
                        params={"after": "0"},
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        raw = b"".join(response.iter_bytes())
                    frames = parse_sse_frames(raw)
                    self.assertEqual([frame.get("id") for frame in frames], [str(i) for i in range(1, 16)])
                    self.assertTrue(all(frame.get("event") != "gap" for frame in frames))
                    self.assertEqual(frames[-1].get("event"), "state")
                    self.assertEqual(json.loads(frames[-1]["data"])["payload"]["state"], "succeeded")
                finally:
                    client.close()

    def test_deterministic_refill_gate_gap_unfiltered_and_filtered(self) -> None:
        for filter_kind in (None, "token"):
            with self.subTest(filter_kind=filter_kind):
                with temp_workdir("fix2-refill-gate-") as td:
                    store = JournalStore(td)
                    writer_gate = td / "writer-gate"
                    manager = RunManager(
                        store,
                        test_writer_barrier_file=writer_gate,
                        test_writer_barrier_after_events=1,
                    )
                    try:
                        req = m.RunStartRequest.model_validate(
                            {
                                "request_id": f"refill-gate-{filter_kind or 'all'}",
                                "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                "preset": "sim_two_token_v1",
                                "limits": {
                                    "journal_event_limit": 8,
                                    "subscriber_queue_records": 1,
                                    "deadline_ms": 10_000,
                                },
                            }
                        )
                        ref, _ = manager.start_run(req)
                        wait_until(
                            lambda: [
                                event.seq
                                for event in store.get_events(
                                    m.EventsReadRequest(
                                        run_id=ref.run_id,
                                        after="0",
                                        limit=64,
                                        wait_ms=0,
                                    )
                                ).items
                            ]
                            == ["1", "2"],
                            timeout=3.0,
                            label="seq 1,2 committed before writer gate",
                        )

                        async def scenario() -> bytes:
                            refill_gate = asyncio.Event()
                            seen_cursors: list[int] = []

                            async def before_refill(cursor: int) -> None:
                                seen_cursors.append(cursor)
                                if cursor == 2:
                                    await refill_gate.wait()

                            chunks: list[bytes] = []
                            disconnect = asyncio.Event()

                            async def send(message: dict) -> None:
                                if (
                                    message.get("type") == "http.response.body"
                                    and message.get("more_body")
                                    and message.get("body")
                                ):
                                    chunks.append(message["body"])

                            async def receive() -> dict:
                                await disconnect.wait()
                                return {"type": "http.disconnect"}

                            registry = StreamRegistry(4)
                            self.assertTrue(registry.acquire(ref.run_id))
                            response = SSEStreamResponse(
                                store=store,
                                run_id=ref.run_id,
                                after=0,
                                filters={
                                    "kind": filter_kind,
                                    "phase": None,
                                    "position": None,
                                    "layer": None,
                                    "rank": None,
                                },
                                limits=m.RunLimits(
                                    subscriber_queue_records=1,
                                    subscriber_stall_timeout_ms=200,
                                ),
                                service_limits=m.ServiceLimits(),
                                registry=registry,
                                test_before_refill=before_refill,
                            )
                            task = asyncio.create_task(response({}, receive, send))
                            for _ in range(200):
                                raw = b"".join(chunks)
                                frames = parse_sse_frames(raw)
                                if len(frames) >= 2 and [f.get("id") for f in frames[:2]] == ["1", "2"]:
                                    break
                                await asyncio.sleep(0.01)
                            else:
                                raise AssertionError("initial seq 1,2 frames not sent")
                            for _ in range(100):
                                if 2 in seen_cursors:
                                    break
                                await asyncio.sleep(0.01)
                            else:
                                raise AssertionError("refill gate did not block at cursor 2")
                            # Release writer and wait for all events to commit + retention evict 1..7
                            # while the pump is still deterministically gated before its refill.
                            writer_gate.write_text("go\n", encoding="utf-8")
                            for _ in range(300):
                                snap = store.get_snapshot(ref.run_id)
                                if snap.terminal and snap.cursors.low_seq == "8":
                                    break
                                await asyncio.sleep(0.01)
                            else:
                                raise AssertionError("writer did not finish retention eviction while gated")
                            refill_gate.set()
                            await asyncio.wait_for(task, timeout=3.0)
                            disconnect.set()
                            return b"".join(chunks)

                        raw = asyncio.run(scenario())
                    finally:
                        manager.shutdown()
                        store.close()
                    frames = parse_sse_frames(raw)
                    self.assertEqual(
                        [frame.get("id") for frame in frames],
                        ["1", "2", "7", "8", "9", "10", "11", "12", "13", "14", "15"],
                    )
                    gaps = [frame for frame in frames if frame.get("event") == "gap"]
                    self.assertEqual(len(gaps), 1)
                    self.assertEqual(frames.index(gaps[0]), 2)
                    gap = json.loads(gaps[0]["data"])
                    self.assertEqual(gap["from_seq"], "3")
                    self.assertEqual(gap["to_seq"], "7")
                    self.assertEqual(gap["recovery_cursor"], "7")
                    self.assertEqual(gap["low_seq"], "8")
                    self.assertEqual(gap["high_seq"], "15")
                    if filter_kind is None:
                        self.assertTrue(all(frame.get("event") != "checkpoint" for frame in frames))
                        self.assertEqual(
                            [
                                json.loads(frame["data"])["payload"]["token_id"]
                                for frame in frames
                                if frame.get("event") == "token"
                            ],
                            [201, 202],
                        )
                        self.assertEqual(json.loads(frames[-1]["data"])["payload"]["state"], "succeeded")
                    else:
                        self.assertEqual(
                            [frame.get("id") for frame in frames if frame.get("event") == "token"],
                            ["8", "14"],
                        )
                        self.assertEqual(
                            [frame.get("id") for frame in frames if frame.get("event") == "checkpoint"],
                            ["1", "2", "9", "10", "11", "12", "13", "15"],
                        )
                        self.assertEqual(json.loads(frames[-1]["data"])["complete"], True)


class BoundedAsgiSendTests(unittest.TestCase):
    def _completed_run(self, td):
        store = JournalStore(td)
        manager = RunManager(store)
        ref, _ = manager.start_run(run_start_request("bounded-send"))
        wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="terminal")
        return store, manager, ref.run_id

    @staticmethod
    def _response(store: JournalStore, run_id: str, registry: StreamRegistry, *, timeout_ms: int = 50) -> SSEStreamResponse:
        return SSEStreamResponse(
            store=store,
            run_id=run_id,
            after=0,
            filters=dict(NO_FILTERS),
            limits=m.RunLimits(subscriber_queue_records=1, subscriber_stall_timeout_ms=timeout_ms),
            service_limits=m.ServiceLimits(),
            registry=registry,
        )

    @staticmethod
    async def _leftover_tasks(base: set[asyncio.Task[object]]) -> list[asyncio.Task[object]]:
        await asyncio.sleep(0)
        current = asyncio.current_task()
        return [task for task in asyncio.all_tasks() if task not in base and task is not current]

    def test_review_persistently_blocked_sender_bounded_cleanup_once_and_healthy_reader(self) -> None:
        with temp_workdir("fix2-blocked-sender-") as td:
            store, manager, run_id = self._completed_run(td)
            try:
                async def scenario() -> None:
                    base_tasks = set(asyncio.all_tasks())
                    registry = StreamRegistry(4)
                    self.assertTrue(registry.acquire(run_id))
                    self.assertTrue(registry.acquire(run_id))
                    blocker = asyncio.Event()
                    blocked_sends: list[tuple[str | None, bool | None]] = []
                    healthy_chunks: list[bytes] = []

                    async def blocked_send(message: dict) -> None:
                        blocked_sends.append((message.get("type"), message.get("more_body")))
                        if message.get("type") == "http.response.body":
                            await blocker.wait()

                    async def healthy_send(message: dict) -> None:
                        if message.get("type") == "http.response.body" and message.get("more_body") and message.get("body"):
                            healthy_chunks.append(message["body"])

                    async def receive() -> dict:
                        await asyncio.Event().wait()
                        return {}

                    blocked = asyncio.create_task(self._response(store, run_id, registry)({}, receive, blocked_send))
                    healthy = asyncio.create_task(self._response(store, run_id, registry)({}, receive, healthy_send))
                    start = time.monotonic()
                    await asyncio.wait_for(asyncio.gather(blocked, healthy), timeout=1.0)
                    elapsed = time.monotonic() - start
                    self.assertLess(elapsed, 0.5)
                    self.assertEqual(blocked_sends, [("http.response.start", None), ("http.response.body", True)])
                    healthy_frames = parse_sse_frames(b"".join(healthy_chunks))
                    self.assertEqual([frame.get("id") for frame in healthy_frames], [str(i) for i in range(1, 16)])
                    self.assertEqual(registry.current(run_id), 0)
                    self.assertEqual(await self._leftover_tasks(base_tasks), [])
                    # All four subscriber slots are immediately reusable after the stall.
                    for _ in range(4):
                        self.assertTrue(registry.acquire(run_id))
                    for _ in range(4):
                        registry.release(run_id)
                    snapshot = store.get_snapshot(run_id)
                    self.assertEqual(snapshot.stats.subscriber_stall_disconnects, 1)
                    self.assertEqual(snapshot.stats.subscriber_overflow_disconnects, 0)
                    self.assertEqual(snapshot.stats.subscriber_records_dropped, 0)

                asyncio.run(scenario())
            finally:
                manager.shutdown()
                store.close()

    def test_review_final_only_blocked_send_bounded_once_with_healthy_reader(self) -> None:
        with temp_workdir("fix2-final-stall-") as td:
            store, manager, run_id = self._completed_run(td)
            try:
                async def scenario() -> None:
                    base_tasks = set(asyncio.all_tasks())
                    registry = StreamRegistry(4)
                    self.assertTrue(registry.acquire(run_id))
                    self.assertTrue(registry.acquire(run_id))
                    final_block = asyncio.Event()
                    final_attempts: list[bool] = []
                    body_chunks: list[bytes] = []
                    healthy_chunks: list[bytes] = []

                    async def final_only_send(message: dict) -> None:
                        if message.get("type") != "http.response.body":
                            return
                        if message.get("more_body"):
                            if message.get("body"):
                                body_chunks.append(message["body"])
                            return
                        final_attempts.append(True)
                        await final_block.wait()

                    async def healthy_send(message: dict) -> None:
                        if message.get("type") == "http.response.body" and message.get("more_body") and message.get("body"):
                            healthy_chunks.append(message["body"])

                    async def receive() -> dict:
                        await asyncio.Event().wait()
                        return {}

                    stalled = asyncio.create_task(self._response(store, run_id, registry)({}, receive, final_only_send))
                    healthy = asyncio.create_task(self._response(store, run_id, registry)({}, receive, healthy_send))
                    start = time.monotonic()
                    await asyncio.wait_for(asyncio.gather(stalled, healthy), timeout=1.0)
                    self.assertLess(time.monotonic() - start, 0.5)
                    self.assertEqual(final_attempts, [True])
                    frames = parse_sse_frames(b"".join(body_chunks))
                    self.assertEqual([frame.get("id") for frame in frames], [str(i) for i in range(1, 16)])
                    healthy_frames = parse_sse_frames(b"".join(healthy_chunks))
                    self.assertEqual([frame.get("id") for frame in healthy_frames], [str(i) for i in range(1, 16)])
                    self.assertEqual(registry.current(run_id), 0)
                    self.assertEqual(await self._leftover_tasks(base_tasks), [])
                    snapshot = store.get_snapshot(run_id)
                    self.assertEqual(snapshot.stats.subscriber_stall_disconnects, 1)
                    self.assertEqual(snapshot.stats.subscriber_overflow_disconnects, 0)
                    self.assertEqual(snapshot.stats.subscriber_records_dropped, 0)

                asyncio.run(scenario())
            finally:
                manager.shutdown()
                store.close()

    def test_boundary_start_send_and_disconnect_are_bounded(self) -> None:
        with temp_workdir("fix2-start-disconnect-") as td:
            store, manager, run_id = self._completed_run(td)
            try:
                async def start_stall() -> None:
                    base_tasks = set(asyncio.all_tasks())
                    registry = StreamRegistry(4)
                    self.assertTrue(registry.acquire(run_id))

                    async def send(message: dict) -> None:
                        await asyncio.Event().wait()

                    async def receive() -> dict:
                        await asyncio.Event().wait()
                        return {}

                    start = time.monotonic()
                    await asyncio.wait_for(
                        self._response(store, run_id, registry)({}, receive, send),
                        timeout=1.0,
                    )
                    self.assertLess(time.monotonic() - start, 0.5)
                    self.assertEqual(registry.current(run_id), 0)
                    self.assertEqual(await self._leftover_tasks(base_tasks), [])

                asyncio.run(start_stall())
                first_stall = store.get_snapshot(run_id).stats.subscriber_stall_disconnects
                self.assertEqual(first_stall, 1)

                async def disconnect_case() -> None:
                    base_tasks = set(asyncio.all_tasks())
                    registry = StreamRegistry(4)
                    self.assertTrue(registry.acquire(run_id))
                    chunks: list[bytes] = []

                    async def send(message: dict) -> None:
                        if message.get("type") == "http.response.body" and message.get("more_body") and message.get("body"):
                            chunks.append(message["body"])

                    async def receive() -> dict:
                        await asyncio.sleep(0.01)
                        return {"type": "http.disconnect"}

                    await asyncio.wait_for(
                        self._response(store, run_id, registry)({}, receive, send),
                        timeout=1.0,
                    )
                    self.assertEqual(registry.current(run_id), 0)
                    self.assertEqual(await self._leftover_tasks(base_tasks), [])

                asyncio.run(disconnect_case())
                snapshot = store.get_snapshot(run_id)
                # Healthy client disconnect is not a stalled write and is not counted twice.
                self.assertEqual(snapshot.stats.subscriber_stall_disconnects, 1)
                self.assertEqual(snapshot.stats.subscriber_overflow_disconnects, 0)
                self.assertEqual(snapshot.stats.subscriber_records_dropped, 0)
            finally:
                manager.shutdown()
                store.close()


class WriterDrainBudgetTests(unittest.TestCase):
    def test_review_writer_delay_12ms_deadline_3000_grace_50_succeeds_and_admits(self) -> None:
        with temp_workdir("fix2-writer12-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            with start_service(td, barrier_file=release, writer_delay_ms=12) as service:
                client = http_client()
                try:
                    started_at = time.monotonic()
                    started = post_start(
                        client,
                        service,
                        "delay12-exact",
                        deadline_ms=3000,
                        cleanup_grace_ms=50,
                    )
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(snap["state"], "succeeded")
                    # Check at/after the 500 ms point from the review reproduction.
                    remaining = 0.5 - (time.monotonic() - started_at)
                    if remaining > 0:
                        time.sleep(remaining)
                    at_500 = client.get(service.base_url + f"/runs/{rid}", headers=service.headers()).json()
                    self.assertTrue(at_500["terminal"])
                    self.assertEqual(at_500["state"], "succeeded")
                    self.assertEqual(at_500["terminal_reason"], "fixture_completed")
                    self.assertEqual(at_500["stats"]["journal_retention_dropped"], 0)
                    events = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "0", "limit": "64", "wait_ms": "0"},
                    ).json()
                    self.assertEqual(len(events["items"]), 15)
                    terminals = [
                        event
                        for event in events["items"]
                        if event["kind"] == "state" and event["payload"]["terminal"]
                    ]
                    self.assertEqual(len(terminals), 1)
                    self.assertEqual(terminals[0]["payload"]["state"], "succeeded")
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "succeeded")
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                    # Fresh admission succeeds instead of 503 store_quarantined.
                    second = post_start(client, service, "delay12-second")
                    self.assertEqual(second.status_code, 202)
                    second_terminal = wait_for_terminal(client, service, second.json()["run_id"], timeout=5.0)
                    self.assertEqual(second_terminal["state"], "succeeded")
                finally:
                    client.close()

    def test_boundary_writer_drain_exceeds_cleanup_grace_but_within_deadline_joins_writer(self) -> None:
        with temp_workdir("fix2-writer45-boundary-") as td:
            store = JournalStore(td)
            manager = RunManager(store, test_writer_delay_ms=45)
            try:
                ref, created = manager.start_run(
                    run_start_request(
                        "delay45-boundary",
                        deadline_ms=3000,
                        cleanup_grace_ms=50,
                    )
                )
                self.assertTrue(created)
                wait_until(
                    lambda: store.get_snapshot(ref.run_id).terminal,
                    timeout=5.0,
                    label="delay45 terminal",
                )
                snapshot = store.get_snapshot(ref.run_id)
                self.assertEqual(snapshot.state, "succeeded")
                self.assertIsNone(store.quarantined)
                worker = manager._workers[ref.run_id]
                if worker.thread is not None:
                    worker.thread.join(timeout=2.0)
                    self.assertFalse(worker.thread.is_alive())
                self.assertTrue(worker.observations["writer_joined"])
                self.assertTrue(worker.observations["writer_terminal_committed"])
                self.assertIsNone(worker.observations["quarantined"])
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.output_ids, [201, 202])
                second, created2 = manager.start_run(run_start_request("delay45-second-boundary"))
                self.assertTrue(created2)
                second_snap = wait_until(
                    lambda: (
                        snap
                        if (snap := store.get_snapshot(second.run_id)).terminal
                        else None
                    ),
                    timeout=5.0,
                    label="second delay45 terminal",
                )
                self.assertEqual(second_snap.state, "succeeded")
                self.assertIsNone(store.quarantined)
            finally:
                manager.shutdown()
                store.close()

    def test_boundary_zero_cleanup_grace_recoverable_writer_failure_is_not_quarantined(self) -> None:
        with temp_workdir("fix2-grace0-failure-") as td:
            store = JournalStore(td)
            manager = RunManager(store, test_writer_fail_after_events=0)
            try:
                ref, created = manager.start_run(
                    run_start_request("grace0-writer-fail", cleanup_grace_ms=0)
                )
                self.assertTrue(created)
                terminal = wait_until(
                    lambda: (
                        snap
                        if (snap := store.get_snapshot(ref.run_id)).terminal
                        else None
                    ),
                    timeout=3.0,
                    label="grace0 failed terminal",
                )
                self.assertEqual(terminal.state, "failed")
                self.assertEqual(terminal.terminal_reason, "writer_error")
                self.assertIsNone(store.quarantined)
                worker = manager._workers[ref.run_id]
                if worker.thread is not None:
                    worker.thread.join(timeout=2.0)
                    self.assertFalse(worker.thread.is_alive())
                self.assertTrue(worker.observations["writer_joined"])
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.state, "failed")
                # Slot released and fresh admission remains possible after recoverable failure.
                second, created2 = manager.start_run(run_start_request("grace0-fresh-start"))
                self.assertTrue(created2)
                terminal2 = wait_until(
                    lambda: (
                        snap
                        if (snap := store.get_snapshot(second.run_id)).terminal
                        else None
                    ),
                    timeout=5.0,
                    label="grace0 fresh terminal",
                )
                self.assertEqual(terminal2.state, "succeeded")
                self.assertIsNone(store.quarantined)
            finally:
                manager.shutdown()
                store.close()

    def test_unjoinable_writer_still_quarantines_after_bounded_cleanup(self) -> None:
        with temp_workdir("fix2-unjoinable-") as td:
            release = td / "release"
            release.write_text("release\n", encoding="utf-8")
            absent_gate = td / "absent-writer-gate"
            with start_service(
                td,
                barrier_file=release,
                writer_barrier_file=absent_gate,
                writer_barrier_after_events=1,
            ) as service:
                client = http_client()
                try:
                    started = post_start(
                        client,
                        service,
                        "unjoinable-writer",
                        deadline_ms=250,
                        cleanup_grace_ms=50,
                    )
                    self.assertEqual(started.status_code, 202)

                    def quarantined_start():
                        response = client.post(
                            service.base_url + "/runs",
                            headers=service.headers(**{"Content-Type": "application/json"}),
                            content=json.dumps(
                                {
                                    "request_id": "unjoinable-probe",
                                    "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                    "preset": "sim_two_token_v1",
                                }
                            ).encode(),
                        )
                        return response if response.status_code == 503 else None

                    probe = wait_until(quarantined_start, timeout=2.0, label="writer_join_timeout quarantine")
                    err = probe.json()["error"]
                    self.assertEqual(err["code"], "store_quarantined")
                    self.assertIn("writer_join_timeout", err["details"]["reason"])
                finally:
                    # Release the test-only gate so the writer daemon exits before service stop.
                    absent_gate.write_text("go\n", encoding="utf-8")
                    time.sleep(0.05)
                    client.close()

    def test_emergency_commit_failure_quarantines_and_reopen_recovers_interrupted(self) -> None:
        with temp_workdir("fix2-emergency-trigger-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                store._conn.execute(
                    "CREATE TRIGGER fail_seq3 BEFORE INSERT ON events "
                    "WHEN NEW.seq >= 3 BEGIN SELECT RAISE(ABORT, 'injected'); END"
                )
                ref, created = manager.start_run(run_start_request("trigger-failure"))
                self.assertTrue(created)
                wait_until(
                    lambda: store.quarantined is not None,
                    timeout=3.0,
                    label="emergency terminal quarantine",
                )
                self.assertIn("emergency_terminal_failed", store.quarantined or "")
                worker = manager._workers[ref.run_id]
                if worker.thread is not None:
                    worker.thread.join(timeout=2.0)
                    self.assertFalse(worker.thread.is_alive())
                with self.assertRaises(ServiceError) as ctx:
                    manager.start_run(run_start_request("trigger-failure-2"))
                self.assertEqual(ctx.exception.status, 503)
                self.assertEqual(ctx.exception.code, "store_quarantined")
                manager.shutdown()
                store._conn.execute("DROP TRIGGER fail_seq3")
                store.close()
            except Exception:
                manager.shutdown()
                try:
                    store._conn.execute("DROP TRIGGER IF EXISTS fail_seq3")
                except Exception:
                    pass
                store.close()
                raise

            reopened = JournalStore(td)
            manager2 = RunManager(reopened)
            try:
                interrupted = reopened.recover_interrupted()
                self.assertIn(ref.run_id, interrupted)
                recovered = reopened.get_snapshot(ref.run_id)
                self.assertTrue(recovered.terminal)
                self.assertEqual(recovered.state, "interrupted")
                self.assertEqual(recovered.terminal_reason, "service_restart")
                fresh, created2 = manager2.start_run(run_start_request("after-trigger-recovery"))
                self.assertTrue(created2)
                terminal = wait_until(
                    lambda: (
                        snap
                        if (snap := reopened.get_snapshot(fresh.run_id)).terminal
                        else None
                    ),
                    timeout=5.0,
                    label="fresh run after recovery",
                )
                self.assertEqual(terminal.state, "succeeded")
                result = reopened.get_result(fresh.run_id)
                self.assertEqual(result.result.output_ids, [201, 202])
                self.assertIsNone(reopened.quarantined)
            finally:
                manager2.shutdown()
                reopened.close()


if __name__ == "__main__":
    unittest.main()
