"""Unit/in-process tests for fixture semantics, queues, loss and retention."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

from diagnostics import models as m
from diagnostics.errors import ServiceError
from diagnostics.queues import BoundedProducerQueue, BoundedSubscriber
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.support import temp_workdir, wait_until


def make_request(request_id: str, **limits: object) -> m.RunStartRequest:
    body: dict[str, object] = {
        "request_id": request_id,
        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
        "preset": "sim_two_token_v1",
    }
    if limits:
        body["limits"] = limits
    return m.RunStartRequest.model_validate(body)


class FixtureTests(unittest.TestCase):
    def test_fixture_event_sequence_is_exact_and_synthetic(self) -> None:
        with temp_workdir("q4sm156-unit-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                ref, created = manager.start_run(make_request("unit-normal"))
                self.assertTrue(created)
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="normal terminal")
                snapshot = store.get_snapshot(ref.run_id)
                self.assertEqual(snapshot.state, "succeeded")
                self.assertTrue(snapshot.terminal)
                self.assertEqual(snapshot.descriptor.evidence_source, "simulated")
                self.assertEqual(snapshot.descriptor.capture_class, "plain")
                self.assertEqual(snapshot.descriptor.input_ids, [101, 102])
                self.assertFalse(snapshot.coverage.kernel_timing.available)
                self.assertEqual(snapshot.coverage.kernel_timing.reason, "unsupported")
                page = store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="0", limit=64, wait_ms=0))
                self.assertEqual(len(page.items), 15)
                self.assertEqual(page.low_seq, "1")
                self.assertEqual(page.high_seq, "15")
                self.assertTrue(page.complete)
                self.assertEqual(page.next_cursor, "15")
                self.assertEqual(page.dropped.producer_queue_dropped, 0)
                self.assertEqual(page.dropped.subscriber_records_dropped, 0)
                kinds = [(e.seq, e.kind, e.phase) for e in page.items]
                self.assertEqual(
                    kinds,
                    [
                        ("1", "state", "run"),
                        ("2", "state", "run"),
                        ("3", "cpu", "prefill"),
                        ("4", "layer_begin", "prefill"),
                        ("5", "layer_end", "prefill"),
                        ("6", "layer_begin", "prefill"),
                        ("7", "layer_end", "prefill"),
                        ("8", "token", "prefill"),
                        ("9", "copy", "decode"),
                        ("10", "layer_begin", "decode"),
                        ("11", "layer_end", "decode"),
                        ("12", "layer_begin", "decode"),
                        ("13", "layer_end", "decode"),
                        ("14", "token", "decode"),
                        ("15", "state", "terminal"),
                    ],
                )
                self.assertEqual(page.items[0].payload.state, "accepted")
                self.assertEqual(page.items[1].payload.state, "running")
                cpu = page.items[2]
                self.assertEqual(cpu.kind, "cpu")
                self.assertEqual(cpu.payload.timing.method, "simulated")
                self.assertEqual(cpu.payload.timing.clock_id, "sim.logical.v1")
                self.assertEqual(cpu.payload.timing.original_unit, "logical_tick")
                self.assertEqual((cpu.payload.timing.start_ns, cpu.payload.timing.end_ns), ("10", "30"))
                # Layers 0 and 1 are both present with begin/end pairs and missing kernel timing.
                layer_events = [e for e in page.items if e.kind in ("layer_begin", "layer_end")]
                self.assertEqual([e.layer for e in layer_events], [0, 0, 1, 1, 0, 0, 1, 1])
                for event in layer_events:
                    self.assertIn("kernel_timing:unsupported", [f"{x.field}:{x.reason}" for x in event.missing])
                token1 = page.items[7]
                self.assertEqual(token1.kind, "token")
                self.assertEqual((token1.payload.token_id, token1.payload.position, token1.payload.output_index), (201, 2, 0))
                copy = page.items[8]
                self.assertEqual(copy.kind, "copy")
                self.assertEqual(copy.payload.direction, "H2D")
                self.assertEqual(copy.payload.bytes, 8)
                self.assertEqual(copy.payload.timing.method, "simulated")
                self.assertEqual((copy.payload.timing.start_ns, copy.payload.timing.end_ns), ("40", "42"))
                token2 = page.items[13]
                self.assertEqual((token2.payload.token_id, token2.payload.position, token2.payload.output_index), (202, 3, 1))
                terminal = page.items[14]
                self.assertEqual((terminal.payload.state, terminal.payload.terminal), ("succeeded", True))
                self.assertEqual(terminal.phase, "terminal")
                serialized = json.dumps([e.model_dump(mode="json") for e in page.items])
                for forbidden in ("tok/s", "tokens/s", "tokens_per_second", "decode_tps", "prefill_tps"):
                    self.assertNotIn(forbidden, serialized.lower())
                self.assertNotIn('"kind": "kernel"', serialized)
                result = store.get_result(ref.run_id)
                self.assertEqual(result.status, "ready")
                assert result.status == "ready"
                self.assertEqual(result.result.state, "succeeded")
                self.assertEqual(result.result.output_ids, [201, 202])
                self.assertEqual([(t.position, t.token_id, t.event_seq) for t in result.result.tokens], [(2, 201, "8"), (3, 202, "14")])
                self.assertEqual(result.result.terminal_event_seq, "15")
                self.assertEqual(result.result.event_count, 15)
                self.assertEqual(result.result.loss.producer_queue_dropped, 0)
                self.assertEqual(result.result.loss.gaps, [])
            finally:
                manager.shutdown()
                store.close()

    def test_idempotency_busy_conflict_and_late_cancel_after_terminal(self) -> None:
        with temp_workdir("q4sm156-idem-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                req = make_request("unit-idem")
                ref1, created1 = manager.start_run(req)
                self.assertTrue(created1)
                ref2, created2 = manager.start_run(req)
                self.assertFalse(created2)
                self.assertEqual(ref1.run_id, ref2.run_id)
                # Same request_id with changed body conflicts (idempotency checked before busy).
                changed = make_request("unit-idem", deadline_ms=20_000)
                with self.assertRaises(ServiceError) as ctx:
                    manager.start_run(changed)
                self.assertEqual(ctx.exception.code, "idempotency_conflict")
                self.assertEqual(ctx.exception.status, 409)
                # Different key while run active hits zero-queue busy.
                with self.assertRaises(ServiceError) as ctx2:
                    manager.start_run(make_request("unit-other"))
                self.assertEqual(ctx2.exception.code, "busy")
                self.assertEqual(ctx2.exception.status, 409)
                wait_until(lambda: store.get_snapshot(ref1.run_id).terminal, timeout=5.0, label="terminal")
                terminal = store.get_snapshot(ref1.run_id)
                late1 = manager.cancel_run(m.RunCancelRequest(run_id=ref1.run_id, request_id="late-cancel-1"))
                late2 = manager.cancel_run(m.RunCancelRequest(run_id=ref1.run_id, request_id="late-cancel-2"))
                self.assertEqual((late1.state, late1.terminal_event_seq), (terminal.state, terminal.terminal_event_seq))
                self.assertEqual((late2.state, late2.terminal_event_seq), (terminal.state, terminal.terminal_event_seq))
                page = store.get_events(m.EventsReadRequest(run_id=ref1.run_id, after="0", limit=64, wait_ms=0))
                self.assertEqual(len(page.items), 15)
                self.assertEqual(sum(1 for e in page.items if e.kind == "state" and e.payload.terminal), 1)
            finally:
                manager.shutdown()
                store.close()


class QueueAndLossTests(unittest.TestCase):
    def test_producer_queue_optional_drop_and_control_wait(self) -> None:
        q = BoundedProducerQueue(1)
        self.assertTrue(q.put_optional("optional-1"))
        self.assertFalse(q.put_optional("optional-2"))
        self.assertEqual(q.dropped_optional, 1)
        self.assertEqual(q.peak_depth, 1)
        # Control item waits for bounded timeout while full; succeeds once space frees.
        self.assertFalse(q.put_control("control-1", timeout=0.01))
        self.assertEqual(q.dropped_control, 1)
        self.assertEqual(q.get(timeout=0.1), "optional-1")
        self.assertTrue(q.put_control("control-1", timeout=0.1))
        self.assertEqual(q.get(timeout=0.1), "control-1")

    def test_slow_subscriber_overflow_and_stall_are_separate_from_run_loss(self) -> None:
        slow = BoundedSubscriber(capacity=1)
        self.assertTrue(slow.offer("event-1"))
        self.assertEqual(slow.pending(), 1)
        self.assertFalse(slow.offer("event-2"))
        self.assertEqual(slow.overflow_disconnects, 1)
        self.assertEqual(slow.records_dropped, 1)
        self.assertEqual(slow.peak_depth, 1)
        self.assertTrue(slow.closed)
        self.assertEqual(slow.pop(), "event-1")
        stalled = BoundedSubscriber(capacity=4)
        stalled.mark_stall_disconnect()
        self.assertEqual(stalled.stall_disconnects, 1)
        self.assertTrue(stalled.closed)

        # Record those separate subscriber counters on an actual run snapshot.
        with temp_workdir("q4sm156-slow-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                ref, _ = manager.start_run(make_request("unit-slow"))
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="terminal")
                store.record_runtime_stats(
                    ref.run_id,
                    subscriber_peak=slow.peak_depth,
                    subscriber_overflow_disconnect=True,
                    subscriber_stall_disconnect=True,
                    subscriber_records_dropped=slow.records_dropped,
                )
                snap = store.get_snapshot(ref.run_id)
                self.assertEqual(snap.stats.subscriber_queue_records, 64)
                self.assertEqual(snap.stats.peak_subscriber_queue_depth, 1)
                self.assertEqual(snap.stats.subscriber_overflow_disconnects, 1)
                self.assertEqual(snap.stats.subscriber_stall_disconnects, 1)
                self.assertEqual(snap.stats.subscriber_records_dropped, 1)
                # Producer/run evidence loss is separate from slow-subscriber disconnect.
                self.assertEqual(snap.stats.producer_queue_dropped, 0)
                self.assertEqual(snap.loss.producer_queue_dropped, 0)
                self.assertEqual(snap.loss.subscriber_overflow_disconnects, 1)
                page = store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="0", limit=64, wait_ms=0))
                self.assertEqual(len(page.items), 15)
            finally:
                manager.shutdown()
                store.close()

    def test_producer_queue_overflow_emits_gap_preserves_control_tokens_and_counts(self) -> None:
        with temp_workdir("q4sm156-overflow-") as td:
            store = JournalStore(td)
            manager = RunManager(store, test_writer_delay_ms=30)
            try:
                ref, _ = manager.start_run(make_request("unit-overflow", producer_queue_capacity=1))
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=8.0, label="overflow terminal")
                snap = store.get_snapshot(ref.run_id)
                self.assertEqual(snap.state, "succeeded")
                self.assertGreater(snap.stats.producer_queue_dropped, 0)
                self.assertEqual(snap.stats.producer_queue_dropped, snap.stats.optional_detail_dropped)
                self.assertEqual(snap.stats.control_dropped, 0)
                self.assertEqual(snap.stats.producer_queue_capacity, 1)
                self.assertGreaterEqual(snap.stats.peak_producer_queue_depth, 1)
                self.assertGreater(snap.stats.memory_high_water_bytes, 0)
                self.assertGreaterEqual(len(snap.loss.gaps), 1)
                page = store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="0", limit=64, wait_ms=0))
                self.assertTrue(page.complete)
                gap_events = [e for e in page.items if e.kind == "gap"]
                self.assertGreaterEqual(len(gap_events), 1)
                self.assertEqual(page.dropped.producer_queue_dropped, snap.stats.producer_queue_dropped)
                token_events = [e for e in page.items if e.kind == "token"]
                self.assertEqual([e.payload.token_id for e in token_events], [201, 202])
                self.assertEqual(page.items[-1].kind, "state")
                self.assertEqual(page.items[-1].payload.state, "succeeded")
                result = store.get_result(ref.run_id)
                assert result.status == "ready"
                self.assertEqual(result.result.output_ids, [201, 202])
                self.assertEqual(result.result.loss.producer_queue_dropped, snap.stats.producer_queue_dropped)
                self.assertGreaterEqual(len(result.result.loss.gaps), 1)
            finally:
                manager.shutdown()
                store.close()

    def test_journal_retention_advances_low_seq_and_stale_cursor_recovers(self) -> None:
        with temp_workdir("q4sm156-retention-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                ref, _ = manager.start_run(make_request("unit-retention", journal_event_limit=10))
                wait_until(lambda: store.get_snapshot(ref.run_id).terminal, timeout=5.0, label="retention terminal")
                snap = store.get_snapshot(ref.run_id)
                self.assertEqual(snap.stats.journal_retention_dropped, 5)
                self.assertEqual((snap.cursors.low_seq, snap.cursors.high_seq), ("6", "15"))
                with self.assertRaises(ServiceError) as ctx:
                    store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="0", limit=64, wait_ms=0))
                self.assertEqual(ctx.exception.status, 410)
                self.assertEqual(ctx.exception.code, "stale_cursor")
                self.assertEqual(ctx.exception.details["recovery_cursor"], "5")
                self.assertEqual(ctx.exception.details["low_seq"], "6")
                self.assertEqual(ctx.exception.details["high_seq"], "15")
                recovered = store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="5", limit=64, wait_ms=0))
                self.assertEqual([e.seq for e in recovered.items], [str(x) for x in range(6, 16)])
                self.assertTrue(recovered.complete)
                self.assertEqual(recovered.dropped.journal_retention_dropped, 5)
                self.assertEqual(recovered.dropped.gaps[0].reason, "journal_retention")
                self.assertEqual(recovered.dropped.gaps[-1].recovery_cursor, "5")
                self.assertEqual(sum(g.dropped_count for g in recovered.dropped.gaps), 5)
                with self.assertRaises(ServiceError) as ctx_ahead:
                    store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="999", limit=64, wait_ms=0))
                self.assertEqual(ctx_ahead.exception.code, "invalid_cursor")
                result = store.get_result(ref.run_id)
                assert result.status == "ready"
                self.assertEqual(result.result.output_ids, [201, 202])
                self.assertEqual(result.result.event_count, 15)
            finally:
                manager.shutdown()
                store.close()


if __name__ == "__main__":
    unittest.main()
