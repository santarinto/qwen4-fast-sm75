"""SQLite journal, lifecycle state machine and cursor reader.

One service process owns one runtime directory and one SQLite writer.  All
state transitions and event commits are serialized under a re-entrant lock
inside short SQLite transactions.  The journal stores canonical event bytes
and their SHA-256 so HTTP, CLI and MCP clients read identical records.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from . import fixture as fx
from . import models as m
from .errors import ServiceError
from .jsonutil import canonical_json_bytes, canonical_json_dumps

_ANY_EVENT_ADAPTER = TypeAdapter(m.AnyEvent)


@dataclass(frozen=True)
class CursorWindow:
    """Atomically validated cursor window for HTTP pages and live SSE refills."""

    run_id: str
    low_seq: int
    high_seq: int
    terminal_seq: int | None
    loss: dict[str, Any]
    rows: list[tuple[int, str, int]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_stats(limits: m.RunLimits) -> dict[str, Any]:
    return {
        "event_count": 0,
        "total_events_committed": 0,
        "journal_bytes": 0,
        "producer_queue_capacity": limits.producer_queue_capacity,
        "peak_producer_queue_depth": 0,
        "producer_queue_dropped": 0,
        "optional_detail_dropped": 0,
        "control_dropped": 0,
        "journal_retention_dropped": 0,
        "subscriber_queue_records": limits.subscriber_queue_records,
        "peak_subscriber_queue_depth": 0,
        "subscriber_overflow_disconnects": 0,
        "subscriber_stall_disconnects": 0,
        "subscriber_records_dropped": 0,
        "memory_high_water_bytes": 0,
    }


def _default_loss() -> dict[str, Any]:
    return m.LossSummary().model_dump(mode="json")


class JournalStore:
    def __init__(self, runtime_dir: Path, service_limits: m.ServiceLimits | None = None):
        self.runtime_dir = Path(runtime_dir)
        self.service_limits = service_limits or m.ServiceLimits()
        self.quarantined: str | None = None
        self.runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.runtime_dir, 0o700)
        self.db_path = self.runtime_dir / "journal.sqlite3"
        existed = self.db_path.exists()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if not existed:
            os.chmod(self.db_path, 0o600)
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA journal_mode=DELETE")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def quarantine(self, reason: str) -> None:
        self.quarantined = reason[:256]
        with self._cond:
            self._cond.notify_all()

    def _raise_if_quarantined(self) -> None:
        if self.quarantined:
            raise ServiceError(
                503,
                "store_quarantined",
                "journal store is quarantined after an unrecoverable writer failure",
                details={"reason": self.quarantined},
            )

    def should_hurry(self, run_id: str) -> bool:
        with self._lock:
            row = self._run_row(run_id)
            if row["terminal_seq"] is not None or row["state"] in {
                "cancelling",
                "cancelled",
                "succeeded",
                "failed",
                "timed_out",
                "interrupted",
            }:
                return True
            return time.time() >= float(row["deadline_epoch"])

    def deadline_passed(self, run_id: str) -> bool:
        with self._lock:
            row = self._run_row(run_id)
            return time.time() >= float(row["deadline_epoch"])

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    principal TEXT NOT NULL DEFAULT 'operator',
                    body_sha256 TEXT NOT NULL,
                    state TEXT NOT NULL,
                    descriptor_json TEXT NOT NULL,
                    limits_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    deadline_epoch REAL NOT NULL,
                    terminal_at TEXT,
                    terminal_seq INTEGER,
                    terminal_reason TEXT,
                    next_seq INTEGER NOT NULL,
                    high_seq INTEGER NOT NULL,
                    low_seq INTEGER NOT NULL,
                    journal_bytes INTEGER NOT NULL,
                    outputs_json TEXT NOT NULL,
                    loss_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    result_json TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    event_sha256 TEXT NOT NULL,
                    bytes INTEGER NOT NULL,
                    PRIMARY KEY (run_id, seq),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS idempotency (
                    principal TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    body_sha256 TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    PRIMARY KEY (principal, operation, request_id)
                );
                CREATE TABLE IF NOT EXISTS chat_bindings (
                    run_id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    chat_completion_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    profile_generation TEXT NOT NULL,
                    profile_sha256 TEXT NOT NULL,
                    capture_preset TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    history_digest_sha256 TEXT NOT NULL,
                    worker_generation INTEGER NOT NULL,
                    invocation_ordinal INTEGER NOT NULL,
                    worker_incarnation TEXT NOT NULL,
                    effective_options_json TEXT NOT NULL,
                    binding_adapter TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    delivery_reason TEXT,
                    finish_reason TEXT,
                    delivery_complete INTEGER NOT NULL DEFAULT 0,
                    reply_started INTEGER NOT NULL DEFAULT 0,
                    reply_finished INTEGER NOT NULL DEFAULT 0,
                    next_delta_seq INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chat_deltas (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    delta_json TEXT NOT NULL,
                    bytes INTEGER NOT NULL,
                    PRIMARY KEY (run_id, seq),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    format TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_bytes INTEGER NOT NULL,
                    record_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifact_parts (
                    artifact_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    part_format TEXT NOT NULL,
                    length INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    content BLOB NOT NULL,
                    PRIMARY KEY (artifact_id, role),
                    FOREIGN KEY (artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_principal
                    ON artifacts(principal, created_at, artifact_id);
                """
            )
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
            if "deadline_epoch" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN deadline_epoch REAL NOT NULL DEFAULT 0")
            if "principal" not in cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN principal TEXT NOT NULL DEFAULT 'operator'")
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('next_run_counter', '1')")
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('next_worker_generation', '1')")
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('next_artifact_counter', '1')")

    # ------------------------------------------------------------------
    # Internal row helpers (caller holds the lock)
    # ------------------------------------------------------------------
    def _run_row(self, run_id: str, principal: str | None = None) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None or (principal is not None and row["principal"] != principal):
            raise ServiceError(404, "run_not_found", f"Run {run_id} does not exist")
        return row

    def _loss(self, row: sqlite3.Row) -> dict[str, Any]:
        return json.loads(row["loss_json"])

    def _stats(self, row: sqlite3.Row) -> dict[str, Any]:
        return json.loads(row["stats_json"])

    def _snapshot_from_row(self, row: sqlite3.Row) -> m.RunSnapshot:
        descriptor = m.RunDescriptor.model_validate(json.loads(row["descriptor_json"]))
        loss = m.LossSummary.model_validate(self._loss(row))
        stats = m.RunStats.model_validate(self._stats(row))
        terminal_seq = row["terminal_seq"]
        return m.RunSnapshot(
            run_id=row["run_id"],
            request_id=row["request_id"],
            state=row["state"],
            terminal=terminal_seq is not None,
            descriptor=descriptor,
            coverage=descriptor.coverage,
            cursors=m.CursorState(
                low_seq=str(row["low_seq"]),
                high_seq=str(row["high_seq"]),
                next_after=str(row["high_seq"]),
                terminal_seq=str(terminal_seq) if terminal_seq is not None else None,
            ),
            stats=stats,
            loss=loss,
            result_ready=terminal_seq is not None and row["result_json"] is not None,
            terminal_event_seq=str(terminal_seq) if terminal_seq is not None else None,
            terminal_reason=row["terminal_reason"],
            created_at=row["created_at"],
        )

    def _insert_event_tx(
        self,
        row: sqlite3.Row,
        event: m.AnyEvent,
        *,
        loss: dict[str, Any],
        stats: dict[str, Any],
        outputs: list[dict[str, Any]],
        limits: m.RunLimits,
    ) -> tuple[m.AnyEvent, sqlite3.Row]:
        """Insert one event inside an open transaction and apply lifecycle updates."""
        run_id = row["run_id"]
        seq = int(row["next_seq"]) + 1
        high_before = int(row["high_seq"])
        if high_before != int(row["next_seq"]):
            raise ServiceError(500, "journal_invariant", "run sequence counters diverged")
        updated = event.model_copy(update={"seq": str(seq)})
        payload = updated.model_dump(mode="json")
        encoded = canonical_json_bytes(payload)
        if len(encoded) > limits.max_event_bytes:
            raise ServiceError(507, "event_too_large", f"event is {len(encoded)} bytes; limit is {limits.max_event_bytes}")
        new_bytes = int(row["journal_bytes"]) + len(encoded)
        if new_bytes > self.service_limits.max_run_bytes:
            raise ServiceError(507, "run_byte_limit", "run journal exceeded 16 MiB limit")
        digest = hashlib.sha256(encoded).hexdigest()
        self._conn.execute(
            "INSERT INTO events(run_id, seq, kind, event_json, event_sha256, bytes) VALUES(?, ?, ?, ?, ?, ?)",
            (run_id, seq, updated.kind, encoded.decode("utf-8"), digest, len(encoded)),
        )

        state = row["state"]
        terminal_seq = row["terminal_seq"]
        terminal_reason = row["terminal_reason"]
        terminal_at = row["terminal_at"]
        result_json = row["result_json"]
        outputs_next = list(outputs)
        loss_next = dict(loss)
        stats_next = dict(stats)
        stats_next["total_events_committed"] = int(stats_next.get("total_events_committed", 0)) + 1

        if updated.kind == "token":
            outputs_next.append(
                m.TokenResult(
                    position=updated.payload.position,
                    token_id=updated.payload.token_id,
                    output_index=updated.payload.output_index,
                    event_seq=str(seq),
                ).model_dump(mode="json")
            )
        elif updated.kind == "gap":
            gap_payload: m.GapPayload = updated.payload
            loss_next.setdefault("gaps", []).append(
                m.GapInfo(
                    scope=gap_payload.scope,
                    reason=gap_payload.reason,
                    dropped_count=gap_payload.dropped_count,
                    from_seq=gap_payload.from_seq,
                    to_seq=gap_payload.to_seq,
                    recovery_cursor=gap_payload.recovery_cursor,
                ).model_dump(mode="json")
            )
        elif updated.kind == "state":
            state_payload: m.StatePayload = updated.payload
            if state_payload.terminal or state_payload.state in {
                "succeeded",
                "failed",
                "timed_out",
                "cancelled",
                "interrupted",
            }:
                if terminal_seq is not None:
                    raise ServiceError(409, "run_terminal", "run already has a terminal transition")
                if not state_payload.terminal:
                    raise ServiceError(500, "invalid_terminal_event", "terminal state event must set terminal=true")
                state = state_payload.state
                terminal_seq = seq
                terminal_reason = state_payload.reason or state_payload.state
                terminal_at = _utc_now()
            else:
                # A cancellation request may commit before a queued running event;
                # never regress cancelling back to accepted/running.
                if state == "cancelling" and state_payload.state in ("accepted", "running"):
                    pass
                else:
                    state = state_payload.state

        # Journal retention: keep the newest events, advance low_seq, record loss.
        count = self._conn.execute("SELECT COUNT(*) FROM events WHERE run_id = ?", (run_id,)).fetchone()[0]
        retention_dropped = 0
        low_seq = int(row["low_seq"])
        if count > limits.journal_event_limit:
            remove_count = count - limits.journal_event_limit
            victims = self._conn.execute(
                "SELECT seq, bytes FROM events WHERE run_id = ? AND seq != ? ORDER BY seq ASC LIMIT ?",
                (run_id, seq, remove_count),
            ).fetchall()
            if victims:
                first_victim = int(victims[0]["seq"])
                last_victim = int(victims[-1]["seq"])
                victim_bytes = sum(int(v["bytes"]) for v in victims)
                seqs = [int(v["seq"]) for v in victims]
                self._conn.executemany("DELETE FROM events WHERE run_id = ? AND seq = ?", [(run_id, s) for s in seqs])
                new_bytes = new_bytes - victim_bytes
                retention_dropped = len(victims)
                low_seq = min(int(self._conn.execute("SELECT MIN(seq) FROM events WHERE run_id = ?", (run_id,)).fetchone()[0]), seq)
                stats_next["journal_retention_dropped"] = int(stats_next.get("journal_retention_dropped", 0)) + retention_dropped
                loss_next["journal_retention_dropped"] = int(loss_next.get("journal_retention_dropped", 0)) + retention_dropped
                loss_next.setdefault("gaps", []).append(
                    m.GapInfo(
                        scope="journal",
                        reason="journal_retention",
                        dropped_count=retention_dropped,
                        from_seq=str(first_victim),
                        to_seq=str(last_victim),
                        recovery_cursor=str(low_seq - 1),
                    ).model_dump(mode="json")
                )
        else:
            low_seq = min(low_seq, seq) if int(row["high_seq"]) > 0 else seq

        retained_count = self._conn.execute(
            "SELECT COUNT(*) FROM events WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        stats_next["event_count"] = int(retained_count)
        stats_next["journal_bytes"] = new_bytes
        stats_next["memory_high_water_bytes"] = max(
            int(stats_next.get("memory_high_water_bytes", 0)),
            new_bytes,
        )

        if terminal_seq is not None and result_json is None:
            descriptor = m.RunDescriptor.model_validate(json.loads(row["descriptor_json"]))
            result_model = m.RunResult(
                run_id=run_id,
                request_id=row["request_id"],
                state=state,
                input_ids=list(descriptor.input_ids),
                output_ids=[int(t["token_id"]) for t in outputs_next],
                tokens=[m.TokenResult.model_validate(t) for t in outputs_next],
                terminal_event_seq=str(terminal_seq),
                event_count=seq,
                final_cursor=str(seq),
                coverage=descriptor.coverage,
                loss=m.LossSummary.model_validate(loss_next),
            )
            result_json = canonical_json_dumps(result_model.model_dump(mode="json"))

        self._conn.execute(
            """
            UPDATE runs SET
                state = ?, terminal_at = ?, terminal_seq = ?, terminal_reason = ?,
                next_seq = ?, high_seq = ?, low_seq = ?, journal_bytes = ?,
                outputs_json = ?, loss_json = ?, stats_json = ?, result_json = ?
            WHERE run_id = ?
            """,
            (
                state,
                terminal_at,
                terminal_seq,
                terminal_reason,
                seq,
                seq,
                low_seq,
                new_bytes,
                canonical_json_dumps(outputs_next),
                canonical_json_dumps(loss_next),
                canonical_json_dumps(stats_next),
                result_json,
                run_id,
            ),
        )
        new_row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return updated, new_row

    # ------------------------------------------------------------------
    # Startup recovery and lifecycle entry points
    # ------------------------------------------------------------------
    def recover_interrupted(self) -> list[str]:
        """Mark unfinished runs interrupted without replaying execution."""
        interrupted: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT * FROM runs WHERE terminal_seq IS NULL ORDER BY created_at ASC"
                ).fetchall()
                for row in rows:
                    limits = m.RunLimits.model_validate(json.loads(row["limits_json"]))
                    descriptor = json.loads(row["descriptor_json"])
                    observed_ns = (
                        str(time.monotonic_ns())
                        if descriptor.get("adapter") == "iq_stdio"
                        else str(int(row["high_seq"]) + 1)
                    )
                    event = m.StateEvent(
                        run_id=row["run_id"],
                        request_id=row["request_id"],
                        seq="1",
                        producer="service",
                        producer_seq=str(int(row["high_seq"]) + 1),
                        step=0,
                        phase="terminal",
                        observed_ns=observed_ns,
                        kind="state",
                        payload=m.StatePayload(
                            state="interrupted",
                            previous_state=row["state"],
                            reason="service_restart",
                            terminal=True,
                        ),
                        missing=[],
                    )
                    _, _ = self._insert_event_tx(
                        row,
                        event,
                        loss=self._loss(row),
                        stats=self._stats(row),
                        outputs=json.loads(row["outputs_json"]),
                        limits=limits,
                    )
                    self._conn.execute(
                        "UPDATE chat_bindings SET delivery_status = 'incomplete', delivery_reason = 'service_restart', "
                        "delivery_complete = 0, reply_finished = 1 "
                        "WHERE run_id = ? AND delivery_status IN ('pending', 'streaming')",
                        (row["run_id"],),
                    )
                    interrupted.append(row["run_id"])
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._cond.notify_all()
        return interrupted

    # ------------------------------------------------------------------
    # Q4SM-158 immutable imported evidence artifacts (separate namespace)
    # ------------------------------------------------------------------
    def create_artifact(self, principal: str, prepared: Any) -> m.ArtifactRecord:
        """Atomically store a fully validated import in private journal tables.

        Capacity is enforced before allocating the artifact ID; either all
        parts and metadata become visible together or nothing does.
        """
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM artifacts WHERE principal = ?", (principal,)
                    ).fetchone()[0]
                )
                used = int(
                    self._conn.execute(
                        "SELECT COALESCE(SUM(total_bytes), 0) FROM artifacts WHERE principal = ?",
                        (principal,),
                    ).fetchone()[0]
                )
                max_count = self.service_limits.max_artifacts_per_principal
                max_bytes = self.service_limits.max_artifact_bytes_per_principal
                if count >= max_count or used + int(prepared.total_bytes) > max_bytes:
                    raise ServiceError(
                        409,
                        "artifact_capacity",
                        "imported artifact capacity is full for this principal",
                        details={
                            "artifacts": count,
                            "max_artifacts": max_count,
                            "bytes": used,
                            "max_bytes": max_bytes,
                            "incoming_bytes": int(prepared.total_bytes),
                        },
                    )
                counter = int(
                    self._conn.execute(
                        "SELECT value FROM meta WHERE key = 'next_artifact_counter'"
                    ).fetchone()["value"]
                )
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'next_artifact_counter'",
                    (str(counter + 1),),
                )
                artifact_id = f"art_{counter:016x}"
                created_at = _utc_now()
                record = m.ArtifactRecord(
                    artifact_id=artifact_id,
                    format=prepared.format,
                    manifest_version=prepared.manifest_version,
                    request_id=prepared.request_id,
                    created_at=created_at,
                    original_sha256=prepared.original_sha256,
                    manifest_sha256=prepared.manifest_sha256,
                    total_bytes=str(prepared.total_bytes),
                    source=prepared.source,
                    parts=[part.summary for part in prepared.parts],
                    coverage=prepared.coverage,
                    missing=list(prepared.missing),
                    metadata=prepared.metadata,
                )
                self._conn.execute(
                    "INSERT INTO artifacts(artifact_id, principal, format, created_at, total_bytes, record_json) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (
                        artifact_id,
                        principal,
                        record.format,
                        created_at,
                        int(prepared.total_bytes),
                        canonical_json_dumps(record.model_dump(mode="json")),
                    ),
                )
                for part in prepared.parts:
                    self._conn.execute(
                        "INSERT INTO artifact_parts(artifact_id, role, part_format, length, sha256, content) "
                        "VALUES(?, ?, ?, ?, ?, ?)",
                        (
                            artifact_id,
                            part.role,
                            part.part_format,
                            int(part.length),
                            part.sha256,
                            sqlite3.Binary(part.content),
                        ),
                    )
                self._conn.execute("COMMIT")
                return record
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def list_artifacts(
        self, request: m.ArtifactsListRequest, principal: str
    ) -> m.ArtifactPage:
        with self._lock:
            rows = self._conn.execute(
                "SELECT artifact_id, format, created_at, record_json FROM artifacts "
                "WHERE principal = ? ORDER BY created_at ASC, artifact_id ASC",
                (principal,),
            ).fetchall()
            items: list[m.ArtifactRecord] = []
            for row in rows:
                if request.format is not None and row["format"] != request.format:
                    continue
                items.append(m.ArtifactRecord.model_validate(json.loads(row["record_json"])))
            offset = int(request.cursor)
            total = len(items)
            page_items = items[offset : offset + request.limit]
            next_offset = offset + request.limit
            next_cursor = str(next_offset) if next_offset < total else None
            return m.ArtifactPage(items=page_items, total=total, next_cursor=next_cursor)

    def read_artifact(
        self, request: m.ArtifactReadRequest, principal: str
    ) -> m.ArtifactReadResponse:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM artifacts WHERE artifact_id = ? AND principal = ?",
                (request.artifact_id, principal),
            ).fetchone()
            if row is None:
                raise ServiceError(
                    404,
                    "artifact_not_found",
                    f"Artifact {request.artifact_id} does not exist",
                )
            record = m.ArtifactRecord.model_validate(json.loads(row["record_json"]))
            if request.length is None:
                return m.ArtifactReadResponse(artifact=record, range=None)
            if request.length > self.service_limits.max_import_range_bytes:
                raise ServiceError(
                    400,
                    "range_too_large",
                    f"artifact range exceeds {self.service_limits.max_import_range_bytes} bytes",
                    details={
                        "length": request.length,
                        "max_import_range_bytes": self.service_limits.max_import_range_bytes,
                    },
                )
            role = request.part or record.parts[0].role
            part = self._conn.execute(
                "SELECT length, sha256, content FROM artifact_parts "
                "WHERE artifact_id = ? AND role = ?",
                (request.artifact_id, role),
            ).fetchone()
            if part is None:
                raise ServiceError(
                    404,
                    "part_not_found",
                    f"Artifact part {role} does not exist",
                    details={"role": role},
                )
            offset = int(request.offset)
            length = int(request.length)
            total = int(part["length"])
            if offset > total or offset + length > total:
                raise ServiceError(
                    400,
                    "range_out_of_bounds",
                    "requested byte range is outside the part",
                    details={
                        "offset": offset,
                        "length": length,
                        "total_bytes": total,
                    },
                )
            content = bytes(part["content"])
            data = content[offset : offset + length]
            if len(data) != length:
                raise ServiceError(500, "artifact_corrupt", "stored artifact range length mismatch")
            byte_range = m.ArtifactByteRange(
                part_role=role,
                offset=str(offset),
                length=str(length),
                total_bytes=str(total),
                original_sha256=record.original_sha256,
                part_sha256=part["sha256"],
                range_sha256=hashlib.sha256(data).hexdigest(),
                data_base64=base64.b64encode(data).decode("ascii"),
            )
            return m.ArtifactReadResponse(artifact=record, range=byte_range)

    def create_run(
        self,
        request: m.RunStartRequest,
        descriptor: m.RunDescriptor,
        body_sha256: str,
        principal: str = "operator",
    ) -> tuple[m.RunRef, bool]:
        """Create a run + accepted event + idempotency row atomically.

        Returns (RunRef, created). Existing same-key same-body returns the
        existing run; same-key changed-body raises idempotency_conflict.
        """
        limits = request.limits
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT body_sha256, run_id FROM idempotency WHERE principal = ? AND operation = 'run_start' AND request_id = ?",
                    (principal, request.request_id),
                ).fetchone()
                if existing is not None:
                    if existing["body_sha256"] != body_sha256:
                        raise ServiceError(
                            409,
                            "idempotency_conflict",
                            "request_id was already used with a different run_start body",
                            request_id=request.request_id,
                            details={"request_id": request.request_id, "run_id": existing["run_id"]},
                        )
                    row = self._run_row(existing["run_id"])
                    ref = m.RunRef(
                        run_id=row["run_id"],
                        request_id=row["request_id"],
                        state=row["state"],
                        body_sha256=row["body_sha256"],
                    )
                    self._conn.execute("COMMIT")
                    return ref, False

                if descriptor.adapter == "iq_stdio":
                    from .adapters.iq_stdio import events as iq_events

                    iq_events.preflight_iq_limits(request, limits, self.service_limits)
                else:
                    fx.preflight_limits(request.request_id, limits, self.service_limits)

                active = self._conn.execute(
                    "SELECT run_id, state, principal FROM runs WHERE terminal_seq IS NULL ORDER BY created_at ASC"
                ).fetchall()
                if len(active) >= self.service_limits.max_active_runs:
                    busy_details: dict[str, Any] = {
                        "max_active_runs": self.service_limits.max_active_runs,
                    }
                    if active and active[0]["principal"] == principal:
                        busy_details["active_run_id"] = active[0]["run_id"]
                    raise ServiceError(
                        409,
                        "busy",
                        "one active run is already owned; zero queue configured",
                        request_id=request.request_id,
                        details=busy_details,
                    )

                # Prune old terminal runs beyond retention window when possible.
                now = time.time()
                retention_s = self.service_limits.terminal_retention_ms / 1000.0
                terminal_rows = self._conn.execute(
                    "SELECT run_id, terminal_at, journal_bytes FROM runs WHERE terminal_seq IS NOT NULL"
                ).fetchall()
                for trow in terminal_rows:
                    if trow["terminal_at"]:
                        try:
                            ts = datetime.fromisoformat(trow["terminal_at"]).timestamp()
                        except ValueError:
                            ts = now
                        if now - ts > retention_s:
                            self._delete_run_tx(trow["run_id"])
                retained_count = self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                total_bytes = self._conn.execute("SELECT COALESCE(SUM(journal_bytes), 0) FROM runs").fetchone()[0]
                if retained_count >= self.service_limits.max_retained_runs:
                    raise ServiceError(
                        429,
                        "capacity_exhausted",
                        "retained run capacity is full (8 runs)",
                        request_id=request.request_id,
                        details={"retained_runs": retained_count, "max_retained_runs": self.service_limits.max_retained_runs},
                    )
                if total_bytes >= self.service_limits.max_total_bytes:
                    raise ServiceError(
                        429,
                        "capacity_exhausted",
                        "total journal byte capacity is full",
                        request_id=request.request_id,
                        details={"total_bytes": total_bytes, "max_total_bytes": self.service_limits.max_total_bytes},
                    )

                counter = int(
                    self._conn.execute("SELECT value FROM meta WHERE key = 'next_run_counter'").fetchone()["value"]
                )
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'next_run_counter'", (str(counter + 1),)
                )
                run_id = f"run_{counter:012x}"
                descriptor_with_id = descriptor.model_copy(
                    update={"run_id": run_id, "start_request_id": request.request_id, "limits": limits}
                )
                created_at = _utc_now()
                deadline_epoch = time.time() + limits.deadline_ms / 1000.0
                stats = _default_stats(limits)
                loss = _default_loss()
                self._conn.execute(
                    """
                    INSERT INTO runs(
                        run_id, request_id, principal, body_sha256, state, descriptor_json, limits_json,
                        created_at, deadline_epoch, terminal_at, terminal_seq, terminal_reason, next_seq, high_seq,
                        low_seq, journal_bytes, outputs_json, loss_json, stats_json, result_json
                    ) VALUES(?, ?, ?, ?, 'accepted', ?, ?, ?, ?, NULL, NULL, NULL, 0, 0, 1, 0, '[]', ?, ?, NULL)
                    """,
                    (
                        run_id,
                        request.request_id,
                        principal,
                        body_sha256,
                        canonical_json_dumps(descriptor_with_id.model_dump(mode="json")),
                        canonical_json_dumps(limits.model_dump(mode="json")),
                        created_at,
                        deadline_epoch,
                        canonical_json_dumps(loss),
                        canonical_json_dumps(stats),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO idempotency(principal, operation, request_id, body_sha256, run_id) VALUES(?, 'run_start', ?, ?, ?)",
                    (principal, request.request_id, body_sha256, run_id),
                )
                row = self._run_row(run_id)
                if descriptor.adapter == "iq_stdio":
                    from .adapters.iq_stdio import events as iq_events

                    accepted = iq_events.accepted_event(run_id, request.request_id, time.monotonic_ns())
                else:
                    accepted = fx.accepted_event(run_id, request.request_id)
                _, new_row = self._insert_event_tx(
                    row,
                    accepted,
                    loss=loss,
                    stats=stats,
                    outputs=[],
                    limits=limits,
                )
                self._conn.execute("COMMIT")
                ref = m.RunRef(
                    run_id=run_id,
                    request_id=request.request_id,
                    state=new_row["state"],
                    body_sha256=body_sha256,
                )
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            self._cond.notify_all()
            return ref, True

    def _delete_run_tx(self, run_id: str) -> None:
        self._conn.execute("DELETE FROM idempotency WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM chat_deltas WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM chat_bindings WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    def create_chat_run(
        self,
        request: m.RunStartRequest,
        descriptor: m.RunDescriptor,
        body_sha256: str,
        *,
        principal: str,
        chat_completion_id: str,
        profile_id: str,
        profile_generation: str,
        profile_sha256: str,
        capture_preset: str,
        model_id: str,
        payload_sha256: str,
        history_digest_sha256: str,
        effective_options: dict[str, Any],
        binding_adapter: str,
    ) -> tuple[m.ChatBinding, m.RunRef, bool]:
        """Atomically create one bound chat run + accepted event + binding."""
        limits = request.limits
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT body_sha256, run_id FROM idempotency WHERE principal = ? AND operation = 'chat_start' AND request_id = ?",
                    (principal, request.request_id),
                ).fetchone()
                if existing is not None:
                    if existing["body_sha256"] != body_sha256:
                        raise ServiceError(
                            409,
                            "idempotency_conflict",
                            "request_id was already used with a different chat_start body",
                            request_id=request.request_id,
                            details={"request_id": request.request_id, "run_id": existing["run_id"]},
                        )
                    row = self._run_row(existing["run_id"], principal)
                    binding = self._chat_binding_model_locked(existing["run_id"])
                    ref = m.RunRef(
                        run_id=row["run_id"],
                        request_id=row["request_id"],
                        state=row["state"],
                        body_sha256=row["body_sha256"],
                    )
                    self._conn.execute("COMMIT")
                    return binding, ref, False

                from .adapters.iq_stdio import events as iq_events

                iq_events.preflight_iq_limits(request, limits, self.service_limits)
                active = self._conn.execute(
                    "SELECT run_id, state, principal FROM runs WHERE terminal_seq IS NULL ORDER BY created_at ASC"
                ).fetchall()
                if len(active) >= self.service_limits.max_active_runs:
                    busy_details: dict[str, Any] = {
                        "max_active_runs": self.service_limits.max_active_runs,
                    }
                    if active and active[0]["principal"] == principal:
                        busy_details["active_run_id"] = active[0]["run_id"]
                    raise ServiceError(
                        409,
                        "busy",
                        "one active run is already owned; zero queue configured",
                        request_id=request.request_id,
                        details=busy_details,
                    )
                now = time.time()
                retention_s = self.service_limits.terminal_retention_ms / 1000.0
                terminal_rows = self._conn.execute(
                    "SELECT run_id, terminal_at, journal_bytes FROM runs WHERE terminal_seq IS NOT NULL"
                ).fetchall()
                for trow in terminal_rows:
                    if trow["terminal_at"]:
                        try:
                            ts = datetime.fromisoformat(trow["terminal_at"]).timestamp()
                        except ValueError:
                            ts = now
                        if now - ts > retention_s:
                            self._delete_run_tx(trow["run_id"])
                retained_count = self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                total_bytes = self._conn.execute("SELECT COALESCE(SUM(journal_bytes), 0) FROM runs").fetchone()[0]
                if retained_count >= self.service_limits.max_retained_runs:
                    raise ServiceError(
                        429,
                        "capacity_exhausted",
                        f"retained run capacity is full ({self.service_limits.max_retained_runs} runs)",
                        request_id=request.request_id,
                        details={"retained_runs": retained_count, "max_retained_runs": self.service_limits.max_retained_runs},
                    )
                if total_bytes >= self.service_limits.max_total_bytes:
                    raise ServiceError(
                        429,
                        "capacity_exhausted",
                        "total journal byte capacity is full",
                        request_id=request.request_id,
                        details={"total_bytes": total_bytes, "max_total_bytes": self.service_limits.max_total_bytes},
                    )
                counter = int(self._conn.execute("SELECT value FROM meta WHERE key = 'next_run_counter'").fetchone()["value"])
                self._conn.execute("UPDATE meta SET value = ? WHERE key = 'next_run_counter'", (str(counter + 1),))
                run_id = f"run_{counter:012x}"
                worker_generation = int(
                    self._conn.execute("SELECT value FROM meta WHERE key = 'next_worker_generation'").fetchone()["value"]
                )
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'next_worker_generation'",
                    (str(worker_generation + 1),),
                )
                descriptor_with_id = descriptor.model_copy(
                    update={"run_id": run_id, "start_request_id": request.request_id, "limits": limits}
                )
                created_at = _utc_now()
                deadline_epoch = time.time() + limits.deadline_ms / 1000.0
                stats = _default_stats(limits)
                loss = _default_loss()
                self._conn.execute(
                    """
                    INSERT INTO runs(
                        run_id, request_id, principal, body_sha256, state, descriptor_json, limits_json,
                        created_at, deadline_epoch, terminal_at, terminal_seq, terminal_reason, next_seq, high_seq,
                        low_seq, journal_bytes, outputs_json, loss_json, stats_json, result_json
                    ) VALUES(?, ?, ?, ?, 'accepted', ?, ?, ?, ?, NULL, NULL, NULL, 0, 0, 1, 0, '[]', ?, ?, NULL)
                    """,
                    (
                        run_id,
                        request.request_id,
                        principal,
                        body_sha256,
                        canonical_json_dumps(descriptor_with_id.model_dump(mode="json")),
                        canonical_json_dumps(limits.model_dump(mode="json")),
                        created_at,
                        deadline_epoch,
                        canonical_json_dumps(loss),
                        canonical_json_dumps(stats),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO idempotency(principal, operation, request_id, body_sha256, run_id) VALUES(?, 'chat_start', ?, ?, ?)",
                    (principal, request.request_id, body_sha256, run_id),
                )
                row = self._run_row(run_id)
                accepted = iq_events.accepted_event(run_id, request.request_id, time.monotonic_ns())
                _, new_row = self._insert_event_tx(
                    row,
                    accepted,
                    loss=loss,
                    stats=stats,
                    outputs=[],
                    limits=limits,
                )
                worker_incarnation = f"fake-iq-cpu-{worker_generation}"
                self._conn.execute(
                    """
                    INSERT INTO chat_bindings(
                        run_id, principal, request_id, chat_completion_id, profile_id, profile_generation,
                        profile_sha256, capture_preset, model_id, payload_sha256, history_digest_sha256,
                        worker_generation, invocation_ordinal, worker_incarnation, effective_options_json,
                        binding_adapter, created_at, delivery_status, delivery_reason, finish_reason,
                        delivery_complete, reply_started, reply_finished, next_delta_seq
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 'pending', NULL, NULL, 0, 0, 0, 0)
                    """,
                    (
                        run_id,
                        principal,
                        request.request_id,
                        chat_completion_id,
                        profile_id,
                        profile_generation,
                        profile_sha256,
                        capture_preset,
                        model_id,
                        payload_sha256,
                        history_digest_sha256,
                        worker_generation,
                        worker_incarnation,
                        canonical_json_dumps(effective_options),
                        binding_adapter,
                        created_at,
                    ),
                )
                binding = self._chat_binding_model_locked(run_id)
                self._conn.execute("COMMIT")
                ref = m.RunRef(
                    run_id=run_id,
                    request_id=request.request_id,
                    state=new_row["state"],
                    body_sha256=body_sha256,
                )
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            self._cond.notify_all()
            return binding, ref, True

    def _chat_binding_row(self, run_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT b.*, r.principal AS run_principal FROM chat_bindings b JOIN runs r ON r.run_id = b.run_id WHERE b.run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ServiceError(404, "run_not_found", f"Run {run_id} does not exist")
        return row

    def _chat_binding_model_locked(self, run_id: str) -> m.ChatBinding:
        row = self._chat_binding_row(run_id)
        return m.ChatBinding(
            run_id=row["run_id"],
            request_id=row["request_id"],
            chat_completion_id=row["chat_completion_id"],
            profile_id=row["profile_id"],
            profile_generation=row["profile_generation"],
            profile_sha256=row["profile_sha256"],
            capture_preset=row["capture_preset"],
            model_id=row["model_id"],
            payload_sha256=row["payload_sha256"],
            history_digest_sha256=row["history_digest_sha256"],
            worker_generation=int(row["worker_generation"]),
            invocation_ordinal=int(row["invocation_ordinal"]),
            worker_incarnation=row["worker_incarnation"],
            effective_options=m.ChatEffectiveOptions.model_validate(json.loads(row["effective_options_json"])),
            binding_adapter=row["binding_adapter"],
            created_at=row["created_at"],
        )

    def get_chat_binding(self, run_id: str, principal: str | None = None) -> m.ChatBinding:
        with self._lock:
            row = self._chat_binding_row(run_id)
            if principal is not None and row["run_principal"] != principal:
                raise ServiceError(404, "run_not_found", f"Run {run_id} does not exist")
            return self._chat_binding_model_locked(run_id)

    def get_chat_binding_principal(self, run_id: str) -> str:
        with self._lock:
            return self._chat_binding_row(run_id)["run_principal"]

    def get_chat_delivery(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._chat_binding_row(run_id)
            return {
                "delivery_status": row["delivery_status"],
                "delivery_reason": row["delivery_reason"],
                "finish_reason": row["finish_reason"],
                "delivery_complete": bool(row["delivery_complete"]),
                "reply_started": bool(row["reply_started"]),
                "reply_finished": bool(row["reply_finished"]),
                "next_delta_seq": int(row["next_delta_seq"]),
            }

    def update_chat_delivery(
        self,
        run_id: str,
        status: str,
        *,
        delivery_reason: str | None = None,
        finish_reason: str | None = None,
        delivery_complete: bool | None = None,
        reply_started: bool | None = None,
        reply_finished: bool | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._chat_binding_row(run_id)
                current = row["delivery_status"]
                if current == "complete" and status != "complete":
                    self._conn.execute("COMMIT")
                    return
                if current in ("failed", "cancelled", "incomplete") and status in ("pending", "streaming", "complete"):
                    self._conn.execute("COMMIT")
                    return
                sets = ["delivery_status = ?"]
                params: list[Any] = [status]
                if delivery_reason is not None:
                    sets.append("delivery_reason = ?")
                    params.append(delivery_reason[:256])
                if finish_reason is not None:
                    sets.append("finish_reason = ?")
                    params.append(finish_reason[:64])
                if delivery_complete is not None:
                    sets.append("delivery_complete = ?")
                    params.append(1 if delivery_complete else 0)
                if reply_started is not None:
                    sets.append("reply_started = ?")
                    params.append(1 if reply_started else 0)
                if reply_finished is not None:
                    sets.append("reply_finished = ?")
                    params.append(1 if reply_finished else 0)
                params.append(run_id)
                self._conn.execute(f"UPDATE chat_bindings SET {', '.join(sets)} WHERE run_id = ?", params)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def complete_chat_delivery(self, run_id: str, finish_reason: str) -> None:
        with self._lock:
            row = self._chat_binding_row(run_id)
            if row["delivery_status"] in ("incomplete", "failed", "cancelled"):
                return
            self.update_chat_delivery(
                run_id,
                "complete",
                finish_reason=finish_reason,
                delivery_complete=True,
                reply_finished=True,
            )
            self._cond.notify_all()

    def append_chat_delta(
        self,
        run_id: str,
        *,
        channel: str,
        text: str,
        token_ids: list[int],
        observed_ns: str | None = None,
        burst_index: int | None = None,
    ) -> m.ChatReplyDelta:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._chat_binding_row(run_id)
                next_seq = int(row["next_delta_seq"]) + 1
                delta = m.ChatReplyDelta(
                    seq=str(next_seq),
                    channel=channel,
                    text=text,
                    token_ids=list(token_ids),
                    observed_ns=observed_ns,
                    burst_index=burst_index,
                )
                encoded = canonical_json_bytes(delta.model_dump(mode="json"))
                self._conn.execute(
                    "INSERT INTO chat_deltas(run_id, seq, delta_json, bytes) VALUES(?, ?, ?, ?)",
                    (run_id, next_seq, encoded.decode("utf-8"), len(encoded)),
                )
                self._conn.execute(
                    "UPDATE chat_bindings SET next_delta_seq = ?, reply_started = 1 WHERE run_id = ?",
                    (next_seq, run_id),
                )
                self._conn.execute("COMMIT")
                return delta
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_chat_deltas(self, run_id: str, *, after: int, limit: int) -> tuple[list[m.ChatReplyDelta], str, int]:
        with self._lock:
            row = self._chat_binding_row(run_id)
            total = int(row["next_delta_seq"])
            rows = self._conn.execute(
                "SELECT seq, delta_json FROM chat_deltas WHERE run_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?",
                (run_id, after, limit),
            ).fetchall()
            deltas = [m.ChatReplyDelta.model_validate(json.loads(r["delta_json"])) for r in rows]
            next_cursor = str(int(rows[-1]["seq"])) if rows else str(after)
            return deltas, next_cursor, total

    def mark_unfinished_chat_delivery_incomplete(self, reason: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE chat_bindings SET delivery_status = 'incomplete', delivery_reason = ?, "
                    "delivery_complete = 0, reply_finished = 1 WHERE delivery_status IN ('pending', 'streaming')",
                    (reason[:256],),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_chat_delivery_incomplete(self, run_id: str, reason: str) -> None:
        """Edge-observed delivery failure may downgrade a previously complete server write."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._chat_binding_row(run_id)
                sets = [
                    "delivery_status = 'incomplete'",
                    "delivery_reason = ?",
                    "delivery_complete = 0",
                    "reply_finished = 1",
                ]
                params: list[Any] = [reason[:256]]
                if row["finish_reason"] is None:
                    result_row = self._run_row(run_id)
                    finish = None
                    if result_row["terminal_seq"] is not None and result_row["state"] == "succeeded":
                        finish = "stop"
                    if finish is not None:
                        sets.append("finish_reason = ?")
                        params.append(finish)
                params.append(run_id)
                self._conn.execute(f"UPDATE chat_bindings SET {', '.join(sets)} WHERE run_id = ?", params)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def chat_delivery_for_snapshot(self, run_id: str) -> dict[str, Any] | None:
        try:
            return self.get_chat_delivery(run_id)
        except ServiceError:
            return None

    def append_event(self, run_id: str, event: m.AnyEvent) -> m.AnyEvent | None:
        """Commit one queued event with cancellation/deadline arbitration under the journal lock.

        Returns the committed (possibly converted) event, or None when the event
        is intentionally dropped because cancellation/deadline already won or the
        run is terminal.  Never publishes tokens after acknowledged cancellation
        or after the absolute deadline, and never commits success after either.
        """
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._run_row(run_id)
                if row["terminal_seq"] is not None:
                    self._conn.execute("ROLLBACK")
                    return None
                state_before = row["state"]
                overdue = time.time() >= float(row["deadline_epoch"])
                is_terminal = event.kind == "state" and (
                    event.payload.terminal
                    or event.payload.state
                    in {"succeeded", "failed", "timed_out", "cancelled", "interrupted"}
                )
                if state_before == "cancelling":
                    if not is_terminal:
                        self._conn.execute("ROLLBACK")
                        return None
                    if event.kind == "state" and event.payload.state in ("succeeded", "timed_out"):
                        event = event.model_copy(
                            update={
                                "payload": m.StatePayload(
                                    state="cancelled",
                                    previous_state="cancelling",
                                    reason="cancelled",
                                    terminal=True,
                                )
                            }
                        )
                elif overdue:
                    if not is_terminal:
                        self._conn.execute("ROLLBACK")
                        return None
                    if event.kind == "state" and event.payload.state == "succeeded":
                        event = event.model_copy(
                            update={
                                "payload": m.StatePayload(
                                    state="timed_out",
                                    previous_state=state_before,
                                    reason="deadline_exceeded",
                                    terminal=True,
                                )
                            }
                        )
                limits = m.RunLimits.model_validate(json.loads(row["limits_json"]))
                updated, _ = self._insert_event_tx(
                    row,
                    event,
                    loss=self._loss(row),
                    stats=self._stats(row),
                    outputs=json.loads(row["outputs_json"]),
                    limits=limits,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._cond.notify_all()
            return updated

    def finalize_unstarted_chat_run(self, run_id: str, *, state: str, reason: str) -> None:
        """Atomically terminalize a reservation that never dispatched a worker."""
        from .adapters.iq_stdio import events as iq_events

        if state not in ("cancelled", "timed_out"):
            raise ServiceError(400, "invalid_request", "unstarted chat run terminal state must be cancelled or timed_out")
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._run_row(run_id)
                if row["terminal_seq"] is not None:
                    self._conn.execute("COMMIT")
                    return
                event = iq_events.terminal_event(
                    run_id,
                    row["request_id"],
                    state=state,
                    reason=reason or ("deadline_exceeded" if state == "timed_out" else "cancelled_before_worker"),
                    previous_state=row["state"],
                    observed_ns=time.monotonic_ns(),
                )
                limits = m.RunLimits.model_validate(json.loads(row["limits_json"]))
                self._insert_event_tx(
                    row,
                    event,
                    loss=self._loss(row),
                    stats=self._stats(row),
                    outputs=json.loads(row["outputs_json"]),
                    limits=limits,
                )
                delivery_status = "cancelled" if state == "cancelled" else "incomplete"
                finish_reason = "cancelled" if state == "cancelled" else "timeout"
                self._conn.execute(
                    "UPDATE chat_bindings SET delivery_status = ?, delivery_reason = ?, finish_reason = ?, "
                    "delivery_complete = 0, reply_finished = 1 WHERE run_id = ? AND delivery_status != 'complete'",
                    (delivery_status, (reason or "")[:256], finish_reason, run_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._cond.notify_all()

    def cancel_unstarted_chat_run(self, run_id: str, reason: str) -> None:
        """Compatibility wrapper for an accepted reservation never launched."""
        self.finalize_unstarted_chat_run(run_id, state="cancelled", reason=reason)

    def cancel_run(
        self,
        request: m.RunCancelRequest,
        principal: str = "operator",
        *,
        expected_binding: dict[str, str] | None = None,
    ) -> tuple[m.RunSnapshot, bool]:
        """Request cancellation. Returns (snapshot, should_signal_worker).

        Optional expected_binding values are checked atomically inside the same
        SQLite transaction before cancellation is recorded, protecting saved UI
        targets against journal replacement/ID reuse.
        """
        body_sha = hashlib.sha256(
            canonical_json_bytes({"run_id": request.run_id, "request_id": request.request_id})
        ).hexdigest()
        with self._lock:
            self._raise_if_quarantined()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT body_sha256, run_id FROM idempotency WHERE principal = ? AND operation = 'run_cancel' AND request_id = ?",
                    (principal, request.request_id),
                ).fetchone()
                if existing is not None and existing["body_sha256"] != body_sha:
                    raise ServiceError(
                        409,
                        "idempotency_conflict",
                        "request_id was already used with a different cancel body",
                        request_id=request.request_id,
                        details={"request_id": request.request_id, "run_id": existing["run_id"]},
                    )
                row = self._run_row(
                    existing["run_id"] if existing is not None else request.run_id,
                    principal,
                )
                if expected_binding:
                    binding_row = self._conn.execute(
                        "SELECT b.*, r.principal AS run_principal FROM chat_bindings b JOIN runs r ON r.run_id = b.run_id WHERE b.run_id = ?",
                        (row["run_id"],),
                    ).fetchone()
                    allowed_keys = {
                        "request_id",
                        "chat_completion_id",
                        "profile_id",
                        "profile_generation",
                        "profile_sha256",
                        "capture_preset",
                        "payload_sha256",
                    }
                    matches = (
                        binding_row is not None
                        and binding_row["run_principal"] == principal
                        and all(
                            key in allowed_keys
                            and isinstance(value, str)
                            and binding_row[key] == value
                            for key, value in expected_binding.items()
                        )
                    )
                    if not matches:
                        raise ServiceError(
                            409,
                            "binding_mismatch",
                            "cancellation target binding no longer matches the expected immutable reply",
                            request_id=request.request_id,
                            details={"reason": "binding_mismatch"},
                        )
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._snapshot_from_row(row), False
                self._conn.execute(
                    "INSERT INTO idempotency(principal, operation, request_id, body_sha256, run_id) VALUES(?, 'run_cancel', ?, ?, ?)",
                    (principal, request.request_id, body_sha, request.run_id),
                )
                if row["terminal_seq"] is not None or row["state"] in ("cancelling", "cancelled"):
                    self._conn.execute("COMMIT")
                    return self._snapshot_from_row(row), False
                descriptor = json.loads(row["descriptor_json"])
                observed_ns = (
                    str(time.monotonic_ns())
                    if descriptor.get("adapter") == "iq_stdio"
                    else str(int(row["high_seq"]) + 1)
                )
                event = m.StateEvent(
                    run_id=row["run_id"],
                    request_id=row["request_id"],
                    seq="1",
                    producer="service",
                    producer_seq=str(int(row["high_seq"]) + 1),
                    step=0,
                    phase="run",
                    observed_ns=observed_ns,
                    kind="state",
                    payload=m.StatePayload(
                        state="cancelling",
                        previous_state=row["state"],
                        reason="cancel_requested",
                        terminal=False,
                    ),
                    missing=[],
                )
                limits = m.RunLimits.model_validate(json.loads(row["limits_json"]))
                _, new_row = self._insert_event_tx(
                    row,
                    event,
                    loss=self._loss(row),
                    stats=self._stats(row),
                    outputs=json.loads(row["outputs_json"]),
                    limits=limits,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._cond.notify_all()
            return self._snapshot_from_row(new_row), True

    def record_runtime_stats(
        self,
        run_id: str,
        *,
        producer_peak: int | None = None,
        producer_dropped: int | None = None,
        optional_detail_dropped: int | None = None,
        control_dropped: int | None = None,
        subscriber_peak: int | None = None,
        subscriber_overflow_disconnect: bool = False,
        subscriber_stall_disconnect: bool = False,
        subscriber_records_dropped: int | None = None,
        memory_high_water_bytes: int | None = None,
    ) -> None:
        """Update queue/subscriber counters without changing event sequence."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._run_row(run_id)
                stats = self._stats(row)
                loss = self._loss(row)
                if producer_peak is not None:
                    stats["peak_producer_queue_depth"] = max(int(stats["peak_producer_queue_depth"]), producer_peak)
                if producer_dropped:
                    stats["producer_queue_dropped"] = int(stats["producer_queue_dropped"]) + producer_dropped
                    loss["producer_queue_dropped"] = int(loss["producer_queue_dropped"]) + producer_dropped
                if optional_detail_dropped:
                    stats["optional_detail_dropped"] = int(stats["optional_detail_dropped"]) + optional_detail_dropped
                    loss["optional_detail_dropped"] = int(loss["optional_detail_dropped"]) + optional_detail_dropped
                if control_dropped:
                    stats["control_dropped"] = int(stats["control_dropped"]) + control_dropped
                    loss["control_dropped"] = int(loss["control_dropped"]) + control_dropped
                if subscriber_peak is not None:
                    stats["peak_subscriber_queue_depth"] = max(int(stats["peak_subscriber_queue_depth"]), subscriber_peak)
                if subscriber_overflow_disconnect:
                    stats["subscriber_overflow_disconnects"] = int(stats["subscriber_overflow_disconnects"]) + 1
                    loss["subscriber_overflow_disconnects"] = int(loss["subscriber_overflow_disconnects"]) + 1
                if subscriber_stall_disconnect:
                    stats["subscriber_stall_disconnects"] = int(stats["subscriber_stall_disconnects"]) + 1
                    loss["subscriber_stall_disconnects"] = int(loss["subscriber_stall_disconnects"]) + 1
                if subscriber_records_dropped:
                    stats["subscriber_records_dropped"] = int(stats["subscriber_records_dropped"]) + subscriber_records_dropped
                    loss["subscriber_records_dropped"] = int(loss["subscriber_records_dropped"]) + subscriber_records_dropped
                if memory_high_water_bytes is not None:
                    stats["memory_high_water_bytes"] = max(int(stats["memory_high_water_bytes"]), memory_high_water_bytes)
                # Refresh stored result loss only if terminal? Keep terminal result immutable.
                self._conn.execute(
                    "UPDATE runs SET stats_json = ?, loss_json = ? WHERE run_id = ?",
                    (canonical_json_dumps(stats), canonical_json_dumps(loss), run_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_gap_summary(self, run_id: str, gap: m.GapInfo) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._run_row(run_id)
                loss = self._loss(row)
                loss.setdefault("gaps", []).append(gap.model_dump(mode="json"))
                self._conn.execute(
                    "UPDATE runs SET loss_json = ? WHERE run_id = ?",
                    (canonical_json_dumps(loss), run_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def get_snapshot(self, run_id: str, principal: str | None = None) -> m.RunSnapshot:
        with self._lock:
            return self._snapshot_from_row(self._run_row(run_id, principal))

    def list_runs(self, request: m.RunsListRequest, principal: str | None = None) -> m.RunPage:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, request_id, principal, state, terminal_seq, created_at, descriptor_json FROM runs ORDER BY created_at ASC, run_id ASC"
            ).fetchall()
            items: list[m.RunSummary] = []
            for row in rows:
                if principal is not None and row["principal"] != principal:
                    continue
                descriptor = json.loads(row["descriptor_json"])
                summary = m.RunSummary(
                    run_id=row["run_id"],
                    request_id=row["request_id"],
                    state=row["state"],
                    terminal=row["terminal_seq"] is not None,
                    source="engine" if descriptor.get("adapter") == "iq_stdio" else "simulated",
                    preset=descriptor.get("fixture_id", "sim_two_token_v1"),
                    created_at=row["created_at"],
                )
                if request.source is not None and summary.source != request.source:
                    continue
                if request.state is not None and summary.state != request.state:
                    continue
                items.append(summary)
            offset = int(request.cursor)
            total = len(items)
            page_items = items[offset : offset + request.limit]
            next_offset = offset + request.limit
            next_cursor = str(next_offset) if next_offset < total else None
            return m.RunPage(items=page_items, total=total, next_cursor=next_cursor)

    def get_run_ref(self, run_id: str, principal: str | None = None) -> m.RunRef:
        with self._lock:
            row = self._run_row(run_id, principal)
            return m.RunRef(
                run_id=row["run_id"],
                request_id=row["request_id"],
                state=row["state"],
                body_sha256=row["body_sha256"],
            )

    def get_deadline_epoch(self, run_id: str, principal: str | None = None) -> float:
        with self._lock:
            return float(self._run_row(run_id, principal)["deadline_epoch"])

    def get_result(self, run_id: str, principal: str | None = None) -> m.ResultResponse:
        with self._lock:
            row = self._run_row(run_id, principal)
            if row["terminal_seq"] is None or row["result_json"] is None:
                return m.NotReadyResult(run_id=run_id, state=row["state"])
            result = m.RunResult.model_validate(json.loads(row["result_json"]))
            return m.ReadyResult(result=result)

    def _cursor_window_locked(self, run_id: str, after: int, principal: str | None = None) -> CursorWindow:
        """Validate low/high-water and read rows under the journal lock.

        Both events_read and live SSE refills call this shared reader so a
        retention eviction between refills can never be skipped silently.
        """
        row = self._run_row(run_id, principal)
        low_seq = int(row["low_seq"])
        high_seq = int(row["high_seq"])
        if after < low_seq - 1:
            recovery = str(max(0, low_seq - 1))
            gaps = self._loss(row).get("gaps", [])
            raise ServiceError(
                410,
                "stale_cursor",
                "cursor precedes retained journal window; recover from recovery_cursor",
                details={
                    "run_id": run_id,
                    "after": str(after),
                    "low_seq": str(low_seq),
                    "high_seq": str(high_seq),
                    "recovery_cursor": recovery,
                    "missing_from": str(after + 1),
                    "missing_to": recovery,
                    "gap_count": len(gaps),
                },
            )
        if after > high_seq:
            raise ServiceError(
                400,
                "invalid_cursor",
                "cursor is ahead of the run high-water mark",
                details={
                    "run_id": run_id,
                    "after": str(after),
                    "high_seq": str(high_seq),
                },
            )
        rows = self._conn.execute(
            "SELECT seq, event_json, bytes FROM events WHERE run_id = ? AND seq > ? ORDER BY seq ASC",
            (run_id, after),
        ).fetchall()
        terminal_seq = row["terminal_seq"]
        return CursorWindow(
            run_id=run_id,
            low_seq=low_seq,
            high_seq=high_seq,
            terminal_seq=int(terminal_seq) if terminal_seq is not None else None,
            loss=self._loss(row),
            rows=[(int(r["seq"]), r["event_json"], int(r["bytes"])) for r in rows],
        )

    def get_cursor_window(self, run_id: str, after: int, principal: str | None = None) -> CursorWindow:
        """Read one atomic cursor window for live SSE refills."""
        with self._lock:
            return self._cursor_window_locked(run_id, after, principal)

    def get_events(self, request: m.EventsReadRequest, principal: str | None = None) -> m.EventPage:
        with self._lock:
            window = self._cursor_window_locked(request.run_id, int(request.after), principal)
            after = int(request.after)
            scanned = after
            items: list[m.AnyEvent] = []
            size = 0
            page_max_events = min(request.limit, self.service_limits.max_page_events)
            for seq, event_json, event_bytes in window.rows:
                event = _ANY_EVENT_ADAPTER.validate_python(json.loads(event_json))
                matches = True
                if request.phase is not None and event.phase != request.phase:
                    matches = False
                if request.position is not None and event.position != request.position:
                    matches = False
                if request.layer is not None and event.layer != request.layer:
                    matches = False
                if request.rank is not None and event.rank != request.rank:
                    matches = False
                if request.kind is not None and event.kind != request.kind:
                    matches = False
                if matches:
                    if len(items) >= page_max_events or (
                        len(items) > 0 and size + event_bytes > self.service_limits.max_page_bytes
                    ):
                        break
                    items.append(event)
                    size += event_bytes
                scanned = seq
            complete = window.terminal_seq is not None and scanned >= window.terminal_seq
            return m.EventPage(
                run_id=request.run_id,
                items=items,
                scanned_through=str(scanned),
                low_seq=str(window.low_seq),
                high_seq=str(window.high_seq),
                dropped=m.LossSummary.model_validate(window.loss),
                complete=complete,
                next_cursor=str(scanned),
            )

    def get_event_rows_after(self, run_id: str, after: int, principal: str | None = None) -> list[tuple[int, str, bytes]]:
        """Compatibility helper; validates the shared cursor window before returning rows."""
        with self._lock:
            return self._cursor_window_locked(run_id, after, principal).rows

    def event_bytes_digest(self, run_id: str) -> str:
        """Digest of all retained event canonical bytes in sequence order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, event_sha256 FROM events WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
            h = hashlib.sha256()
            for r in rows:
                h.update(f"{r['seq']}:{r['event_sha256']}\n".encode("utf-8"))
            return h.hexdigest()

    def wait_for_change(self, timeout: float = 0.05) -> None:
        with self._cond:
            self._cond.wait(timeout=timeout)
