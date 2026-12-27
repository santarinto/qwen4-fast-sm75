"""Private owned child transport for the pinned IQ stdio protocol.

Spawns only the fixed offline CPU fake worker profile with real binary pipes.
No caller executable, argv, path, shell or shared PID attach is accepted.
"""
from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .profile import FAKE_WORKER_ARGV, FAKE_WORKER_MODULE, IqStdioProfile, validate_iq_profile
from .protocol import (
    MAX_LINE_BYTES,
    MAX_STDERR_BYTES,
    MAX_STDOUT_BYTES,
    IqProtocolError,
    LineAssembler,
    ProtocolMessage,
    parse_protocol_line,
    safe_excerpt,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


class IqFailure(Exception):
    """Bounded child/protocol failure mapped to a stable terminal reason."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class IqCancelled(Exception):
    pass


class IqStopped(Exception):
    pass


class IqTimeout(Exception):
    pass


@dataclass(frozen=True)
class IqRunObservation:
    pid: int
    exit_code: int | None
    reaped: bool
    capabilities: tuple[str, ...]
    stderr_bytes: int
    stderr_overflow: bool
    cleanup_actions: tuple[str, ...]
    cancel_signal_sent: bool


class IqStdioTransport:
    def __init__(
        self,
        profile: IqStdioProfile,
        runtime_dir: Path,
        *,
        max_stderr_bytes: int = MAX_STDERR_BYTES,
        max_line_bytes: int = MAX_LINE_BYTES,
        max_stdout_bytes: int = MAX_STDOUT_BYTES,
    ):
        self.profile = profile
        self.runtime_dir = Path(runtime_dir)
        self.max_stderr_bytes = int(max_stderr_bytes)
        self.max_line_bytes = int(max_line_bytes)
        self.max_stdout_bytes = int(max_stdout_bytes)
        self.proc: subprocess.Popen[bytes] | None = None
        self.pid: int | None = None
        self.capabilities: tuple[str, ...] = ()
        self._stdout_fd: int | None = None
        self._stderr_fd: int | None = None
        self._stdin_fd: int | None = None
        self._assembler = LineAssembler(self.max_line_bytes, self.max_stdout_bytes)
        self._pending_lines: list[str] = []
        self._eof = False
        self._exit_code: int | None = None
        self._reaped = False
        self._stderr_bytes = 0
        self._stderr_stored = bytearray()
        self._stderr_overflow = threading.Event()
        self._stderr_error: str | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_thread_alive = False
        self._stderr_lock = threading.Lock()
        self.sent_lines: list[str] = []
        self.received_lines: list[str] = []
        self.cleanup_actions: list[str] = []
        self.cancel_signal_sent = False
        self._cancel_signals = 0

    def start(self) -> None:
        # Fail closed before any spawn call: default/real/fabricated profiles land here.
        validate_iq_profile(self.profile)
        if (
            self.profile.transport_kind != "offline_fake_cpu"
            or self.profile.fixed_module != FAKE_WORKER_MODULE
            or self.profile.fixed_argv != FAKE_WORKER_ARGV
        ):
            raise IqFailure("engine_start_denied", "only the fixed offline fake IQ profile may spawn")
        self.runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        barrier_file = self.runtime_dir / "iq-test-barrier"
        gen_ack_file = self.runtime_dir / "iq-gen-acked"
        try:
            gen_ack_file.unlink(missing_ok=True)
        except OSError:
            pass
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "Q4SM_FAKE_IQ_MODE": self.profile.test_mode or "normal",
            "Q4SM_FAKE_IQ_BARRIER_FILE": str(barrier_file),
            "Q4SM_FAKE_IQ_GEN_ACK_FILE": str(gen_ack_file),
        }
        try:
            proc = subprocess.Popen(
                [sys.executable, *self.profile.fixed_argv],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                cwd=str(_REPO_ROOT),
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            raise IqFailure("engine_spawn_failed", f"fixed fake IQ child failed to start: {type(exc).__name__}") from exc
        self.proc = proc
        self.pid = proc.pid
        if proc.stdin is None or proc.stdout is None or proc.stderr is None:
            raise IqFailure("engine_spawn_failed", "child pipes were not created")
        self._stdin_fd = proc.stdin.fileno()
        self._stdout_fd = proc.stdout.fileno()
        self._stderr_fd = proc.stderr.fileno()
        os.set_blocking(self._stdout_fd, False)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"diag-iq-stderr-{proc.pid}",
            daemon=True,
        )
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self._stderr_fd is not None
        fd = self._stderr_fd
        try:
            while True:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_bytes += len(chunk)
                    remaining = self.max_stderr_bytes - len(self._stderr_stored)
                    if remaining > 0:
                        self._stderr_stored.extend(chunk[:remaining])
                    if self._stderr_bytes > self.max_stderr_bytes:
                        self._stderr_overflow.set()
        except Exception as exc:
            self._stderr_error = type(exc).__name__

    def _record_received(self, line: str) -> None:
        if len(self.received_lines) < 256:
            self.received_lines.append(line[: self.max_line_bytes])

    def _record_sent(self, line: str) -> None:
        if len(self.sent_lines) < 32:
            self.sent_lines.append(line[: self.max_line_bytes])

    def _check_stderr(self) -> None:
        if self._stderr_overflow.is_set():
            raise IqFailure(
                "engine_stderr_pressure",
                f"child stderr exceeded bounded cap of {self.max_stderr_bytes} bytes",
                details={"stderr_bytes": self._stderr_bytes, "max_stderr_bytes": self.max_stderr_bytes},
            )

    def _next_line(
        self,
        deadline_monotonic: float,
        cancel_event: threading.Event,
        stop_event: threading.Event,
        *,
        check_cancel: bool = True,
    ) -> str:
        while not self._pending_lines:
            if check_cancel and cancel_event.is_set():
                raise IqCancelled()
            if stop_event.is_set():
                raise IqStopped()
            self._check_stderr()
            if self._eof:
                try:
                    self._assembler.finish()
                except IqProtocolError as exc:
                    raise IqFailure(
                        exc.code,
                        f"{exc.message}: {exc.excerpt or ''}"[:512],
                    ) from exc
                raise IqFailure("engine_crash", self._crash_message())
            now = time.monotonic()
            if now >= deadline_monotonic:
                raise IqTimeout()
            wait = max(0.0, min(0.05, deadline_monotonic - now))
            assert self._stdout_fd is not None
            try:
                ready, _, _ = select.select([self._stdout_fd], [], [], wait)
            except (OSError, ValueError) as exc:
                raise IqFailure("engine_crash", f"child stdout pipe unavailable: {type(exc).__name__}") from exc
            if not ready:
                if self.proc is not None and self.proc.poll() is not None:
                    self._exit_code = self.proc.returncode
                    # Drain any bytes still buffered in the pipe before treating as EOF.
                    self._read_available()
                continue
            self._read_available()
        line = self._pending_lines.pop(0)
        self._record_received(line)
        return line

    def _read_available(self) -> None:
        if self._stdout_fd is None:
            return
        while True:
            try:
                chunk = os.read(self._stdout_fd, 4096)
            except BlockingIOError:
                return
            except OSError:
                self._eof = True
                return
            if not chunk:
                self._eof = True
                return
            try:
                lines = self._assembler.feed(chunk)
            except IqProtocolError as exc:
                raise IqFailure(
                    exc.code,
                    f"{exc.message}: {exc.excerpt or ''}"[:512],
                ) from exc
            self._pending_lines.extend(lines)
            if len(chunk) < 4096:
                return

    def _crash_message(self) -> str:
        if self.proc is not None:
            rc = self.proc.poll()
            if rc is None:
                try:
                    rc = self.proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    rc = None
            if rc is not None:
                self._exit_code = rc
        rc_text = "unknown" if self._exit_code is None else str(self._exit_code)
        return f"child stdout closed before DONE/ERR (rc={rc_text})"

    def next_message(
        self,
        deadline_monotonic: float,
        cancel_event: threading.Event,
        stop_event: threading.Event,
        *,
        check_cancel: bool = True,
    ) -> ProtocolMessage:
        line = self._next_line(deadline_monotonic, cancel_event, stop_event, check_cancel=check_cancel)
        try:
            return parse_protocol_line(line)
        except IqProtocolError as exc:
            raise IqFailure(
                exc.code,
                f"{exc.message}: {exc.excerpt or ''}"[:512],
                details={"line_excerpt": exc.excerpt or ""},
            ) from exc

    def send_line(self, line: str) -> None:
        if not isinstance(line, str) or "\n" in line or "\r" in line or not line.isascii():
            raise IqFailure("engine_protocol_error", "refusing non-ASCII or multiline child command")
        if self.proc is None or self._stdin_fd is None or self.proc.poll() is not None:
            raise IqFailure("engine_crash", "child stdin pipe is closed")
        data = (line + "\n").encode("ascii")
        try:
            view = memoryview(data)
            while view:
                written = os.write(self._stdin_fd, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
        except OSError as exc:
            raise IqFailure("engine_crash", f"child stdin write failed: {type(exc).__name__}") from exc
        self._record_sent(line)

    def buffered_stdout_summary(self) -> dict[str, Any]:
        """Inspect already-buffered stdout without consuming protocol lines.

        Pulls any bytes already available on the nonblocking pipe first, so a
        child that coalesced extra/partial output with READY is caught before GEN.
        """
        if self._stdout_fd is not None and not self._eof:
            self._read_available()
        return {
            "has_buffered": bool(self._pending_lines) or self._assembler.partial_bytes > 0,
            "pending_line_count": len(self._pending_lines),
            "pending_lines": list(self._pending_lines[:4]),
            "partial_bytes": self._assembler.partial_bytes,
            "partial_excerpt": self._assembler.partial_excerpt(),
            "stdout_eof": self._eof,
        }

    def _send_quit_and_close_stdin(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None and self._stdin_fd is not None:
            try:
                os.write(self._stdin_fd, b"QUIT\n")
                self._record_sent("QUIT")
                self.cleanup_actions.append("sent_quit")
            except OSError:
                pass
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
                self.cleanup_actions.append("closed_stdin")
            except Exception:
                pass
        self._stdin_fd = None

    def begin_quit(self) -> None:
        """Send bounded QUIT and close stdin before draining stdout to EOF."""
        self._send_quit_and_close_stdin()

    def drain_to_eof(
        self,
        deadline_monotonic: float,
        cancel_event: threading.Event,
        stop_event: threading.Event,
        *,
        check_cancel: bool = True,
    ) -> list[str]:
        """Drain stdout through EOF, finalize line framing and return leftover lines.

        Used only for provisional DONE success: QUIT must already have been sent
        so a cooperative persistent worker exits instead of deadlocking.
        """
        while not self._eof:
            if check_cancel and cancel_event.is_set():
                raise IqCancelled()
            if stop_event.is_set():
                raise IqStopped()
            now = time.monotonic()
            if now >= deadline_monotonic:
                raise IqTimeout()
            wait = max(0.0, min(0.05, deadline_monotonic - now))
            assert self._stdout_fd is not None
            try:
                ready, _, _ = select.select([self._stdout_fd], [], [], wait)
            except (OSError, ValueError) as exc:
                raise IqFailure("engine_crash", f"child stdout pipe unavailable: {type(exc).__name__}") from exc
            if ready:
                self._read_available()
            elif self.proc is not None and self.proc.poll() is not None:
                self._exit_code = self.proc.returncode
                self._read_available()
        try:
            self._assembler.finish()
        except IqProtocolError as exc:
            raise IqFailure(
                exc.code,
                f"{exc.message}: {exc.excerpt or ''}"[:512],
                details={"line_excerpt": exc.excerpt or ""},
            ) from exc
        lines = list(self._pending_lines)
        self._pending_lines.clear()
        for line in lines:
            self._record_received(line)
        return lines

    def request_protocol_cancel(self) -> bool:
        """Signal SIGUSR1 only for our owned child and only if CAPS advertised it."""
        proc = self.proc
        if (
            proc is None
            or proc.poll() is not None
            or "cancel_sigusr1" not in self.capabilities
            or not hasattr(signal, "SIGUSR1")
        ):
            return False
        try:
            proc.send_signal(signal.SIGUSR1)
        except (OSError, ProcessLookupError):
            return False
        self.cancel_signal_sent = True
        self._cancel_signals += 1
        if self._cancel_signals == 1:
            self.cleanup_actions.append("sent_sigusr1_owned_child")
        return True

    def _wait_exit(self, timeout: float) -> int | None:
        if self.proc is None:
            return self._exit_code
        if self.proc.poll() is not None:
            self._exit_code = self.proc.returncode
            return self._exit_code
        try:
            rc = self.proc.wait(timeout=max(0.0, timeout))
            self._exit_code = rc
            return rc
        except subprocess.TimeoutExpired:
            return None

    def _signal_group(self, sig: int, label: str) -> None:
        if self.proc is None:
            return
        pid = self.proc.pid
        if pid <= 0:
            return
        try:
            os.killpg(pid, sig)
            self.cleanup_actions.append(label)
        except ProcessLookupError:
            pass
        except OSError:
            pass

    def stop_and_reap(self, grace_s: float, *, send_quit: bool = True) -> dict[str, Any]:
        """Bounded shutdown and reaping of only our owned child process group."""
        proc = self.proc
        if proc is None:
            return self.cleanup_summary()
        grace = max(0.0, float(grace_s))
        if send_quit:
            self._send_quit_and_close_stdin()
        else:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                    self.cleanup_actions.append("closed_stdin")
                except Exception:
                    pass
            self._stdin_fd = None
        # Give a cooperative child a short bounded grace to exit on QUIT.
        quit_budget = min(0.25, grace) if grace > 0 else 0.0
        rc = self._wait_exit(quit_budget)
        if rc is None:
            self._signal_group(signal.SIGTERM, "sent_sigterm_owned_pgrp")
            term_budget = min(0.2, grace) if grace > 0 else 0.0
            rc = self._wait_exit(term_budget)
        if rc is None:
            self._signal_group(signal.SIGKILL, "sent_sigkill_owned_pgrp")
            rc = self._wait_exit(0.5)
        if rc is not None:
            self._reaped = True
            self.cleanup_actions.append(f"reaped_rc={rc}")
        else:
            self._reaped = proc.poll() is not None
            if self._reaped:
                self._exit_code = proc.returncode
        # Concurrent stderr drain should reach EOF now; join it boundedly.
        thread = self._stderr_thread
        if thread is not None:
            thread.join(timeout=0.3)
            self._stderr_thread_alive = thread.is_alive()
            if thread.is_alive():
                self.cleanup_actions.append("stderr_thread_alive")
            else:
                self.cleanup_actions.append("stderr_thread_joined")
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._stdout_fd = None
        self._stderr_fd = None
        return self.cleanup_summary()

    def cleanup_summary(self) -> dict[str, Any]:
        with self._stderr_lock:
            stderr_bytes = self._stderr_bytes
            excerpt = safe_excerpt(bytes(self._stderr_stored), limit=160)
            overflow = self._stderr_overflow.is_set() or stderr_bytes > self.max_stderr_bytes
        return {
            "pid": self.pid,
            "exit_code": self._exit_code if self._exit_code is not None else (self.proc.poll() if self.proc else None),
            "reaped": self._reaped or bool(self.proc is not None and self.proc.poll() is not None),
            "capabilities": list(self.capabilities),
            "stderr_bytes": stderr_bytes,
            "stderr_excerpt": excerpt,
            "stderr_overflow": overflow,
            "stderr_thread_alive": self._stderr_thread_alive,
            "stderr_error": self._stderr_error,
            "cleanup_actions": list(self.cleanup_actions),
            "cancel_signal_sent": self.cancel_signal_sent,
            "command_argv": list(self.profile.fixed_argv),
            "profile_id": self.profile.profile_id,
            "profile_sha256": self.profile.profile_sha256,
        }

    def transcript(self) -> dict[str, Any]:
        summary = self.cleanup_summary()
        return {
            **summary,
            "protocol_source": self.profile.protocol_source,
            "fixed_worker_module": self.profile.fixed_module,
            "sent_lines": list(self.sent_lines),
            "received_lines": list(self.received_lines),
            "stdout_eof": self._eof,
        }
