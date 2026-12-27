"""Fixed CPU fake child speaking the pinned IQ stdio protocol over real pipes.

Never loads a model, touches a GPU, opens a network connection, reads files or
executes a command from client input.  Test mode is a fixed allowlisted value
provided by the service test launcher through a sanitized environment.
"""
from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

MODES = {
    "normal",
    "barrier",
    "barrier_pre",
    "grouped",
    "split",
    "ready_stall",
    "err",
    "crash",
    "malformed",
    "count_mismatch",
    "stderr_pressure",
    "drain_stall",
    "no_cancel",
}

MODE = os.environ.get("Q4SM_FAKE_IQ_MODE", "normal")
BARRIER_FILE = Path(os.environ.get("Q4SM_FAKE_IQ_BARRIER_FILE", "/nonexistent/iq-test-barrier"))
GEN_ACK_FILE = os.environ.get("Q4SM_FAKE_IQ_GEN_ACK_FILE", "")
CANCEL = False


def _on_usr1(_signum: int, _frame: object) -> None:
    global CANCEL
    CANCEL = True


def _unexpected_usr1(_signum: int, _frame: object) -> None:
    sys.stderr.write("SIGUSR1_UNEXPECTED_BY_FAKE_CAPS\n")
    sys.stderr.flush()
    os._exit(99)


def out(data: bytes) -> None:
    try:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        os._exit(0)


def err(data: bytes) -> None:
    try:
        sys.stderr.buffer.write(data)
        sys.stderr.buffer.flush()
    except BrokenPipeError:
        os._exit(0)


def parse_gen(line: str) -> tuple[int, list[int]] | None:
    parts = line.split(" ")
    if len(parts) != 5 or parts[0] != "GEN" or parts[1] != "nospec" or parts[3] != "-":
        return None
    if not parts[2].isdigit() or not (1 <= int(parts[2]) <= 8):
        return None
    try:
        ids = [int(item) for item in parts[4].split(",")]
    except ValueError:
        return None
    if not (1 <= len(ids) <= 16):
        return None
    if any(value < 0 or value > 1_000_000_000 for value in ids):
        return None
    return int(parts[2]), ids


def ack_gen_consumed() -> None:
    """Test-only deterministic acknowledgment after consuming GEN, before first T."""
    if not GEN_ACK_FILE:
        return
    try:
        Path(GEN_ACK_FILE).write_text("gen-acked\n", encoding="utf-8")
    except OSError:
        pass


def wait_barrier_or_cancel() -> bool:
    while not BARRIER_FILE.exists() and not CANCEL:
        time.sleep(0.01)
    return CANCEL


def emit_tokens_separate(count: int, *, start_index: int = 0) -> int:
    ended = start_index
    for index in range(start_index, count):
        out(f"T {201 + index}\n".encode("ascii"))
        ended = index + 1
    return ended


def emit_tokens_grouped(count: int) -> None:
    if count <= 0:
        return
    ids = ",".join(str(201 + index) for index in range(count))
    out(f"T {ids}\n".encode("ascii"))


def read_stdin_line() -> str | None:
    raw = sys.stdin.buffer.readline()
    if not raw:
        return None
    return raw.decode("utf-8", "replace").rstrip("\r\n")


def main() -> int:
    global CANCEL
    if MODE not in MODES:
        sys.stderr.write(f"unsupported Q4SM_FAKE_IQ_MODE ({MODE})\n")
        sys.stderr.flush()
        return 2
    if len(sys.argv) != 1:
        sys.stderr.write("fixed fake IQ worker accepts no arguments\n")
        sys.stderr.flush()
        return 2
    cancel_supported = MODE != "no_cancel"
    if MODE == "no_cancel":
        signal.signal(signal.SIGUSR1, _unexpected_usr1)
    else:
        signal.signal(signal.SIGUSR1, _on_usr1)

    if MODE == "ready_stall":
        out(b"CAPS cancel_sigusr1 delta_prompt\n")
        while True:
            time.sleep(0.05)

    if MODE == "stderr_pressure":
        out(b"CAPS cancel_sigusr1 delta_prompt\n")
        chunk = (b"fake stderr pressure " * 13) + b"\n"
        for _ in range(80):
            err(chunk)
        out(b"READY\n")
    elif MODE == "split":
        out(b"CA")
        time.sleep(0.01)
        out(b"PS cancel_sigusr1 delta_prompt\nREA")
        time.sleep(0.01)
        out(b"DY\n")
    else:
        caps = "CAPS cancel_sigusr1 delta_prompt" if cancel_supported else "CAPS delta_prompt"
        out((caps + "\n").encode("ascii"))
        out(b"READY\n")

    while True:
        line = read_stdin_line()
        if line is None:
            return 0
        if line == "":
            continue
        if line == "QUIT":
            return 0
        if MODE in ("drain_stall", "no_cancel"):
            parsed = parse_gen(line)
            if parsed is None:
                out(b"ERR bad_request\n")
                continue
            ack_gen_consumed()
            out(b"T 201\n")
            while True:
                time.sleep(0.02)
        parsed = parse_gen(line)
        if parsed is None:
            out(b"ERR bad_request\n")
            continue
        count, _input_ids = parsed
        ack_gen_consumed()
        if MODE == "err":
            out(b"ERR injected_failure\n")
            continue
        if MODE == "malformed":
            out(b"T 201,not-an-id\n")
            continue
        if MODE == "count_mismatch":
            out(b"T 201\n")
            out(b"DONE 2 1.0 2.0 1.000\n")
            continue
        if MODE == "crash":
            out(b"T 201\n")
            sys.stdout.buffer.flush()
            os._exit(7)
        if MODE == "grouped":
            emit_tokens_grouped(count)
            out(f"DONE {count} 1.0 2.0 1.000\n".encode("ascii"))
            continue
        if MODE == "split":
            ids = [201 + index for index in range(count)]
            if len(ids) == 1:
                out(b"T ")
                time.sleep(0.01)
                out(f"{ids[0]}\n".encode("ascii"))
            else:
                out(b"T ")
                time.sleep(0.01)
                out(f"{ids[0]}".encode("ascii"))
                time.sleep(0.01)
                out(("," + ",".join(str(x) for x in ids[1:]) + "\n").encode("ascii"))
            out(b"DO")
            time.sleep(0.01)
            out(f"NE {count} 1.0 2.0 1.000\n".encode("ascii"))
            continue
        if MODE == "barrier_pre":
            CANCEL = False
            cancelled = wait_barrier_or_cancel()
            if cancelled:
                out(b"DONE 0 1.0 0.0 1.000\n")
                continue
            emit_tokens_separate(count)
            out(f"DONE {count} 1.0 2.0 1.000\n".encode("ascii"))
            continue
        if MODE == "barrier":
            CANCEL = False
            emitted = emit_tokens_separate(1)
            cancelled = wait_barrier_or_cancel()
            if cancelled:
                out(f"DONE {emitted} 1.0 0.0 1.000\n".encode("ascii"))
                continue
            emitted = emit_tokens_separate(count, start_index=emitted)
            out(f"DONE {emitted} 1.0 2.0 1.000\n".encode("ascii"))
            continue
        # normal
        emit_tokens_separate(count)
        out(f"DONE {count} 1.0 2.0 1.000\n".encode("ascii"))


if __name__ == "__main__":
    raise SystemExit(main())
