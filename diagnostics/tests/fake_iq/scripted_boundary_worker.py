"""Deterministic scripted CPU child for Q4SM-157 protocol boundary tests only.

Uses the exact byte strings from architecture/reviews/157.md over real OS pipes.
Never loaded by production service; substituted only by a test double at Popen
that first asserts the fixed fake-worker argv.
"""
from __future__ import annotations

import os
import sys
import time

HELLO = b"CAPS delta_prompt\nREADY\n"
REQUEST = b"GEN nospec 1 - 101\n"
REPLY = b"T 201\nDONE 1 1.0 0.0 1.000\n"

CASES = {
    "clean",
    "precommand_full",
    "precommand_partial",
    "suffix_token",
    "suffix_err",
    "suffix_partial",
    "late_token",
    "late_err",
    "late_stderr_4096",
    "late_stderr_4097",
    "done_count2",
    "eof_inside_done",
    "exit7_after_quit",
    "ignore_quit_after_done",
}


def read_line() -> bytes | None:
    raw = sys.stdin.buffer.readline()
    return raw if raw else None


def wait_quit() -> None:
    while True:
        line = read_line()
        if line is None:
            return
        if line.rstrip(b"\r\n") == b"QUIT":
            return


def main() -> int:
    if sys.argv[1:]:
        sys.stderr.write("scripted worker accepts no arguments\n")
        return 2
    case = os.environ.get("Q4SM_SCRIPTED_IQ_CASE", "")
    if case not in CASES:
        sys.stderr.write("unsupported scripted case\n")
        return 2
    if case == "precommand_full":
        os.write(1, HELLO + REPLY)
        wait_quit()
        return 0
    if case == "precommand_partial":
        os.write(1, HELLO + b"T 20")
        wait_quit()
        return 0
    os.write(1, HELLO)
    line = read_line()
    if line != REQUEST:
        sys.stderr.write("scripted worker did not receive expected GEN\n")
        return 3
    if case == "eof_inside_done":
        os.write(1, b"T 201\nDONE 1 1.0")
        os._exit(0)
    if case == "clean":
        os.write(1, REPLY)
        wait_quit()
        return 0
    if case == "suffix_token":
        os.write(1, REPLY + b"T 202\n")
        wait_quit()
        return 0
    if case == "suffix_err":
        os.write(1, REPLY + b"ERR extra\n")
        wait_quit()
        return 0
    if case == "suffix_partial":
        os.write(1, REPLY + b"T 20")
        wait_quit()
        return 0
    if case == "done_count2":
        os.write(1, b"T 201\nDONE 2 1.0 0.0 1.000\n")
        wait_quit()
        return 0
    if case == "ignore_quit_after_done":
        os.write(1, REPLY)
        while True:
            time.sleep(0.05)
    if case in {"late_token", "late_err", "late_stderr_4096", "late_stderr_4097", "exit7_after_quit"}:
        os.write(1, REPLY)
        quit_line = read_line()
        if quit_line is None or quit_line.rstrip(b"\r\n") != b"QUIT":
            sys.stderr.write("scripted worker expected QUIT\n")
            return 4
        if case == "late_token":
            os.write(1, b"T 203\n")
            return 0
        if case == "late_err":
            os.write(1, b"ERR late\n")
            return 0
        if case == "late_stderr_4096":
            os.write(2, b"S" * 4096)
            return 0
        if case == "late_stderr_4097":
            os.write(2, b"S" * 4097)
            return 0
        os._exit(7)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
