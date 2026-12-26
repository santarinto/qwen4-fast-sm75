"""Offline identity/readiness regression suite for pp2_gateway.

Uses synthetic native ELF workers and in-memory HTTP transport only. No sockets,
model shards, GPUs, servers or external services.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pp2_gateway
import s24_api


REVISION = "f0919ace95e399d8c000d66f7e23a218d22020bb"


WORKER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef WHO
#define WHO "?"
#endif

static void read_line_file(const char *path, char *buf, size_t cap) {
    buf[0] = 0;
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (!fgets(buf, cap, f)) { buf[0] = 0; }
    fclose(f);
    char *nl = strchr(buf, '\n');
    if (nl) *nl = 0;
}

static void write_tokens(int n) {
    for (int i = 0; i < n; ++i) {
        if (i) putchar(' ');
        fputs("77", stdout);
    }
    putchar('\n');
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    char mode[4096], logpath[4096];
    read_line_file(argv[2], mode, sizeof(mode));
    read_line_file(argv[3], logpath, sizeof(logpath));
    FILE *lf = logpath ? fopen(logpath, "a") : NULL;
    if (lf) {
        fprintf(lf, "START %d %s\n", (int)getpid(), WHO);
        fflush(lf);
    }
    char line[262144];
    while (fgets(line, sizeof(line), stdin)) {
        if (lf) { fprintf(lf, "REQ %d %s", (int)getpid(), line); fflush(lf); }
        int n = 0;
        if (sscanf(line, "GEN %d", &n) != 1) continue;
        if (mode && strcmp(mode, "eof") == 0) {
            if (lf) fclose(lf);
            return 0;
        }
        if (mode && strcmp(mode, "timeout") == 0) {
            for (;;) sleep(60);
        }
        if (mode && strcmp(mode, "malformed") == 0) {
            fputs("not-a-token\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "leading_zero") == 0) {
            fputs("077 77\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "double_space") == 0) {
            fputs("77  77\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "crlf") == 0) {
            fputs("77 77\r\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "coalesced") == 0) {
            fputs("77\n77\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "partial") == 0) {
            fputs("77", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "fragmented_valid") == 0) {
            fputs("7", stdout);
            fflush(stdout);
            usleep(20000);
            fputs("7 7", stdout);
            fflush(stdout);
            usleep(20000);
            fputs("7\n", stdout);
            fflush(stdout);
            continue;
        }
        if (mode && strcmp(mode, "fragmented_malformed") == 0) {
            fputs("7", stdout);
            fflush(stdout);
            usleep(20000);
            fputs("7\n77\n", stdout);
            fflush(stdout);
            continue;
        }
        write_tokens(n);
        if (mode && strcmp(mode, "idle_tail") == 0) {
            usleep(40000);
            fputs("77 77\n", stdout);
            fflush(stdout);
            if (lf) {
                fprintf(lf, "IDLE_TAIL %d %s\n", (int)getpid(), WHO);
                fflush(lf);
            }
            continue;
        }
        if (mode && strcmp(mode, "idle_silent") == 0) {
            usleep(40000);
            close(1);
            if (lf) {
                fprintf(lf, "IDLE_EOF %d %s\n", (int)getpid(), WHO);
                fflush(lf);
            }
            for (;;) sleep(30);
        }
        if (mode && strcmp(mode, "extra_after") == 0) {
            char trigger[8192];
            snprintf(trigger, sizeof(trigger), "%s.trigger", logpath);
            for (int i = 0; i < 400 && access(trigger, F_OK) != 0; ++i) {
                usleep(5000);
            }
            fputs("77\n", stdout);
            fflush(stdout);
            if (lf) {
                fprintf(lf, "EXTRA %d %s\n", (int)getpid(), WHO);
                fflush(lf);
            }
            continue;
        }
        if (mode && strcmp(mode, "exit_after_reply") == 0) {
            if (lf) {
                fprintf(lf, "EXIT %d %s\n", (int)getpid(), WHO);
                fclose(lf);
            }
            return 0;
        }
    }
    if (lf) {
        fprintf(lf, "EOF %d %s\n", (int)getpid(), WHO);
        fclose(lf);
    }
    return 0;
}
"""


class DummyTokenizer:
    def __init__(self, *args, **kwargs):
        pass

    def convert_tokens_to_ids(self, token):
        return {
            "<|endoftext|>": 154810,
            "<|user|>": 154811,
            "<|observation|>": 154812,
            "<|im_end|>": 154813,
            "<think>": 154814,
            "</think>": 154815,
            "<tool_call>": 154816,
            "</tool_call>": 154817,
        }.get(token, 154818)

    def decode(self, ids, skip_special_tokens=False):
        return "x" * len(ids)

    def encode_user(self, text, reasoning_effort="low"):
        return [11, 12, 13]

    def encode(self, text, add_special_tokens=False):
        return [1]


class _StopGateway(Exception):
    pass


@contextlib.contextmanager
def bounded_watchdog(seconds):
    """External SIGALRM watchdog: fail instead of blocking past the budget."""
    old_handler = signal.getsignal(signal.SIGALRM)

    def alarm(signum, frame):
        raise TimeoutError("external watchdog expired")

    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _request_bytes(method, path, payload=None):
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    body = b""
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body


class _MemoryServer:
    def __init__(self, address, handler_cls, queue, results, bound):
        self.address = address
        self.handler_cls = handler_cls
        self.queue = queue
        self.results = results
        self.timeout = None
        bound.append(address)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def handle_request(self):
        if not self.queue:
            raise _StopGateway()
        item = self.queue.pop(0)
        if callable(item):
            item()
            return
        method, path, payload = item
        handler = self.handler_cls.__new__(self.handler_cls)
        handler.client_address = ("127.0.0.1", 54321)
        handler.rfile = io.BytesIO(_request_bytes(method, path, payload))
        handler.wfile = io.BytesIO()
        handler.connection = None
        handler.server = self
        handler.log_message = lambda *args, **kwargs: None
        handler.handle_one_request()
        raw = handler.wfile.getvalue()
        head, _, body = raw.partition(b"\r\n\r\n")
        status = int(head.split(b" ", 2)[1])
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:
            parsed = None
        self.results.append({
            "method": method,
            "path": path,
            "status": status,
            "body": parsed,
            "headers": head.decode("latin-1"),
        })


class _PollFailureProxy:
    """Delegate Popen behavior while allowing deterministic poll failures."""

    def __init__(self, proc, state):
        self._proc = proc
        self._state = state

    def __getattr__(self, name):
        return getattr(self._proc, name)

    def poll(self):
        if self._state.get("fail_polls", 0) > 0:
            self._state["fail_polls"] -= 1
            raise OSError("synthetic poll failure")
        return self._proc.poll()


class _FakeStream:
    def __init__(self, fd):
        self.fd = fd
        self.closed = False
        self.written = bytearray()

    def fileno(self):
        return self.fd

    def write(self, data):
        self.written.extend(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self.stdin = _FakeStream(101)
        self.stdout = _FakeStream(100)
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15

    def kill(self):
        self.killed = True
        if self.returncode is None:
            self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class PP2GatewayIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._class_tmp = tempfile.TemporaryDirectory()
        cls.class_root = Path(cls._class_tmp.name)
        source = cls.class_root / "worker.c"
        source.write_text(WORKER_C, encoding="utf-8")
        cc = shutil.which("cc")
        if not cc:
            raise unittest.SkipTest("C compiler required for synthetic native ELF tests")
        cls.binaries = {}
        for who in ("A", "B"):
            out = cls.class_root / f"engine_{who}"
            subprocess.run(
                [cc, "-O2", f'-DWHO="{who}"', "-o", str(out), str(source)],
                check=True, capture_output=True, text=True, timeout=60,
            )
            out.chmod(0o755)
            cls.binaries[who] = out
        cls.sha = {
            who: hashlib.sha256(path.read_bytes()).hexdigest()
            for who, path in cls.binaries.items()
        }
        assert cls.sha["A"] != cls.sha["B"]

    @classmethod
    def tearDownClass(cls):
        cls._class_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.engine = self.root / "engine"
        self.engine.write_bytes(self.binaries["A"].read_bytes())
        self.engine.chmod(0o755)
        self.log = self.root / "worker.log"
        self.shards = [self.root / f"shard{i}.gguf" for i in (1, 2, 3)]
        self.shards[1].write_text(str(self.log), encoding="utf-8")
        self.shards[2].write_bytes(b"")
        self.set_mode("ok")

    def set_mode(self, mode):
        self.shards[0].write_text(mode, encoding="utf-8")

    def swap_to_b(self):
        tmp = self.root / "engine.next"
        tmp.write_bytes(self.binaries["B"].read_bytes())
        tmp.chmod(0o755)
        os.replace(tmp, self.engine)

    def restore_a(self):
        tmp = self.root / "engine.next"
        tmp.write_bytes(self.binaries["A"].read_bytes())
        tmp.chmod(0o755)
        os.replace(tmp, self.engine)

    def overwrite_same_inode_with_b(self):
        inode = self.engine.stat().st_ino
        self.engine.write_bytes(self.binaries["B"].read_bytes())
        self.assertEqual(self.engine.stat().st_ino, inode)
        self.assertEqual(stat.S_IMODE(self.engine.stat().st_mode), 0o755)

    def trigger_path(self):
        return Path(str(self.log) + ".trigger")

    def log_lines(self):
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").splitlines()

    def wait_for_log(self, predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            lines = self.log_lines()
            if any(predicate(line) for line in lines):
                return lines
            time.sleep(0.005)
        self.fail(f"timed out waiting for worker log marker: {self.log_lines()}")

    def wait_for_idle_exits(self):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            lines = self.log_lines()
            started = {int(l.split()[1]) for l in lines if l.startswith("START ")}
            exited = {int(l.split()[1]) for l in lines if l.startswith("EXIT ")}
            if started and started <= exited:
                time.sleep(0.03)
                return
            time.sleep(0.005)
        self.fail(f"timed out waiting for idle worker exit: {self.log_lines()}")

    def log_pids(self):
        return [int(line.split()[1]) for line in self.log_lines()
                if line.startswith(("START ", "REQ ", "EXIT ", "EOF "))]

    def unique_pids(self):
        seen = []
        for line in self.log_lines():
            if line.startswith(("START ", "REQ ", "EXIT ", "EOF ")):
                pid = int(line.split()[1])
                if pid not in seen:
                    seen.append(pid)
        return seen

    def assert_reaped(self, pids):
        for pid in pids:
            deadline = time.monotonic() + 2.0
            while Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(Path(f"/proc/{pid}").exists(), f"child {pid} still present")

    def run_gateway(self, requests, *, extra_patches=()):
        queue = list(requests)
        results = []
        bound = []
        before = len(os.listdir("/proc/self/fd"))

        def factory(address, handler_cls):
            return _MemoryServer(address, handler_cls, queue, results, bound)

        stack = contextlib.ExitStack()
        with stack:
            stack.enter_context(patch.object(pp2_gateway, "HTTPServer", factory))
            stack.enter_context(patch.object(s24_api, "S24ChatTokenizer", DummyTokenizer))
            stack.enter_context(patch.object(pp2_gateway.subprocess, "check_output",
                                             return_value=REVISION + "\n"))
            stack.enter_context(patch.object(pp2_gateway.subprocess, "run",
                                             return_value=SimpleNamespace(returncode=0)))
            stack.enter_context(patch.object(
                sys, "argv",
                ["pp2_gateway.py", str(self.engine), *map(str, self.shards),
                 "--port", "18092"],
            ))
            for extra in extra_patches:
                stack.enter_context(extra)
            out = io.StringIO()
            err = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            try:
                pp2_gateway.main()
            except _StopGateway:
                pass
        after = len(os.listdir("/proc/self/fd"))
        self.assertEqual(before, after, "gateway leaked file descriptors")
        return results, bound

    def run_main_error(self, engine, *, extra_patches=(), watchdog_s=None):
        bound = []
        before = len(os.listdir("/proc/self/fd"))

        def factory(address, handler_cls):
            bound.append(address)
            return _MemoryServer(address, handler_cls, [], [], bound)

        class _Raises:
            exception = None

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(pp2_gateway, "HTTPServer", factory))
            stack.enter_context(patch.object(s24_api, "S24ChatTokenizer", DummyTokenizer))
            stack.enter_context(patch.object(pp2_gateway.subprocess, "check_output",
                                             return_value=REVISION + "\n"))
            stack.enter_context(patch.object(pp2_gateway.subprocess, "run",
                                             return_value=SimpleNamespace(returncode=0)))
            stack.enter_context(patch.object(
                sys, "argv",
                ["pp2_gateway.py", str(engine), *map(str, self.shards),
                 "--port", "18092"],
            ))
            for extra in extra_patches:
                stack.enter_context(extra)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            with self.assertRaises(Exception) as caught:
                if watchdog_s is None:
                    pp2_gateway.main()
                else:
                    with bounded_watchdog(watchdog_s):
                        pp2_gateway.main()
            _Raises.exception = caught.exception
        after = len(os.listdir("/proc/self/fd"))
        self.assertEqual(before, after, "startup failure leaked file descriptors")
        return _Raises.exception, bound

    def post_payload(self):
        return {"model": "glm-5.3-flash",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 2, "temperature": 0}

    def test_cold_health_aliases_and_models_never_spawn(self):
        results, bound = self.run_gateway([
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual(bound, [("127.0.0.1", 18092)])
        self.assertEqual([r["status"] for r in results], [200, 200, 200])
        self.assertEqual(self.log_lines(), [])
        for r in results[:2]:
            body = r["body"]
            self.assertFalse(body["loaded"])
            self.assertEqual(body["native_revision"], REVISION)
            self.assertEqual(body["expected_binary_sha256"], self.sha["A"])
            self.assertIsNone(body["running_binary_sha256"])
            self.assertNotIn("binary_sha256", body)
        model = results[2]["body"]["data"][0]
        self.assertEqual(model["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(model["running_binary_sha256"])
        self.assertNotIn("binary_sha256", model)

    def test_first_reply_and_same_child_reuse(self):
        post = self.post_payload()
        results, _ = self.run_gateway([
            ("GET", "/health", None),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200, 200])
        comp = results[1]["body"]
        self.assertEqual(comp["token_ids"], [77, 77])
        self.assertEqual(comp["native_revision"], REVISION)
        self.assertEqual(comp["binary_sha256"], self.sha["A"])
        self.assertEqual(results[4]["body"]["token_ids"], [77, 77])
        self.assertEqual([line.split()[0] for line in self.log_lines()
                          if line.startswith("START ")], ["START"])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 2)
        self.assertEqual(len(self.unique_pids()), 1)
        for r in results[2:4]:
            self.assertTrue(r["body"]["loaded"])
            self.assertEqual(r["body"]["running_binary_sha256"], self.sha["A"])
        model = results[5]["body"]["data"][0]
        self.assertEqual(model["expected_binary_sha256"], self.sha["A"])
        self.assertEqual(model["running_binary_sha256"], self.sha["A"])
        self.assertNotIn("binary_sha256", model)
        self.assert_reaped(self.unique_pids())

    def test_before_launch_swap_is_refused_without_spawn_or_gen(self):
        post = self.post_payload()
        results, _ = self.run_gateway([
            ("GET", "/health", None),
            lambda: self.swap_to_b(),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
            ("POST", "/v1/chat/completions", post),
        ])
        self.assertEqual([r["status"] for r in results], [200, 500, 200, 200, 500])
        self.assertEqual(self.log_lines(), [])
        self.assertFalse(results[2]["body"]["loaded"])
        self.assertIsNone(results[2]["body"]["running_binary_sha256"])
        self.assertEqual(results[2]["body"]["expected_binary_sha256"], self.sha["A"])
        model = results[3]["body"]["data"][0]
        self.assertEqual(model["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(model["running_binary_sha256"])

    def test_before_launch_same_inode_overwrite_is_refused_without_spawn(self):
        post = self.post_payload()
        results, _ = self.run_gateway([
            ("GET", "/health", None),
            lambda: self.overwrite_same_inode_with_b(),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 500, 200, 200, 200])
        self.assertEqual(self.log_lines(), [])
        for r in results[2:4]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[4]["body"]["data"][0]["running_binary_sha256"])

    def _assert_sealed_memfd(self, fd, expected_mode=0o755):
        required = (fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        seals = fcntl.fcntl(fd, fcntl.F_GET_SEALS)
        self.assertEqual(seals & required, required)
        self.assertEqual(stat.S_IMODE(os.fstat(fd).st_mode), expected_mode)
        with self.assertRaises(OSError):
            os.write(fd, b"X")
        with self.assertRaises(OSError):
            os.truncate(fd, 0)

    def test_between_open_and_exec_swap_runs_verified_descriptor(self):
        post = self.post_payload()
        observed = {}
        real_popen = subprocess.Popen
        calls = []

        def swapping_popen(argv, *args, **kwargs):
            calls.append(list(argv))
            fd = kwargs["pass_fds"][0]
            self.assertEqual(argv[0], f"/proc/self/fd/{fd}")
            self._assert_sealed_memfd(fd)
            self.swap_to_b()
            return real_popen(argv, *args, **kwargs)

        def capture_child():
            pids = self.unique_pids()
            self.assertEqual(len(pids), 1)
            pid = pids[0]
            observed["sha"] = hashlib.sha256(
                Path(f"/proc/{pid}/exe").read_bytes()).hexdigest()
            observed["pid"] = pid

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            capture_child,
            ("GET", "/health", None),
        ], extra_patches=[patch.object(pp2_gateway.subprocess, "Popen",
                                      side_effect=swapping_popen)])
        self.assertEqual([r["status"] for r in results], [200, 200])
        self.assertTrue(calls and calls[0][0].startswith("/proc/self/fd/"), calls)
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(observed["sha"], self.sha["A"])
        self.assertTrue(any(line.startswith("START ") and line.endswith(" A")
                            for line in self.log_lines()))
        self.assertTrue(results[1]["body"]["loaded"])
        self.assertEqual(results[1]["body"]["running_binary_sha256"], self.sha["A"])
        self.assert_reaped([observed["pid"]])

    def test_rename_after_hash_on_recovery_runs_only_verified_a(self):
        post = self.post_payload()
        self.set_mode("exit_after_reply")
        real_popen = subprocess.Popen
        calls = []

        def swapping_popen(argv, *args, **kwargs):
            calls.append(list(argv))
            fd = kwargs["pass_fds"][0]
            self.assertEqual(argv[0], f"/proc/self/fd/{fd}")
            self._assert_sealed_memfd(fd)
            self.swap_to_b()
            return real_popen(argv, *args, **kwargs)

        observed = {}
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            self.wait_for_idle_exits,
            ("GET", "/health", None),
            self.restore_a,
            lambda: self.set_mode("ok"),
            ("POST", "/v1/chat/completions", post),
            lambda: observed.setdefault(
                "sha",
                hashlib.sha256(Path(f"/proc/{self.unique_pids()[-1]}/exe")
                               .read_bytes()).hexdigest()),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[patch.object(pp2_gateway.subprocess, "Popen",
                                      side_effect=swapping_popen)])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200])
        self.assertEqual(len(calls), 2)
        self.assertEqual(observed["sha"], self.sha["A"])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(results[2]["body"]["binary_sha256"], self.sha["A"])
        self.assertTrue(results[3]["body"]["loaded"])
        self.assertEqual(results[3]["body"]["running_binary_sha256"], self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 2)
        self.assertTrue(all(l.endswith(" A") for l in starts))
        self.assertFalse(any(l.endswith(" B") for l in self.log_lines()))
        self.assertEqual(len(self.unique_pids()), 2)
        self.assert_reaped(self.unique_pids())

    def test_same_inode_overwrite_after_hash_first_use_runs_only_a(self):
        post = self.post_payload()
        real_popen = subprocess.Popen
        observed = {}

        def overwriting_popen(argv, *args, **kwargs):
            fd = kwargs["pass_fds"][0]
            self.assertEqual(argv[0], f"/proc/self/fd/{fd}")
            self._assert_sealed_memfd(fd)
            self.overwrite_same_inode_with_b()
            proc = real_popen(argv, *args, **kwargs)
            observed["proc"] = proc
            return proc

        def capture_child():
            pids = self.unique_pids()
            self.assertEqual(len(pids), 1)
            observed["sha"] = hashlib.sha256(
                Path(f"/proc/{pids[0]}/exe").read_bytes()).hexdigest()

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            capture_child,
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[patch.object(pp2_gateway.subprocess, "Popen",
                                      side_effect=overwriting_popen)])
        self.assertEqual([r["status"] for r in results], [200, 200, 200])
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(observed["sha"], self.sha["A"])
        self.assertTrue(results[1]["body"]["loaded"])
        self.assertEqual(results[1]["body"]["running_binary_sha256"], self.sha["A"])
        self.assertEqual(results[2]["body"]["data"][0]["expected_binary_sha256"],
                         self.sha["A"])
        self.assertEqual(results[2]["body"]["data"][0]["running_binary_sha256"],
                         self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 1)
        self.assertTrue(starts[0].endswith(" A"))
        self.assertFalse(any(l.endswith(" B") for l in self.log_lines()))
        self.assertEqual(self.engine.read_bytes(), self.binaries["B"].read_bytes())
        self.assert_reaped(self.unique_pids())

    def test_same_inode_overwrite_after_hash_on_recovery_runs_only_a(self):
        post = self.post_payload()
        self.set_mode("exit_after_reply")
        real_popen = subprocess.Popen
        calls = []

        def overwriting_popen(argv, *args, **kwargs):
            call_number = len(calls) + 1
            calls.append(list(argv))
            if call_number == 2:
                fd = kwargs["pass_fds"][0]
                self.assertEqual(argv[0], f"/proc/self/fd/{fd}")
                self._assert_sealed_memfd(fd)
                self.overwrite_same_inode_with_b()
            return real_popen(argv, *args, **kwargs)

        observed = {}
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            self.wait_for_idle_exits,
            ("GET", "/health", None),
            lambda: self.set_mode("ok"),
            ("POST", "/v1/chat/completions", post),
            lambda: observed.setdefault(
                "sha",
                hashlib.sha256(Path(f"/proc/{self.unique_pids()[-1]}/exe")
                               .read_bytes()).hexdigest()),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[patch.object(pp2_gateway.subprocess, "Popen",
                                      side_effect=overwriting_popen)])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200])
        self.assertEqual(len(calls), 2)
        self.assertEqual(observed["sha"], self.sha["A"])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(results[2]["body"]["binary_sha256"], self.sha["A"])
        self.assertTrue(results[3]["body"]["loaded"])
        self.assertEqual(results[3]["body"]["running_binary_sha256"], self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 2)
        self.assertTrue(all(l.endswith(" A") for l in starts))
        self.assertFalse(any(l.endswith(" B") for l in self.log_lines()))
        self.assertEqual(self.engine.read_bytes(), self.binaries["B"].read_bytes())
        self.assert_reaped(self.unique_pids())

    def test_while_a_lives_swap_reuses_verified_original(self):
        post = self.post_payload()
        observed = {}

        def capture_child():
            pid = self.unique_pids()[0]
            observed["sha"] = hashlib.sha256(
                Path(f"/proc/{pid}/exe").read_bytes()).hexdigest()

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            lambda: self.swap_to_b(),
            capture_child,
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200])
        self.assertEqual(observed["sha"], self.sha["A"])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("START ")]), 1)
        self.assertEqual(len(self.unique_pids()), 1)
        self.assertEqual(results[1]["body"]["loaded"], True)
        self.assertEqual(results[1]["body"]["running_binary_sha256"], self.sha["A"])
        model = results[2]["body"]["data"][0]
        self.assertEqual(model["expected_binary_sha256"], self.sha["A"])
        self.assertEqual(model["running_binary_sha256"], self.sha["A"])
        self.assertEqual(results[3]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(results[3]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[4]["body"]["loaded"], True)
        self.assert_reaped(self.unique_pids())

    def test_after_failure_swap_refuses_b_without_duplicate_gen(self):
        post = self.post_payload()
        self.set_mode("malformed")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            lambda: self.swap_to_b(),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 500, 200, 200])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        reqs = [l for l in self.log_lines() if l.startswith("REQ ")]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(reqs), 1)
        self.assertTrue(starts[0].endswith(" A"))
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertFalse(results[3]["body"]["loaded"])
        self.assertIsNone(results[3]["body"]["running_binary_sha256"])
        self.assertIsNone(results[4]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_malformed_output_clears_loaded_and_reaps(self):
        post = self.post_payload()
        self.set_mode("malformed")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_malformed_grammar_variants_are_rejected_and_reaped(self):
        post = self.post_payload()
        for mode in ("leading_zero", "double_space", "crlf"):
            with self.subTest(mode=mode):
                self.log.unlink(missing_ok=True)
                self.set_mode(mode)
                results, _ = self.run_gateway([
                    ("POST", "/v1/chat/completions", post),
                    ("GET", "/health", None),
                    ("GET", "/v1/health", None),
                    ("GET", "/v1/models", None),
                ])
                self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
                self.assertEqual(
                    len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
                for r in results[1:3]:
                    self.assertFalse(r["body"]["loaded"])
                    self.assertIsNone(r["body"]["running_binary_sha256"])
                self.assertIsNone(
                    results[3]["body"]["data"][0]["running_binary_sha256"])
                self.assert_reaped(self.unique_pids())

    def test_coalesced_two_lines_rejected_clears_loaded_and_reaps(self):
        post = self.post_payload()
        self.set_mode("coalesced")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_fragmented_malformed_two_lines_rejected_and_reaps(self):
        post = self.post_payload()
        self.set_mode("fragmented_malformed")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_valid_fragmented_reply_is_accepted_and_reused(self):
        post = self.post_payload()
        self.set_mode("fragmented_valid")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200])
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(results[3]["body"]["token_ids"], [77, 77])
        self.assertTrue(results[1]["body"]["loaded"])
        self.assertEqual(results[1]["body"]["running_binary_sha256"], self.sha["A"])
        self.assertTrue(results[2]["body"]["loaded"])
        self.assertEqual(results[4]["body"]["data"][0]["running_binary_sha256"],
                         self.sha["A"])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("REQ ")]), 2)
        self.assert_reaped(self.unique_pids())

    def test_pending_unsolicited_output_before_next_gen_rejects_without_stale_reuse(self):
        post = self.post_payload()
        self.set_mode("extra_after")

        def trigger_extra():
            self.trigger_path().write_text("go", encoding="utf-8")
            self.wait_for_log(lambda line: line.startswith("EXTRA "))

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            trigger_extra,
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 500, 200, 200, 200])
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertIn("unsolicited worker output", results[1]["body"]["error"]["message"])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("REQ ")]), 1)
        self.assertTrue(any(l.startswith("EXTRA ") for l in self.log_lines()))
        for r in results[2:4]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[4]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_eof_clears_loaded_and_reaps(self):
        post = self.post_payload()
        self.set_mode("eof")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
        self.assert_reaped(self.unique_pids())

    def test_timeout_is_bounded_clears_loaded_and_reaps(self):
        post = self.post_payload()
        self.set_mode("timeout")
        timeouts = []

        def immediate_timeout(rlist, wlist, xlist, timeout=None):
            timeouts.append(timeout)
            # Let the synthetic child read/log the single GEN before timing out.
            if timeout and timeout > 0.1:
                time.sleep(0.05)
            return ([], [], [])

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "RESPONSE_TIMEOUT_S", 0.25, create=True),
            patch.object(pp2_gateway.select, "select", side_effect=immediate_timeout),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        positive = [t for t in timeouts if t > 0]
        self.assertTrue(positive and 0 < positive[0] <= 0.3, timeouts)
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assertEqual(len([l for l in self.log_lines() if l.startswith("REQ ")]), 1)
        self.assert_reaped(self.unique_pids())

    def test_idle_death_detected_and_next_request_recovers(self):
        post = self.post_payload()
        self.set_mode("exit_after_reply")
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            self.wait_for_idle_exits,
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
            ("POST", "/v1/chat/completions", post),
            self.wait_for_idle_exits,
            ("GET", "/health", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200, 200])
        first = results[0]["body"]
        self.assertEqual(first["token_ids"], [77, 77])
        self.assertEqual(first["binary_sha256"], self.sha["A"])
        self.assertEqual(first["native_revision"], REVISION)
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assertEqual(results[3]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[3]["body"]["binary_sha256"], self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(self.unique_pids()), 2)
        self.assertFalse(results[4]["body"]["loaded"])
        self.assert_reaped(self.unique_pids())

    def test_failed_open_and_clean_recovery(self):
        post = self.post_payload()
        results, _ = self.run_gateway([
            ("GET", "/health", None),
            lambda: self.engine.unlink(),
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            self.restore_a,
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
        ])
        self.assertEqual([r["status"] for r in results], [200, 500, 200, 200, 200])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertFalse(results[2]["body"]["loaded"])
        self.assertIsNone(results[2]["body"]["running_binary_sha256"])
        self.assertEqual(results[3]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[3]["body"]["binary_sha256"], self.sha["A"])
        self.assertTrue(results[4]["body"]["loaded"])
        self.assertEqual(results[4]["body"]["running_binary_sha256"], self.sha["A"])
        self.assert_reaped(self.unique_pids())

    def test_unavailable_process_identity_fails_closed_and_reaps(self):
        post = self.post_payload()

        def unavailable(pid):
            raise PermissionError("unavailable process identity")

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[patch.object(pp2_gateway, "hash_process_executable",
                                      side_effect=unavailable, create=True)])
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        self.assertEqual([l for l in self.log_lines() if l.startswith("REQ ")], [])
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_live_hash_mismatch_fails_closed_and_reaps(self):
        post = self.post_payload()
        hash_calls = []

        def mismatched(pid):
            hash_calls.append(pid)
            return self.sha["B"]

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[patch.object(pp2_gateway, "hash_process_executable",
                                      side_effect=mismatched, create=True)])
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        self.assertTrue(hash_calls)
        self.assertEqual([l for l in self.log_lines() if l.startswith("REQ ")], [])
        self.assertIn("live worker executable SHA-256 mismatch",
                      results[0]["body"]["error"]["message"])
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_launcher_transition_retries_known_launcher_then_hashes_live_child(self):
        post = self.post_payload()
        real_identity = pp2_gateway.process_image_identity
        real_hash = pp2_gateway.hash_process_executable
        launcher_identity = real_identity(os.getpid())
        child_observations = []
        observed_identities = []
        hash_calls = []

        def observed_identity(pid):
            if pid == os.getpid():
                return real_identity(pid)
            child_observations.append(pid)
            if len(child_observations) <= 2:
                ident = launcher_identity
            else:
                ident = real_identity(pid)
            observed_identities.append(ident)
            return ident

        def traced_hash(pid):
            digest = real_hash(pid)
            hash_calls.append(digest)
            return digest

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "process_image_identity",
                         side_effect=observed_identity),
            patch.object(pp2_gateway, "hash_process_executable",
                         side_effect=traced_hash),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200])
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertTrue(results[1]["body"]["loaded"])
        self.assertEqual(results[1]["body"]["running_binary_sha256"], self.sha["A"])
        self.assertGreaterEqual(len(child_observations), 3)
        self.assertEqual(observed_identities[:2], [launcher_identity, launcher_identity])
        self.assertTrue(hash_calls)
        self.assertTrue(all(digest == self.sha["A"] for digest in hash_calls))
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("REQ ")]), 1)
        self.assert_reaped(self.unique_pids())

    def test_launcher_transition_expiry_fails_bounded_before_gen_and_reaps(self):
        post = self.post_payload()
        real_identity = pp2_gateway.process_image_identity
        launcher_identity = real_identity(os.getpid())
        child_observations = []
        hash_calls = []

        waited_start = [False]

        def stuck_launcher_identity(pid):
            if pid == os.getpid():
                return real_identity(pid)
            if not waited_start[0]:
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if any(l.startswith("START ") for l in self.log_lines()):
                        break
                    time.sleep(0.002)
                waited_start[0] = True
            child_observations.append(pid)
            return launcher_identity

        def traced_hash(pid):
            hash_calls.append(pid)
            return self.sha["A"]

        started = time.monotonic()
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "LAUNCHER_TRANSITION_WAIT_S", 0.05, create=True),
            patch.object(pp2_gateway, "process_image_identity",
                         side_effect=stuck_launcher_identity),
            patch.object(pp2_gateway, "hash_process_executable",
                         side_effect=traced_hash, create=True),
        ])
        elapsed = time.monotonic() - started
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        self.assertLess(elapsed, 0.5)
        self.assertGreaterEqual(len(child_observations), 2)
        self.assertEqual(hash_calls, [])
        self.assertEqual([l for l in self.log_lines() if l.startswith("REQ ")], [])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_unknown_running_image_rejected_immediately_before_gen(self):
        post = self.post_payload()
        real_identity = pp2_gateway.process_image_identity
        child_observations = []

        def unknown_identity(pid):
            if pid == os.getpid():
                return real_identity(pid)
            # Let the synthetic child actually start before reporting an
            # unknown image; rejection must still happen before any GEN.
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if any(l.startswith("START ") for l in self.log_lines()):
                    break
                time.sleep(0.002)
            child_observations.append(pid)
            return (987654321, 123456789)

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "process_image_identity",
                         side_effect=unknown_identity),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200])
        self.assertEqual(len(child_observations), 1)
        self.assertIn("unexpected running worker executable image",
                      results[0]["body"]["error"]["message"])
        self.assertEqual([l for l in self.log_lines() if l.startswith("REQ ")], [])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertFalse(results[1]["body"]["loaded"])
        self.assertIsNone(results[1]["body"]["running_binary_sha256"])
        self.assertIsNone(results[2]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_launcher_transition_pinned_after_deadline_is_rejected(self):
        launcher = pp2_gateway.NativeElfLauncher.__new__(pp2_gateway.NativeElfLauncher)
        launcher.engine_path = str(self.engine)
        launcher.expected_sha256 = self.sha["A"]
        launcher._pinned_identity = (101, 202)
        launcher._owned_pid = 4242
        launcher._transition_complete = False
        launcher._transition_deadline = 10.0
        launcher._launcher_identity = (303, 404)
        proc = Mock()
        proc.pid = 4242
        proc.poll.return_value = None
        identities = [(303, 404), (101, 202)]
        monotonic_values = [9.9, 10.1]
        with patch.object(pp2_gateway, "process_image_identity",
                          side_effect=lambda pid: identities.pop(0)), \
                patch.object(pp2_gateway.time, "monotonic",
                             side_effect=lambda: monotonic_values.pop(0)), \
                patch.object(pp2_gateway.time, "sleep", return_value=None), \
                patch.object(pp2_gateway, "hash_process_executable") as hashed:
            with self.assertRaisesRegex(RuntimeError, "transition expired"):
                launcher.verify(proc)
            hashed.assert_not_called()

    def test_post_startup_launcher_image_rejected_without_transition_wait(self):
        post = self.post_payload()
        real_identity = pp2_gateway.process_image_identity
        launcher_identity = real_identity(os.getpid())
        phase = {"corrupt": False}
        corrupt_observations = []

        def observed_identity(pid):
            if pid == os.getpid():
                return real_identity(pid)
            if phase["corrupt"]:
                corrupt_observations.append(pid)
                return launcher_identity
            return real_identity(pid)

        def corrupt_phase():
            phase["corrupt"] = True

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            corrupt_phase,
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "process_image_identity",
                         side_effect=observed_identity),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        self.assertEqual(len(corrupt_observations), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("REQ ")]), 1)
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_permission_and_size_checks_on_spawn_fail_closed_and_recover(self):
        post = self.post_payload()
        self.set_mode("exit_after_reply")
        original_max = pp2_gateway.MAX_EXECUTABLE_BYTES
        attempts = {"chmod_fail": 0, "limit_fail": 0}

        def chmod_no_exec():
            self.engine.chmod(0o644)

        def restore_exec():
            self.engine.chmod(0o755)

        def shrink_limit():
            attempts["limit_fail"] = original_max
            pp2_gateway.MAX_EXECUTABLE_BYTES = len(self.binaries["A"].read_bytes()) - 1

        def restore_limit():
            pp2_gateway.MAX_EXECUTABLE_BYTES = attempts["limit_fail"]

        try:
            results, _ = self.run_gateway([
                ("POST", "/v1/chat/completions", post),
                self.wait_for_idle_exits,
                ("GET", "/health", None),
                chmod_no_exec,
                ("POST", "/v1/chat/completions", post),
                ("GET", "/health", None),
                restore_exec,
                ("POST", "/v1/chat/completions", post),
                self.wait_for_idle_exits,
                shrink_limit,
                ("POST", "/v1/chat/completions", post),
                ("GET", "/health", None),
                restore_limit,
                ("POST", "/v1/chat/completions", post),
                self.wait_for_idle_exits,
                ("GET", "/health", None),
            ])
        finally:
            pp2_gateway.MAX_EXECUTABLE_BYTES = original_max
        statuses = [r["status"] for r in results]
        self.assertEqual(statuses, [200, 200, 500, 200, 200, 500, 200, 200, 200])
        self.assertIn("execute permission", results[2]["body"]["error"]["message"])
        self.assertIn("size out of bounds", results[5]["body"]["error"]["message"])
        for index in (1, 3, 6, 8):
            self.assertFalse(results[index]["body"]["loaded"])
            self.assertIsNone(results[index]["body"]["running_binary_sha256"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        reqs = [l for l in self.log_lines() if l.startswith("REQ ")]
        self.assertEqual(len(starts), 3)
        self.assertTrue(all(l.endswith(" A") for l in starts))
        self.assertFalse(any(l.endswith(" B") for l in self.log_lines()))
        self.assertEqual(len(reqs), 3)
        self.assert_reaped(self.unique_pids())

    def test_unsupported_sealed_image_policy_fails_closed_before_launch(self):
        post = self.post_payload()
        with patch.object(pp2_gateway.os, "MFD_ALLOW_SEALING", 0):
            results, _ = self.run_gateway([
                ("POST", "/v1/chat/completions", post),
                ("GET", "/health", None),
                ("GET", "/v1/health", None),
                ("GET", "/v1/models", None),
            ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
        self.assertIn("sealed executable image unsupported",
                      results[0]["body"]["error"]["message"])
        self.assertEqual(self.log_lines(), [])
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])

    def test_short_read_and_growth_rejected_during_identity_and_copy(self):
        original = self.binaries["A"].read_bytes()
        real_pread = os.pread

        def reset_engine():
            self.engine.write_bytes(original)
            self.engine.chmod(0o755)

        def short_race(fn):
            calls = []

            def short_pread(fd, count, offset):
                if not calls:
                    calls.append(True)
                    with open(self.engine, "wb"):
                        pass
                return real_pread(fd, count, offset)

            with patch.object(pp2_gateway.os, "pread", side_effect=short_pread):
                with self.assertRaisesRegex(RuntimeError, "short read"):
                    fn()
            self.assertTrue(calls)

        def growth_race(fn):
            calls = []

            def grow_pread(fd, count, offset):
                chunk = real_pread(fd, count, offset)
                if not calls:
                    calls.append(True)
                    with open(self.engine, "ab") as stream:
                        stream.write(b"EXTRA")
                return chunk

            with patch.object(pp2_gateway.os, "pread", side_effect=grow_pread):
                with self.assertRaisesRegex(RuntimeError, "grew (while reading|during copy)"):
                    fn()
            self.assertTrue(calls)

        for name, fn in (
            ("expected_short", lambda: pp2_gateway.expected_executable_sha256(self.engine)),
            ("sealed_short", lambda: pp2_gateway._sealed_executable_image(
                self.engine, self.sha["A"])),
        ):
            with self.subTest(name=name):
                reset_engine()
                before = len(os.listdir("/proc/self/fd"))
                short_race(fn)
                self.assertEqual(before, len(os.listdir("/proc/self/fd")))
        for name, fn in (
            ("expected_growth", lambda: pp2_gateway.expected_executable_sha256(self.engine)),
            ("sealed_growth", lambda: pp2_gateway._sealed_executable_image(
                self.engine, self.sha["A"])),
        ):
            with self.subTest(name=name):
                reset_engine()
                before = len(os.listdir("/proc/self/fd"))
                growth_race(fn)
                self.assertEqual(before, len(os.listdir("/proc/self/fd")))
        reset_engine()

    def _fake_unreapable_proc(self):
        proc = Mock()
        proc.stdin = None
        proc.stdout = None
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("synthetic", 0.1)
        return proc

    def test_failed_reap_retains_handle_quarantines_and_prevents_launch(self):
        proc = self._fake_unreapable_proc()
        launcher = Mock()
        launcher.verify.side_effect = RuntimeError("identity unavailable")
        worker = pp2_gateway.PP2Worker(
            self.engine, self.shards,
            expected_sha256=self.sha["A"], launcher=launcher,
        )
        worker.proc = proc
        worker._generation = 1
        worker._verified_sha256 = self.sha["A"]
        worker._child_verified = True
        with patch.object(pp2_gateway, "TERMINATE_WAIT_S", 0), \
                patch.object(pp2_gateway, "CLOSE_WAIT_S", 0):
            with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
                worker._ensure_child()
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)
            self.assertGreaterEqual(proc.terminate.call_count, 1)
            self.assertGreaterEqual(proc.kill.call_count, 1)
            self.assertGreaterEqual(proc.wait.call_count, 1)
            self.assertEqual(launcher.launch.call_count, 0)
            self.assertEqual(worker.health_status(),
                             {"loaded": False, "running_binary_sha256": None})
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                list(worker.stream_tokens([1], 1, []))
            self.assertEqual(launcher.launch.call_count, 0)
            with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
                worker.close()
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)

    def test_launch_verification_failure_reap_timeout_quarantines_zero_relaunch(self):
        proc = self._fake_unreapable_proc()
        launcher = Mock()
        launcher.launch.return_value = (proc, self.sha["A"])
        launcher.verify.side_effect = RuntimeError("verification failed")
        worker = pp2_gateway.PP2Worker(
            self.engine, self.shards,
            expected_sha256=self.sha["A"], launcher=launcher,
        )
        with patch.object(pp2_gateway, "TERMINATE_WAIT_S", 0), \
                patch.object(pp2_gateway, "CLOSE_WAIT_S", 0):
            with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
                list(worker.stream_tokens([1], 1, []))
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)
            self.assertEqual(launcher.launch.call_count, 1)
            self.assertEqual(launcher.verify.call_count, 1)
            self.assertEqual(worker.health_status(),
                             {"loaded": False, "running_binary_sha256": None})
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                list(worker.stream_tokens([1], 1, []))
            self.assertEqual(launcher.launch.call_count, 1)
            with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
                worker.close()
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)

    def test_fifo_without_writer_fails_bounded_at_startup_before_server(self):
        self.engine.unlink()
        os.mkfifo(self.engine)
        started = time.monotonic()
        exc, bound = self.run_main_error(self.engine, watchdog_s=0.5)
        elapsed = time.monotonic() - started
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("not a regular file", str(exc))
        self.assertNotIn("watchdog", str(exc))
        self.assertLess(elapsed, 0.3)
        self.assertEqual(bound, [])
        self.assertEqual(self.log_lines(), [])

    def test_direct_worker_fifo_construction_is_bounded(self):
        self.engine.unlink()
        os.mkfifo(self.engine)
        started = time.monotonic()
        with bounded_watchdog(0.5):
            with self.assertRaisesRegex(RuntimeError, "not a regular file"):
                pp2_gateway.PP2Worker(self.engine, self.shards)
        self.assertLess(time.monotonic() - started, 0.3)
        self.assertEqual(self.log_lines(), [])

    def test_fifo_without_writer_on_spawn_fails_bounded_and_recovers(self):
        post = self.post_payload()
        old_handler = signal.getsignal(signal.SIGALRM)

        def alarm(signum, frame):
            raise TimeoutError("external watchdog expired")

        def make_fifo():
            self.engine.unlink()
            os.mkfifo(self.engine)

        def arm_watchdog():
            signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)

        def disarm_watchdog():
            signal.setitimer(signal.ITIMER_REAL, 0)

        signal.signal(signal.SIGALRM, alarm)
        try:
            results, _ = self.run_gateway([
                ("GET", "/health", None),
                make_fifo,
                arm_watchdog,
                ("POST", "/v1/chat/completions", post),
                disarm_watchdog,
                ("GET", "/health", None),
                ("GET", "/v1/health", None),
                self.restore_a,
                ("POST", "/v1/chat/completions", post),
                ("GET", "/health", None),
            ])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        self.assertEqual([r["status"] for r in results], [200, 500, 200, 200, 200, 200])
        self.assertIn("not a regular file", results[1]["body"]["error"]["message"])
        self.assertNotIn("watchdog", results[1]["body"]["error"]["message"])
        for r in results[2:4]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
        self.assertEqual(results[4]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[4]["body"]["binary_sha256"], self.sha["A"])
        self.assertTrue(results[5]["body"]["loaded"])
        self.assertEqual(results[5]["body"]["running_binary_sha256"], self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 1)
        self.assertTrue(starts[0].endswith(" A"))
        self.assert_reaped(self.unique_pids())

    def test_startup_rejects_nonexecutable_short_oversized_and_nonelf(self):
        self.engine.chmod(0o644)
        exc, bound = self.run_main_error(self.engine)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("execute permission", str(exc))
        self.assertEqual(bound, [])
        self.engine.chmod(0o755)
        self.engine.write_bytes(b"\x7fEL")
        exc, bound = self.run_main_error(self.engine)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("size out of bounds", str(exc))
        self.assertEqual(bound, [])
        self.engine.write_bytes(self.binaries["A"].read_bytes())
        self.engine.chmod(0o755)
        with patch.object(pp2_gateway, "MAX_EXECUTABLE_BYTES",
                          len(self.binaries["A"].read_bytes()) - 1):
            exc, bound = self.run_main_error(self.engine)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("size out of bounds", str(exc))
        self.assertEqual(bound, [])
        script = self.root / "script-engine"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
        exc, bound = self.run_main_error(script)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("native ELF", str(exc))
        self.assertEqual(bound, [])
        self.assertEqual(self.log_lines(), [])

    def test_shutdown_reaps_child_and_does_not_leak_descriptors(self):
        post = self.post_payload()
        before = len(os.listdir("/proc/self/fd"))
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
        ])
        after = len(os.listdir("/proc/self/fd"))
        self.assertEqual([r["status"] for r in results], [200, 200])
        self.assertTrue(results[1]["body"]["loaded"])
        self.assertEqual(before, after)
        self.assertTrue(any(l.startswith("EOF ") and l.endswith(" A")
                            for l in self.log_lines()))
        self.assert_reaped(self.unique_pids())

    def test_worker_close_clears_loaded_state(self):
        worker = pp2_gateway.PP2Worker(
            self.engine, self.shards,
            expected_sha256=self.sha["A"], native_revision=REVISION,
        )
        try:
            self.assertEqual(list(worker.stream_tokens([11, 12, 13], 2, [])),
                             [("tokens", [77, 77]),
                              ("done", {"completion_tokens": 2})])
            self.assertTrue(worker.health_status()["loaded"])
            self.assertEqual(worker.health_status()["running_binary_sha256"],
                             self.sha["A"])
            worker.close()
            self.assertFalse(worker.health_status()["loaded"])
            self.assertIsNone(worker.health_status()["running_binary_sha256"])
        finally:
            worker.close()
        self.assert_reaped(self.unique_pids())

    def test_main_rejects_non_elf_engine_without_entering_server(self):
        script = self.root / "script-engine"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
        exc, bound = self.run_main_error(script)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("native ELF", str(exc))
        self.assertEqual(bound, [])

    def _assert_idle_get_routes_invalidated(self, first_path, mode, marker, *, poll_failure=False):
        post = self.post_payload()
        self.log.unlink(missing_ok=True)
        self.set_mode(mode)
        other_paths = [p for p in ("/health", "/v1/health", "/v1/models") if p != first_path]
        state = {"fail_polls": 0}
        extra_patches = [patch.object(pp2_gateway, "CLOSE_WAIT_S", 0.1)]
        if poll_failure:
            real_popen = subprocess.Popen

            def wrapping_popen(argv, *args, **kwargs):
                return _PollFailureProxy(real_popen(argv, *args, **kwargs), state)

            extra_patches.append(patch.object(pp2_gateway.subprocess, "Popen",
                                               side_effect=wrapping_popen))
            wait_action = lambda: state.update(fail_polls=1)
        else:
            wait_action = lambda: self.wait_for_log(
                lambda line: line.startswith(marker))
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            wait_action,
            ("GET", first_path, None),
            ("GET", other_paths[0], None),
            ("GET", other_paths[1], None),
        ], extra_patches=extra_patches)
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200])
        first = results[0]["body"]
        self.assertEqual(first["token_ids"], [77, 77])
        self.assertEqual(first["binary_sha256"], self.sha["A"])
        self.assertEqual(first["native_revision"], REVISION)
        for r in results[1:]:
            if r["path"] == "/v1/models":
                model = r["body"]["data"][0]
                self.assertFalse(model["loaded"])
                self.assertIsNone(model["running_binary_sha256"])
                self.assertEqual(model["expected_binary_sha256"], self.sha["A"])
            else:
                self.assertFalse(r["body"]["loaded"])
                self.assertIsNone(r["body"]["running_binary_sha256"])
                self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        reqs = [l for l in self.log_lines() if l.startswith("REQ ")]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(reqs), 1)
        self.assert_reaped(self.unique_pids())

    def test_idle_tail_or_eof_invalidated_by_each_get_route_as_first_observer(self):
        for mode, marker in (("idle_tail", "IDLE_TAIL "), ("idle_silent", "IDLE_EOF ")):
            for first_path in ("/health", "/v1/health", "/v1/models"):
                with self.subTest(mode=mode, first_path=first_path):
                    self._assert_idle_get_routes_invalidated(
                        first_path, mode, marker)

    def test_idle_poll_failure_invalidated_by_each_get_route_as_first_observer(self):
        for first_path in ("/health", "/v1/health", "/v1/models"):
            with self.subTest(first_path=first_path):
                self._assert_idle_get_routes_invalidated(
                    first_path, "ok", "", poll_failure=True)

    def test_idle_pending_output_reap_failure_quarantines_and_reports_false(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.stdin = None
        proc.stdout = None
        proc.wait.side_effect = subprocess.TimeoutExpired("synthetic", 0.1)
        launcher = Mock()
        launcher.launch.side_effect = RuntimeError("GET must not spawn")
        launcher.verify.return_value = self.sha["A"]
        worker = pp2_gateway.PP2Worker(
            self.engine, self.shards,
            expected_sha256=self.sha["A"], launcher=launcher,
        )
        worker.proc = proc
        worker._generation = 1
        worker._verified_sha256 = self.sha["A"]
        worker._child_verified = True
        worker._loaded_generation = 1
        with patch.object(pp2_gateway, "_pending_output", return_value=b""), \
                patch.object(pp2_gateway, "_reap_process", return_value=False):
            self.assertEqual(worker.health_status(),
                             {"loaded": False, "running_binary_sha256": None})
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)
            self.assertEqual(launcher.launch.call_count, 0)
            self.assertEqual(worker.health_status(),
                             {"loaded": False, "running_binary_sha256": None})
            self.assertEqual(launcher.launch.call_count, 0)
            with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
                worker.close()
            self.assertIs(worker.proc, proc)
            self.assertTrue(worker._quarantined)

    def test_launcher_first_pinned_observation_enforces_deadline_including_equality(self):
        for now in (10.0, 10.1):
            with self.subTest(now=now):
                launcher = pp2_gateway.NativeElfLauncher.__new__(
                    pp2_gateway.NativeElfLauncher)
                launcher.engine_path = str(self.engine)
                launcher.expected_sha256 = self.sha["A"]
                launcher._pinned_identity = (101, 202)
                launcher._owned_pid = 4242
                launcher._transition_complete = False
                launcher._transition_deadline = 10.0
                launcher._launcher_identity = (303, 404)
                proc = Mock()
                proc.pid = 4242
                proc.poll.return_value = None
                with patch.object(pp2_gateway, "process_image_identity",
                                  return_value=(101, 202)), \
                        patch.object(pp2_gateway.time, "monotonic",
                                     return_value=now), \
                        patch.object(pp2_gateway, "hash_process_executable") as hashed:
                    with self.assertRaisesRegex(RuntimeError, "transition expired"):
                        launcher.verify(proc)
                    hashed.assert_not_called()
                    self.assertFalse(launcher._transition_complete)

    def test_launcher_first_pinned_observation_after_expired_budget_zero_gen(self):
        post = self.post_payload()
        real_identity = pp2_gateway.process_image_identity

        def wait_for_started_child(pid):
            if pid != os.getpid():
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if any(l.startswith("START ") for l in self.log_lines()):
                        break
                    time.sleep(0.002)
            return real_identity(pid)

        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "LAUNCHER_TRANSITION_WAIT_S", 0.0, create=True),
            patch.object(pp2_gateway, "process_image_identity",
                         side_effect=wait_for_started_child),
        ])
        self.assertEqual([r["status"] for r in results], [500, 200, 200, 200])
        self.assertIn("transition expired",
                      results[0]["body"]["error"]["message"])
        self.assertEqual([l for l in self.log_lines() if l.startswith("REQ ")], [])
        starts = [l for l in self.log_lines() if l.startswith("START ")]
        self.assertEqual(len(starts), 1)
        self.assertTrue(starts[0].endswith(" A"))
        for r in results[1:3]:
            self.assertFalse(r["body"]["loaded"])
            self.assertIsNone(r["body"]["running_binary_sha256"])
            self.assertEqual(r["body"]["expected_binary_sha256"], self.sha["A"])
        self.assertIsNone(results[3]["body"]["data"][0]["running_binary_sha256"])
        self.assert_reaped(self.unique_pids())

    def test_verified_reuse_remains_valid_past_old_launch_deadline(self):
        post = self.post_payload()
        clock = {"now": 100.0}
        results, _ = self.run_gateway([
            ("POST", "/v1/chat/completions", post),
            lambda: clock.update(now=200.0),
            ("GET", "/health", None),
            ("GET", "/v1/health", None),
            ("GET", "/v1/models", None),
        ], extra_patches=[
            patch.object(pp2_gateway, "LAUNCHER_TRANSITION_WAIT_S", 5.0, create=True),
            patch.object(pp2_gateway.time, "monotonic",
                         side_effect=lambda: clock["now"]),
        ])
        self.assertEqual([r["status"] for r in results], [200, 200, 200, 200])
        self.assertEqual(results[0]["body"]["token_ids"], [77, 77])
        self.assertEqual(results[0]["body"]["binary_sha256"], self.sha["A"])
        for r in results[1:3]:
            self.assertTrue(r["body"]["loaded"])
            self.assertEqual(r["body"]["running_binary_sha256"], self.sha["A"])
        model = results[3]["body"]["data"][0]
        self.assertTrue(model["loaded"])
        self.assertEqual(model["running_binary_sha256"], self.sha["A"])
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("START ")]), 1)
        self.assertEqual(len([l for l in self.log_lines()
                              if l.startswith("REQ ")]), 1)
        self.assert_reaped(self.unique_pids())

    def _assert_late_response_rejected(self, chunks, *, advance_select_at=None,
                                        advance_read_at=None, expected_reads=None):
        clock = {"now": 100.0}
        proc = _FakeProc()
        launcher = Mock()
        launcher.launch.return_value = (proc, self.sha["A"])
        launcher.verify.return_value = self.sha["A"]
        worker = pp2_gateway.PP2Worker(
            self.engine, self.shards,
            expected_sha256=self.sha["A"], launcher=launcher,
            native_revision=REVISION,
        )
        remaining = list(chunks)
        reads = []
        positive_selects = []

        def fake_select(rlist, wlist, xlist, timeout=None):
            if timeout and timeout > 0:
                positive_selects.append(timeout)
                if (advance_select_at is not None and
                        len(positive_selects) == advance_select_at):
                    clock["now"] = 110.0
                return (list(rlist), [], [])
            return ([], [], [])

        def fake_read(fd, count):
            index = len(reads)
            reads.append((fd, count))
            if advance_read_at is not None and index == advance_read_at:
                clock["now"] = 110.0
            if not remaining:
                return b""
            return remaining.pop(0)

        with patch.object(pp2_gateway, "RESPONSE_TIMEOUT_S", 10.0, create=True), \
                patch.object(pp2_gateway.select, "select", side_effect=fake_select), \
                patch.object(pp2_gateway.os, "read", side_effect=fake_read), \
                patch.object(pp2_gateway.time, "monotonic",
                             side_effect=lambda: clock["now"]):
            with self.assertRaisesRegex(RuntimeError, "S24 worker response timeout"):
                list(worker.stream_tokens([11, 12, 13], 2, []))
        self.assertEqual(worker.last_tokens, [])
        self.assertIsNone(worker.last_completion)
        self.assertEqual(worker.health_status(),
                         {"loaded": False, "running_binary_sha256": None})
        self.assertIsNone(worker.proc)
        self.assertFalse(worker._quarantined)
        self.assertEqual(launcher.launch.call_count, 1)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(positive_selects)
        if expected_reads is not None:
            self.assertEqual(len(reads), expected_reads)

    def test_response_deadline_whole_after_select_rejected_deterministically(self):
        self._assert_late_response_rejected(
            [b"77 77\n"], advance_select_at=1)

    def test_response_deadline_whole_after_final_read_rejected_deterministically(self):
        self._assert_late_response_rejected(
            [b"77 77\n"], advance_read_at=0, expected_reads=1)

    def test_response_deadline_fragmented_after_final_read_rejected_deterministically(self):
        self._assert_late_response_rejected(
            [b"7", b"7 7", b"7\n"], advance_read_at=2, expected_reads=3)


if __name__ == "__main__":
    unittest.main()
