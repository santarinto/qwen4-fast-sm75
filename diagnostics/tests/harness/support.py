"""Helpers for starting disposable Q4SM-165 fixture servers and browsers."""
from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import httpx

from diagnostics.tests.slice.support import (
    PYTHON,
    REPO_ROOT,
    temp_workdir,
    wait_until,
)

PREVIEW_PORTS = {4317, 4318, 8431}


class RunningFixture:
    def __init__(
        self,
        workdir: Path,
        process: subprocess.Popen[str],
        runtime_dir: Path,
        barrier_file: Path | None,
        chat_barrier_file: Path | None,
        endpoint: dict[str, Any],
        capability: str,
        request_log: Path,
    ):
        self.workdir = workdir
        self.process = process
        self.runtime_dir = runtime_dir
        self.barrier_file = barrier_file
        self.chat_barrier_file = chat_barrier_file
        self.endpoint = endpoint
        self.capability = capability
        self.request_log = request_log
        self.base_url = endpoint["base_url"]
        self.lab_url = endpoint["lab_url"]
        self.port = endpoint["port"]
        self.origin = f"http://127.0.0.1:{self.port}"

    def headers(self, **extra: str) -> dict[str, str]:
        return {"X-Q4SM-Diag-Capability": self.capability, **extra}

    @property
    def iq_barrier_file(self) -> Path:
        return self.runtime_dir / "iq-test-barrier"


def read_request_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@contextlib.contextmanager
def start_fixture(
    workdir: Path,
    *,
    barrier_file: Path | None = None,
    chat_barrier_file: Path | None = None,
    request_log: Path | None = None,
    inspector_signal: bool = True,
    missing_inspector_assets: bool = False,
    diagnostics_offline_file: Path | None = None,
    iq_fake_worker: bool = False,
    iq_fake_mode: str = "normal",
    fixture_chat_token: str = "fixture-chat-token",
    lab_dist: Path | None = None,
    inspector_assets_dir: Path | None = None,
    port: int = 0,
) -> Iterator[RunningFixture]:
    runtime = workdir / "runtime"
    barrier = Path(barrier_file) if barrier_file is not None else None
    chat_barrier = Path(chat_barrier_file) if chat_barrier_file is not None else None
    log_path = request_log if request_log is not None else runtime / "requests.jsonl"
    cmd = [
        PYTHON,
        "-B",
        "-m",
        "diagnostics.tests.harness.server",
        "--runtime-dir",
        str(runtime),
        "--port",
        str(port),
        "--request-log",
        str(log_path),
        "--lab-dist",
        str(lab_dist or REPO_ROOT / "web" / "dist"),
        "--inspector-assets-dir",
        str(inspector_assets_dir or REPO_ROOT / "web" / "dist" / "inspector-assets"),
        "--fixture-chat-token",
        fixture_chat_token,
    ]
    if barrier is not None:
        cmd += ["--test-barrier-file", str(barrier)]
    if chat_barrier is not None:
        cmd += ["--chat-barrier-file", str(chat_barrier)]
    if not inspector_signal:
        cmd.append("--no-inspector-signal")
    if missing_inspector_assets:
        cmd.append("--missing-inspector-assets")
    if diagnostics_offline_file is not None:
        cmd += ["--diagnostics-offline-file", str(diagnostics_offline_file)]
    if iq_fake_worker:
        cmd.append("--test-iq-fake-worker")
    if iq_fake_worker or iq_fake_mode != "normal":
        cmd += ["--test-iq-fake-mode", iq_fake_mode]
    process = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        def endpoint_ready() -> bool:
            ep = runtime / "endpoint.json"
            cap = runtime / "operator-capability"
            if process.poll() is not None:
                raise AssertionError(f"fixture exited early rc={process.returncode}: {process.stderr.read()}")
            return ep.is_file() and cap.is_file()

        wait_until(endpoint_ready, timeout=8.0, label="fixture endpoint")
        endpoint = json.loads((runtime / "endpoint.json").read_text(encoding="utf-8"))
        capability = (runtime / "operator-capability").read_text(encoding="utf-8").strip()
        client = httpx.Client(trust_env=False, follow_redirects=False, timeout=5.0)
        try:
            r = client.get(endpoint["lab_url"].rsplit("/lab", 1)[0] + "/health")
            if r.status_code != 200:
                raise AssertionError(f"fixture health readiness failed: {r.status_code} {r.text}")
        finally:
            client.close()
        yield RunningFixture(
            workdir,
            process,
            runtime,
            barrier,
            chat_barrier,
            endpoint,
            capability,
            log_path,
        )
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()


def free_loopback_port(exclude: set[int]) -> int:
    import socket

    for _ in range(100):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        finally:
            s.close()
        if port not in exclude:
            return port
    raise RuntimeError("could not allocate unused loopback port")


def proc_matches(needle: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if needle in cmd:
            found.append({"pid": int(entry.name), "cmd": cmd})
    return found


def kill_owned(needle: str, timeout: float = 3.0) -> None:
    import os
    import signal

    for item in proc_matches(needle):
        with contextlib.suppress(OSError):
            os.kill(int(item["pid"]), signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not proc_matches(needle):
            return
        time.sleep(0.05)
    for item in proc_matches(needle):
        with contextlib.suppress(OSError):
            os.kill(int(item["pid"]), signal.SIGKILL)


def start_chrome(profile_dir: Path, debug_port: int) -> subprocess.Popen[bytes]:
    import shutil

    chrome_bin = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
    if not chrome_bin:
        raise RuntimeError("google-chrome-stable is required for browser harness tests")
    chrome = subprocess.Popen(
        [
            chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={profile_dir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.8)
    return chrome


def stop_chrome(chrome: subprocess.Popen[bytes], profile_dir: Path) -> dict[str, Any]:
    try:
        chrome.terminate()
        chrome.wait(timeout=4)
    except Exception:
        try:
            chrome.kill()
            chrome.wait(timeout=4)
        except Exception:
            pass
    kill_owned(str(profile_dir))
    leftover = proc_matches(str(profile_dir))
    return {
        "chrome_main_pid": chrome.pid,
        "chrome_exit_code": chrome.returncode,
        "chrome_leftover_processes": leftover,
    }


def node_binary() -> str:
    import shutil

    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("node is required for browser harness tests")
    return node_bin
