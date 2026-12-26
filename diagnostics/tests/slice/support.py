"""Shared helpers for Q4SM-156 offline slice tests (real subprocess clients)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import httpx
from mcp.client.stdio import StdioServerParameters

from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON = sys.executable


def mcp_params(service: RunningService) -> StdioServerParameters:
    return StdioServerParameters(
        command=PYTHON,
        args=["-B", "-m", "diagnostics.mcp_server", "--runtime-dir", str(service.runtime_dir)],
        cwd=str(REPO_ROOT),
    )


def cap_headers(capability: str, **extra: str) -> dict[str, str]:
    return {"X-Q4SM-Diag-Capability": capability, **extra}


@contextlib.contextmanager
def temp_workdir(prefix: str = "q4sm156-") -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        yield Path(td)


class RunningService:
    def __init__(self, workdir: Path, process: subprocess.Popen[str], runtime_dir: Path, barrier_file: Path, endpoint: dict[str, Any], capability: str):
        self.workdir = workdir
        self.process = process
        self.runtime_dir = runtime_dir
        self.barrier_file = barrier_file
        self.endpoint = endpoint
        self.capability = capability
        self.base_url = endpoint["base_url"]
        self.lab_url = endpoint["lab_url"]
        self.port = endpoint["port"]
        self.origin = f"http://127.0.0.1:{self.port}"

    def headers(self, **extra: str) -> dict[str, str]:
        return cap_headers(self.capability, **extra)

    @property
    def iq_barrier_file(self) -> Path:
        return self.runtime_dir / "iq-test-barrier"


def wait_until(predicate: Any, timeout: float = 6.0, interval: float = 0.02, label: str = "condition") -> Any:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"timeout waiting for {label}; last={last!r}")


@contextlib.contextmanager
def start_service(
    workdir: Path,
    *,
    barrier_file: Path | None = None,
    writer_delay_ms: int = 0,
    writer_barrier_file: Path | None = None,
    writer_barrier_after_events: int | None = None,
    writer_fail_after_events: int | None = None,
    iq_fake_worker: bool = False,
    iq_fake_mode: str = "normal",
    lab_dist: Path | None = None,
    runtime_dir: Path | None = None,
    port: int = 0,
) -> Iterator[RunningService]:
    runtime = runtime_dir or (workdir / "runtime")
    barrier = barrier_file or (workdir / "release")
    dist = lab_dist or (REPO_ROOT / "web" / "dist")
    cmd = [
        PYTHON,
        "-B",
        "-m",
        "diagnostics.server",
        "--runtime-dir",
        str(runtime),
        "--port",
        str(port),
        "--lab-dist",
        str(dist),
        "--test-barrier-file",
        str(barrier),
        "--test-writer-delay-ms",
        str(writer_delay_ms),
    ]
    if writer_barrier_file is not None:
        cmd += ["--test-writer-barrier-file", str(writer_barrier_file)]
    if writer_barrier_after_events is not None:
        cmd += ["--test-writer-barrier-after-events", str(writer_barrier_after_events)]
    if writer_fail_after_events is not None:
        cmd += ["--test-writer-fail-after-events", str(writer_fail_after_events)]
    if iq_fake_worker:
        cmd += ["--test-iq-fake-worker"]
    if iq_fake_worker or iq_fake_mode != "normal":
        cmd += ["--test-iq-fake-mode", str(iq_fake_mode)]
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
                raise AssertionError(f"service exited early rc={process.returncode}: {process.stderr.read()}")
            return ep.is_file() and cap.is_file()

        wait_until(endpoint_ready, timeout=8.0, label="service endpoint")
        endpoint = json.loads((runtime / "endpoint.json").read_text(encoding="utf-8"))
        capability = (runtime / "operator-capability").read_text(encoding="utf-8").strip()
        # Confirm real HTTP readiness before yielding.
        client = httpx.Client(trust_env=False, follow_redirects=False, timeout=5.0)
        try:
            r = client.get(endpoint["base_url"] + "/capabilities", headers=cap_headers(capability))
            if r.status_code != 200:
                raise AssertionError(f"capabilities readiness failed: {r.status_code} {r.text}")
        finally:
            client.close()
        yield RunningService(workdir, process, runtime, barrier, endpoint, capability)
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
                try:
                    stream.close()
                except Exception:
                    pass


def stop_process(service: RunningService) -> tuple[int | None, str]:
    if service.process.poll() is None:
        service.process.terminate()
        try:
            service.process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            service.process.kill()
            service.process.wait(timeout=5.0)
    stderr = ""
    if service.process.stderr is not None:
        with contextlib.suppress(Exception):
            stderr = service.process.stderr.read()
        with contextlib.suppress(Exception):
            service.process.stderr.close()
    if service.process.stdout is not None:
        with contextlib.suppress(Exception):
            service.process.stdout.close()
    return service.process.returncode, stderr


def http_client() -> httpx.Client:
    return httpx.Client(trust_env=False, follow_redirects=False, timeout=8.0)


def run_start_body(request_id: str, **limits: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": request_id,
        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
        "preset": "sim_two_token_v1",
    }
    if limits:
        body["limits"] = limits
    return body


def post_start(client: httpx.Client, service: RunningService, request_id: str, **limits: Any) -> httpx.Response:
    return client.post(
        service.base_url + "/runs",
        headers=service.headers(**{"Content-Type": "application/json"}),
        content=canonical_json_bytes(run_start_body(request_id, **limits)),
    )


def iq_run_start_body(
    request_id: str,
    input_ids: list[int],
    max_new_tokens: int,
    **limits: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": request_id,
        "source": {
            "kind": "engine",
            "engine": "iq_stdio",
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
        },
        "preset": "raw_ids_v1",
    }
    if limits:
        body["limits"] = limits
    return body


def post_iq_start(
    client: httpx.Client,
    service: RunningService,
    request_id: str,
    input_ids: list[int],
    max_new_tokens: int,
    **limits: Any,
) -> httpx.Response:
    return client.post(
        service.base_url + "/runs",
        headers=service.headers(**{"Content-Type": "application/json"}),
        content=canonical_json_bytes(iq_run_start_body(request_id, input_ids, max_new_tokens, **limits)),
    )


def fake_iq_processes() -> list[str]:
    """Return command lines of any live offline fake IQ child processes (test cleanup)."""
    found: list[str] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if "diagnostics.tests.fake_iq.fake_worker" in cmd:
            found.append(f"{entry.name} {cmd}")
    return found


def wait_for_token1(client: httpx.Client, service: RunningService, run_id: str, timeout: float = 6.0) -> dict[str, Any]:
    def check() -> dict[str, Any] | None:
        r = client.get(
            service.base_url + f"/runs/{run_id}/events",
            headers=service.headers(),
            params={"after": "0", "limit": "64", "wait_ms": "100"},
        )
        if r.status_code != 200:
            raise AssertionError(f"events failed {r.status_code}: {r.text}")
        page = r.json()
        if any(e["kind"] == "token" and e["payload"]["position"] == 2 for e in page["items"]):
            return page
        return None

    return wait_until(check, timeout=timeout, label="token1")


def wait_for_terminal(client: httpx.Client, service: RunningService, run_id: str, timeout: float = 8.0) -> dict[str, Any]:
    def check() -> dict[str, Any] | None:
        r = client.get(service.base_url + f"/runs/{run_id}", headers=service.headers())
        if r.status_code != 200:
            raise AssertionError(f"status failed {r.status_code}: {r.text}")
        snap = r.json()
        return snap if snap["terminal"] else None

    return wait_until(check, timeout=timeout, label="terminal snapshot")


def canonical_event_digest(items: list[dict[str, Any]]) -> str:
    """Digest over canonical event bytes in sequence order (same formula as store)."""
    h = hashlib.sha256()
    for item in items:
        seq = item["seq"]
        digest = hashlib.sha256(canonical_json_bytes(item)).hexdigest()
        h.update(f"{seq}:{digest}\n".encode("utf-8"))
    return h.hexdigest()


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def run_cli(service: RunningService, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-B", "-m", "diagnostics.cli", "--runtime-dir", str(service.runtime_dir), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_cli_offline(runtime_dir: Path, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-B", "-m", "diagnostics.cli", "--runtime-dir", str(runtime_dir), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
