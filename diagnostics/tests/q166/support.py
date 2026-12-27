"""Helpers for starting the Q4SM-166 bound-chat offline fixture server."""
from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import httpx

from diagnostics.chat import chat_payload_dict, chat_payload_sha256
from diagnostics import models as m
from diagnostics.tests.slice.support import PYTHON, REPO_ROOT, temp_workdir, wait_until


class RunningChatFixture:
    def __init__(
        self,
        workdir: Path,
        process: subprocess.Popen[str],
        runtime_dir: Path,
        endpoint: dict[str, Any],
        capability: str,
        chat_token: str,
        secondary_capability: str,
        secondary_chat_token: str,
        capture_only_capability: str,
        request_log: Path,
        chat_token_path: Path,
    ):
        self.workdir = workdir
        self.process = process
        self.runtime_dir = runtime_dir
        self.endpoint = endpoint
        self.capability = capability
        self.chat_token = chat_token
        self.secondary_capability = secondary_capability
        self.secondary_chat_token = secondary_chat_token
        self.capture_only_capability = capture_only_capability
        self.request_log = request_log
        self.chat_token_path = chat_token_path
        self.base_url = endpoint["base_url"]
        self.lab_url = endpoint["lab_url"]
        self.port = endpoint["port"]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.chat_profile = endpoint.get("chat_binding", {})
        self.ledger_path = runtime_dir / "chat-worker-ledger.jsonl"
        self.worker_ledger_path = self.ledger_path

    def headers(self, capability: str | None = None, **extra: str) -> dict[str, str]:
        return {"X-Q4SM-Diag-Capability": capability or self.capability, **extra}

    def chat_headers(self, token: str | None = None, **extra: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token or self.chat_token}", **extra}

    @property
    def iq_barrier_file(self) -> Path:
        return self.runtime_dir / "iq-test-barrier"

    @property
    def iq_gen_ack_file(self) -> Path:
        return self.runtime_dir / "iq-gen-acked"


def _read_request_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@contextlib.contextmanager
def start_chat_fixture(
    workdir: Path,
    *,
    iq_fake_mode: str = "normal",
    arm_ttl_ms: int = m.CHAT_ARM_TTL_MS,
    deadline_ms: int = m.CHAT_DEADLINE_MS,
    queue_capacity: int = m.CHAT_QUEUE_CAPACITY,
    profile_generation: str = m.CHAT_PROFILE_GENERATION,
    delivery_stall_ms: int = 0,
    sink_fail_after: int | None = None,
    chat_fault: str | None = None,
    request_log: Path | None = None,
    inspector_signal: bool = True,
    missing_inspector_assets: bool = False,
    diagnostics_offline_file: Path | None = None,
    fixture_chat_token: str = "fixture-chat-token",
    secondary_chat_token: str = "fixture-other-chat-token",
    lab_dist: Path | None = None,
    inspector_assets_dir: Path | None = None,
    port: int = 0,
) -> Iterator[RunningChatFixture]:
    runtime = workdir / "runtime"
    log_path = request_log if request_log is not None else runtime / "requests.jsonl"
    cmd = [
        PYTHON,
        "-B",
        "-m",
        "diagnostics.tests.q166.server",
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
        "--test-iq-fake-mode",
        iq_fake_mode,
        "--test-chat-arm-ttl-ms",
        str(arm_ttl_ms),
        "--test-chat-deadline-ms",
        str(deadline_ms),
        "--test-chat-queue-capacity",
        str(queue_capacity),
        "--test-chat-profile-generation",
        profile_generation,
        "--test-chat-delivery-stall-ms",
        str(delivery_stall_ms),
        "--fixture-chat-token",
        fixture_chat_token,
        "--secondary-chat-token",
        secondary_chat_token,
    ]
    if not inspector_signal:
        cmd.append("--no-inspector-signal")
    if missing_inspector_assets:
        cmd.append("--missing-inspector-assets")
    if diagnostics_offline_file is not None:
        cmd += ["--diagnostics-offline-file", str(diagnostics_offline_file)]
    if sink_fail_after is not None:
        cmd += ["--test-chat-sink-fail-after", str(sink_fail_after)]
    if chat_fault is not None:
        cmd += ["--test-chat-fault", chat_fault]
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
                raise AssertionError(f"chat fixture exited early rc={process.returncode}: {process.stderr.read()}")
            return ep.is_file() and cap.is_file() and (runtime / "secondary-capability").is_file()

        wait_until(endpoint_ready, timeout=8.0, label="chat fixture endpoint")
        endpoint = json.loads((runtime / "endpoint.json").read_text(encoding="utf-8"))
        capability = (runtime / "operator-capability").read_text(encoding="utf-8").strip()
        secondary_capability = (runtime / "secondary-capability").read_text(encoding="utf-8").strip()
        secondary_chat_token_actual = (runtime / "secondary-chat-token").read_text(encoding="utf-8").strip()
        capture_only_capability = (runtime / "capture-only-capability").read_text(encoding="utf-8").strip()
        chat_token_path = runtime / "chat-token"
        if chat_token_path.read_text(encoding="utf-8").strip() != fixture_chat_token:
            raise AssertionError("fixture chat-token file mismatch")
        client = httpx.Client(trust_env=False, follow_redirects=False, timeout=5.0)
        try:
            r = client.get(endpoint["lab_url"].rsplit("/lab", 1)[0] + "/health")
            if r.status_code != 200:
                raise AssertionError(f"chat fixture health readiness failed: {r.status_code} {r.text}")
        finally:
            client.close()
        yield RunningChatFixture(
            workdir,
            process,
            runtime,
            endpoint,
            capability,
            fixture_chat_token,
            secondary_capability,
            secondary_chat_token_actual,
            capture_only_capability,
            log_path,
            chat_token_path,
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


def chat_payload(
    text: str = "Hello from Q166",
    *,
    max_tokens: int = 2,
    model: str = m.CHAT_MODEL_ID,
    reasoning_effort: str = "high",
    include_usage: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "stream": True,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    return payload


def payload_digest(payload: dict[str, Any]) -> str:
    parsed = m.ChatPayload.model_validate(payload)
    return chat_payload_sha256(parsed)


def chat_arm_body(
    request_id: str,
    payload: dict[str, Any],
    *,
    profile_id: str = m.CHAT_PROFILE_ID,
    profile_generation: str = m.CHAT_PROFILE_GENERATION,
    capture_preset: str = m.CHAT_CAPTURE_PRESET,
    payload_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "profile_id": profile_id,
        "profile_generation": profile_generation,
        "capture_preset": capture_preset,
        "payload_sha256": payload_sha256 or payload_digest(payload),
    }


def chat_start_body(request_id: str, arm_handle: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "request_id": request_id, "arm_handle": arm_handle}


def issue_arm_http(
    client: httpx.Client,
    fixture: RunningChatFixture,
    request_id: str,
    payload: dict[str, Any],
    *,
    capability: str | None = None,
    arm_overrides: dict[str, Any] | None = None,
) -> httpx.Response:
    body = chat_arm_body(request_id, payload, **(arm_overrides or {}))
    return client.post(
        fixture.base_url + "/chat/arms",
        headers=fixture.headers(capability=capability, **{"Content-Type": "application/json"}),
        content=json.dumps(body, separators=(",", ":")).encode("utf-8"),
    )


def wait_chat_read(
    client: httpx.Client,
    fixture: RunningChatFixture,
    run_id: str,
    predicate: Any,
    *,
    timeout: float = 8.0,
    capability: str | None = None,
) -> dict[str, Any]:
    def check() -> dict[str, Any] | None:
        r = client.get(
            fixture.base_url + f"/chat/runs/{run_id}?after=0&limit=64",
            headers=fixture.headers(capability=capability),
        )
        if r.status_code != 200:
            raise AssertionError(f"chat read failed {r.status_code}: {r.text}")
        value = r.json()
        return value if predicate(value) else None

    return wait_until(check, timeout=timeout, label=f"chat read {run_id}")


def ledger_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def open_diag_session(client: httpx.Client, fixture: RunningChatFixture) -> str:
    """Fetch /lab bootstrap then exchange for the shared HttpOnly diagnostic session."""
    lab = client.get(fixture.lab_url)
    if lab.status_code != 200:
        raise AssertionError(f"lab bootstrap failed {lab.status_code}")
    response = client.post(
        fixture.origin + "/diag/v1/session",
        headers={"Content-Type": "application/json", "Origin": fixture.origin},
        content=b"{}",
    )
    if response.status_code != 200:
        raise AssertionError(f"session exchange failed {response.status_code}: {response.text}")
    return response.json()["csrf_token"]


def post_json(
    client: httpx.Client,
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    import json as _json
    return client.post(
        url,
        headers={"Content-Type": "application/json", **(headers or {})},
        content=_json.dumps(body, separators=(",", ":")).encode("utf-8"),
    )


def parse_sse_data(raw: bytes) -> list[str]:
    items: list[str] = []
    for block in raw.decode("utf-8").split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                items.append(line[6:])
    return items


def parse_sse_objects(raw: bytes) -> tuple[list[dict[str, Any]], bool]:
    frames = parse_sse_data(raw)
    has_done = bool(frames and frames[-1] == "[DONE]")
    objs: list[dict[str, Any]] = []
    for frame in frames:
        if frame == "[DONE]":
            continue
        try:
            objs.append(json.loads(frame))
        except Exception:
            continue
    return objs, has_done
