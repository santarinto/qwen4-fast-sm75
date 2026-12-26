"""Disposable test-only fixture server process for Q4SM-165 browser/harness tests.

Runs one 127.0.0.1 port with the real diagnostics.app.create_app wrapped by
FixtureHarnessApp.  It writes the normal private runtime endpoint/capability
files so the real stdio MCP server and CLI can talk to the wrapped diagnostics
routes unchanged.  Never imports tools/serve.py, EngineWorker or real search.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import secrets
import sys
from pathlib import Path

import uvicorn

from diagnostics import SCHEMA_VERSION, SERVICE_VERSION, SLICE_ID
from diagnostics.adapters.iq_stdio.profile import FAKE_TEST_MODES, offline_fake_iq_profile
from diagnostics.app import create_app
from diagnostics.auth import AuthState
from diagnostics.jsonutil import canonical_json_bytes
from diagnostics.registry import schema_digest
from diagnostics.server import _bind_loopback_socket, _prepare_runtime_dir, _write_private_file
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.harness.fixture_app import (
    FIXTURE_CHAT_TOKEN_DEFAULT,
    FixtureHarnessApp,
    FixtureHarnessConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_fixture_server(
    runtime_dir: Path,
    *,
    port: int = 0,
    lab_dist: Path | None = None,
    inspector_assets_dir: Path | None = None,
    shell_path: Path | None = None,
    test_barrier_file: Path | None = None,
    chat_barrier_file: Path | None = None,
    request_log_path: Path | None = None,
    inspector_signal: bool = True,
    missing_inspector_assets: bool = False,
    diagnostics_offline_file: Path | None = None,
    test_iq_fake_worker: bool = False,
    test_iq_fake_mode: str = "normal",
    fixture_chat_token: str = FIXTURE_CHAT_TOKEN_DEFAULT,
) -> int:
    if test_iq_fake_worker and test_iq_fake_mode not in FAKE_TEST_MODES:
        raise RuntimeError(f"unsupported test IQ fake mode: {test_iq_fake_mode}")
    runtime_dir = Path(runtime_dir)
    lock_fd = _prepare_runtime_dir(runtime_dir)
    store: JournalStore | None = None
    manager: RunManager | None = None
    sock = None
    endpoint_path = runtime_dir / "endpoint.json"
    capability_path = runtime_dir / "operator-capability"
    cleaned = {"done": False}

    def cleanup() -> None:
        if cleaned["done"]:
            return
        cleaned["done"] = True
        if manager is not None:
            manager.shutdown()
        if store is not None:
            store.close()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        for path in (endpoint_path, capability_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass

    try:
        store = JournalStore(runtime_dir)
        interrupted = store.recover_interrupted()
        iq_profile = offline_fake_iq_profile(mode=test_iq_fake_mode) if test_iq_fake_worker else None
        manager = RunManager(
            store,
            test_barrier_file=test_barrier_file,
            iq_profile=iq_profile,
        )
        sock, actual_port = _bind_loopback_socket(port)
        expected_host = f"127.0.0.1:{actual_port}"
        expected_origin = f"http://{expected_host}"
        capability = secrets.token_urlsafe(32)
        auth = AuthState(capability, expected_host, expected_origin)
        lab_dist_path = Path(lab_dist) if lab_dist else REPO_ROOT / "web" / "dist"
        inner = create_app(
            store,
            manager,
            auth,
            lab_dist=lab_dist_path,
            shutdown_callback=cleanup,
        )
        config = FixtureHarnessConfig(
            shell_path=Path(shell_path) if shell_path else REPO_ROOT / "tools" / "chat_ui.html",
            lab_dist=lab_dist_path,
            inspector_assets_dir=Path(inspector_assets_dir)
            if inspector_assets_dir
            else lab_dist_path / "inspector-assets",
            expected_host=expected_host,
            expected_origin=expected_origin,
            inspector_signal=inspector_signal,
            missing_inspector_assets=missing_inspector_assets,
            diagnostics_offline_file=Path(diagnostics_offline_file)
            if diagnostics_offline_file
            else None,
            chat_barrier_file=Path(chat_barrier_file) if chat_barrier_file else None,
            request_log_path=Path(request_log_path) if request_log_path else runtime_dir / "requests.jsonl",
            fixture_chat_token=fixture_chat_token,
        )
        app = FixtureHarnessApp(config, inner)
        digest = schema_digest()
        endpoint = {
            "schema_version": SCHEMA_VERSION,
            "service_version": SERVICE_VERSION,
            "slice_id": SLICE_ID,
            "host": "127.0.0.1",
            "port": actual_port,
            "base_url": f"http://{expected_host}/diag/v1",
            "lab_url": f"http://{expected_host}/lab",
            "pid": os.getpid(),
            "schema_digest": digest,
        }
        _write_private_file(capability_path, (capability + "\n").encode("utf-8"))
        _write_private_file(endpoint_path, canonical_json_bytes(endpoint) + b"\n")
        sys.stderr.write(
            f"fixture harness listening on {expected_origin} (schema {digest[:12]}"
            + (f", interrupted={len(interrupted)}" if interrupted else "")
            + ", inspector_signal="
            + ("enabled" if inspector_signal else "disabled")
            + ")\n"
        )
        sys.stderr.flush()
        config_app = uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=5,
            server_header=False,
            date_header=False,
        )
        server = uvicorn.Server(config_app)
        server.run(sockets=[sock])
        return 0
    finally:
        cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Q4SM-165 test-only fixture harness server")
    parser.add_argument("--runtime-dir", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--lab-dist", default=None)
    parser.add_argument("--inspector-assets-dir", default=None)
    parser.add_argument("--shell-path", default=None)
    parser.add_argument("--test-barrier-file", default=None)
    parser.add_argument("--chat-barrier-file", default=None)
    parser.add_argument("--request-log", default=None)
    parser.add_argument("--inspector-signal", dest="inspector_signal", action="store_true", default=True)
    parser.add_argument("--no-inspector-signal", dest="inspector_signal", action="store_false")
    parser.add_argument("--missing-inspector-assets", action="store_true")
    parser.add_argument("--diagnostics-offline-file", default=None)
    parser.add_argument("--test-iq-fake-worker", action="store_true")
    parser.add_argument("--test-iq-fake-mode", choices=list(FAKE_TEST_MODES), default="normal")
    parser.add_argument("--fixture-chat-token", default=FIXTURE_CHAT_TOKEN_DEFAULT)
    args = parser.parse_args(argv)
    try:
        return run_fixture_server(
            Path(args.runtime_dir),
            port=args.port,
            lab_dist=Path(args.lab_dist) if args.lab_dist else None,
            inspector_assets_dir=Path(args.inspector_assets_dir) if args.inspector_assets_dir else None,
            shell_path=Path(args.shell_path) if args.shell_path else None,
            test_barrier_file=Path(args.test_barrier_file) if args.test_barrier_file else None,
            chat_barrier_file=Path(args.chat_barrier_file) if args.chat_barrier_file else None,
            request_log_path=Path(args.request_log) if args.request_log else None,
            inspector_signal=args.inspector_signal,
            missing_inspector_assets=args.missing_inspector_assets,
            diagnostics_offline_file=Path(args.diagnostics_offline_file) if args.diagnostics_offline_file else None,
            test_iq_fake_worker=args.test_iq_fake_worker,
            test_iq_fake_mode=args.test_iq_fake_mode,
            fixture_chat_token=args.fixture_chat_token,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"fixture harness refused to start: {exc}\n")
        return 2
    except OSError as exc:
        sys.stderr.write(f"fixture harness socket error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
