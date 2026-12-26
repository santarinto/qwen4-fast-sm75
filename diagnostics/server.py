"""Loopback diagnostics server launcher (one writer per private runtime dir)."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import socket
import stat
import sys
from pathlib import Path

import uvicorn

from . import SCHEMA_VERSION, SERVICE_VERSION, SLICE_ID
from .adapters.iq_stdio.profile import FAKE_TEST_MODES, offline_fake_iq_profile
from .app import create_app
from .auth import AuthState
from .jsonutil import canonical_json_bytes
from .registry import schema_digest
from .simulator import RunManager, build_descriptor
from .store import JournalStore


def _write_private_file(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _prepare_runtime_dir(runtime_dir: Path) -> int:
    runtime_dir = runtime_dir.resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = runtime_dir.stat()
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError("runtime phase path is not a directory")
    if st.st_uid != os.geteuid():
        raise RuntimeError("runtime directory must be owned by the current user")
    os.chmod(runtime_dir, 0o700)
    lock_path = runtime_dir / "service.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    os.chmod(lock_path, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        raise RuntimeError("runtime directory is already owned by another service process")
    return lock_fd


def _bind_loopback_socket(port: int) -> tuple[socket.socket, int]:
    if not (0 <= port <= 65535):
        raise RuntimeError("port must be 0..65535")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen(128)
        actual = sock.getsockname()[1]
        return sock, int(actual)
    except Exception:
        sock.close()
        raise


def run_server(
    runtime_dir: Path,
    *,
    port: int = 0,
    lab_dist: Path | None = None,
    test_barrier_file: Path | None = None,
    test_writer_delay_ms: int = 0,
    test_writer_barrier_file: Path | None = None,
    test_writer_barrier_after_events: int | None = None,
    test_writer_fail_after_events: int | None = None,
    test_iq_fake_worker: bool = False,
    test_iq_fake_mode: str = "normal",
) -> int:
    if test_iq_fake_worker and test_iq_fake_mode not in FAKE_TEST_MODES:
        raise RuntimeError(f"unsupported test IQ fake mode: {test_iq_fake_mode}")
    runtime_dir = Path(runtime_dir)
    lock_fd = _prepare_runtime_dir(runtime_dir)
    store: JournalStore | None = None
    manager: RunManager | None = None
    sock: socket.socket | None = None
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
            test_writer_delay_ms=test_writer_delay_ms,
            test_writer_barrier_file=test_writer_barrier_file,
            test_writer_barrier_after_events=test_writer_barrier_after_events,
            test_writer_fail_after_events=test_writer_fail_after_events,
            iq_profile=iq_profile,
        )
        sock, actual_port = _bind_loopback_socket(port)
        expected_host = f"127.0.0.1:{actual_port}"
        expected_origin = f"http://{expected_host}"
        capability = secrets.token_urlsafe(32)
        auth = AuthState(capability, expected_host, expected_origin)
        lab_dist_path = Path(lab_dist) if lab_dist else Path(__file__).resolve().parent.parent / "web" / "dist"
        app = create_app(store, manager, auth, lab_dist=lab_dist_path, shutdown_callback=cleanup)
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
            f"diagnostics server listening on {expected_origin} (schema {digest[:12]}"
            + (f", interrupted={len(interrupted)}" if interrupted else "")
            + ")\n"
        )
        sys.stderr.flush()
        config = uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=5,
            server_header=False,
            date_header=False,
        )
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
        return 0
    finally:
        cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="qwen4 diagnostics v1 loopback service")
    parser.add_argument("--runtime-dir", required=True, help="private 0700 runtime directory")
    parser.add_argument("--port", type=int, default=0, help="explicit 127.0.0.1 port (0 chooses an unused port)")
    parser.add_argument("--lab-dist", default=None, help="built web dist containing lab.html and assets")
    parser.add_argument("--test-barrier-file", default=None, help="test-only release file held after first token")
    parser.add_argument("--test-writer-delay-ms", type=int, default=0, help="test-only journal writer delay")
    parser.add_argument("--test-writer-barrier-file", default=None, help="test-only writer gate release file")
    parser.add_argument("--test-writer-barrier-after-events", type=int, default=None, help="test-only writer gate after N queued events")
    parser.add_argument("--test-writer-fail-after-events", type=int, default=None, help="test-only one-run injected writer failure after N queued events")
    parser.add_argument(
        "--test-iq-fake-worker",
        action="store_true",
        help="test-only: enable the single fixed offline CPU fake IQ stdio profile (default disabled; no real worker)",
    )
    parser.add_argument(
        "--test-iq-fake-mode",
        choices=list(FAKE_TEST_MODES),
        default="normal",
        help="test-only fixed fake IQ child behavior mode",
    )
    args = parser.parse_args(argv)
    try:
        return run_server(
            Path(args.runtime_dir),
            port=args.port,
            lab_dist=Path(args.lab_dist) if args.lab_dist else None,
            test_barrier_file=Path(args.test_barrier_file) if args.test_barrier_file else None,
            test_writer_delay_ms=args.test_writer_delay_ms,
            test_writer_barrier_file=Path(args.test_writer_barrier_file) if args.test_writer_barrier_file else None,
            test_writer_barrier_after_events=args.test_writer_barrier_after_events,
            test_writer_fail_after_events=args.test_writer_fail_after_events,
            test_iq_fake_worker=args.test_iq_fake_worker,
            test_iq_fake_mode=args.test_iq_fake_mode,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"diagnostics server refused to start: {exc}\n")
        return 2
    except OSError as exc:
        sys.stderr.write(f"diagnostics server socket error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
