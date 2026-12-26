"""Loopback-only CDP check for the unchanged static public build (web/dist)."""
from __future__ import annotations

import functools
import http.server
import json
import subprocess
import threading
from pathlib import Path
from typing import Any

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
from diagnostics.tests.slice.support import REPO_ROOT, temp_workdir


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return


def run_public_build_cdp(evidence_dir: Path | None = None) -> dict[str, Any]:
    dist = REPO_ROOT / "web" / "dist"
    handler = functools.partial(_QuietHandler, directory=str(dist))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm165-public-") as td:
        profile = td / "chrome-profile"
        chrome = start_chrome(profile, debug_port)
        try:
            proc = subprocess.run(
                [
                    node_binary(),
                    str(REPO_ROOT / "web/tests/diagnostics/public_build_cdp.mjs"),
                    str(debug_port),
                    f"http://127.0.0.1:{port}/",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            stdout, stderr = proc.stdout, proc.stderr
            rc = proc.returncode
        finally:
            cleanup = stop_chrome(chrome, profile)
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
    log = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "public-build-cdp.log").write_text(log, encoding="utf-8")
        (evidence_dir / "public-build-cleanup.json").write_text(
            json.dumps({**cleanup, "server_port": port}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if rc != 0 or "PUBLIC_BUILD_CDP_PASS" not in stdout:
        raise AssertionError(f"public build CDP failed rc={rc}: {stderr[-2000:]} {stdout[-2000:]}")
    if cleanup["chrome_leftover_processes"]:
        raise RuntimeError(f"public build leftover chrome: {cleanup['chrome_leftover_processes']}")
    return {"returncode": rc, "log": log, "cleanup": {**cleanup, "server_port": port}}
