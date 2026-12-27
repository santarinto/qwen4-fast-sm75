"""Q4SM-166 browser edge scenarios: no-signal, silent Stop, and delivery fault."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
from diagnostics.tests.q166.support import (
    ledger_entries,
    start_chat_fixture,
)
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    temp_workdir,
    wait_until,
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _wait_json_file(path: Path, process: subprocess.Popen[str], timeout: float = 25.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = _read_json(path)
        if value is not None:
            return value
        if process.poll() is not None:
            out, err = process.communicate()
            raise AssertionError(f"edge CDP exited early rc={process.returncode}: {err[-2000:]} {out[-1500:]}")
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {path.name}")


def run_chat_ui_edge(scenario: str, evidence_dir: Path | None = None) -> dict[str, Any]:
    assert scenario in ("nosignal", "stop", "fault")
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir(f"q166-edge-{scenario}-") as td:
        request_log = td / "requests.jsonl"
        sync_dir = td / "sync"
        sync_dir.mkdir(parents=True, exist_ok=True)
        profile = td / "chrome-profile"
        network_out = (evidence_dir / f"{scenario}-network.json") if evidence_dir else (td / "network.json")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"request_log": request_log}
        if scenario == "nosignal":
            kwargs.update({"inspector_signal": False, "iq_fake_mode": "normal"})
        elif scenario == "stop":
            kwargs.update({"iq_fake_mode": "barrier_pre"})
        else:
            kwargs.update({"iq_fake_mode": "normal", "chat_fault": "drop_done_after_compute"})
        with start_chat_fixture(td, **kwargs) as fixture:
            chrome = start_chrome(profile, debug_port)
            proc: subprocess.Popen[str] | None = None
            stdout = stderr = ""
            model = "q4sm-166-mode-" + scenario.replace("_", "-")
            try:
                proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/chat_ui_edge_cdp.mjs"),
                        "--scenario",
                        scenario,
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin + "/",
                        "--sync-dir",
                        str(sync_dir),
                        "--barrier-file",
                        str(fixture.runtime_dir / "iq-test-barrier"),
                        "--network-out",
                        str(network_out),
                        "--chat-token",
                        fixture.chat_token,
                    ],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0)
                try:
                    if scenario == "nosignal":
                        edge = _wait_json_file(sync_dir / "ui_nosignal_done.json", proc)
                        stdout, stderr = proc.communicate(timeout=20)
                        if proc.returncode != 0 or "ALL_Q166_NOSIGNAL_CHECKS_PASS" not in stdout:
                            raise AssertionError(f"nosignal edge failed rc={proc.returncode}: {stderr[-2000:]} {stdout[-1500:]}")
                        assert edge["checks"] == {
                            "inspector_hidden": True,
                            "profile_disabled": True,
                            "diagnostics_traffic": 0,
                            "chat_usable": True,
                        }
                        assert all(
                            not r["path"].startswith("/diag/")
                            and r["path"] != "/lab"
                            and not r["path"].startswith("/inspector-assets/")
                            for r in edge["fetch_requests"]
                        )
                        assert fake_iq_processes() == []
                        result = {"edge": edge, "stdout": stdout, "stderr": stderr}
                    elif scenario == "stop":
                        stop_ready = _wait_json_file(sync_dir / "ui_stop_ready.json", proc)
                        # Wait for the test-only child acknowledgment that GEN was
                        # consumed and no T has been emitted yet before UI Stop.
                        wait_until(
                            lambda: fixture.iq_gen_ack_file.is_file(),
                            timeout=8.0,
                            label="silent Stop child GEN acknowledgment before first T",
                        )
                        (sync_dir / "stop_go.json").write_text("{}\n", encoding="utf-8")
                        stop_done = _wait_json_file(sync_dir / "ui_stop_done.json", proc)
                        rid = stop_done["run_id"]
                        assert stop_ready["run_id"] == rid

                        def cancelled_state() -> dict[str, Any] | None:
                            r = client.get(fixture.base_url + f"/chat/runs/{rid}", headers=fixture.headers())
                            if r.status_code != 200:
                                return None
                            value = r.json()
                            return value if value.get("terminal") else None

                        final = wait_until(cancelled_state, timeout=8.0, label="silent Stop cancelled terminal")
                        assert final["state"] == "cancelled"
                        assert not final["delivery_complete"]
                        assert not final["complete"]
                        assert final["deltas"] == []
                        assert final["delivery_status"] in ("cancelled", "incomplete")
                        wait_until(
                            lambda: len(ledger_entries(fixture.ledger_path)) >= 1,
                            timeout=5.0,
                            label="silent Stop ledger entry",
                        )
                        ledger = ledger_entries(fixture.ledger_path)
                        assert len(ledger) == 1 and ledger[0]["gen_count"] == 1 and ledger[0]["reaped"] is True
                        wait_until(lambda: not fake_iq_processes(), timeout=5.0, label="silent Stop child reaped")
                        # Release barrier for the fresh admission requested by the browser.
                        (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                        (sync_dir / "stop_verified.json").write_text("{}\n", encoding="utf-8")
                        fresh_done = _wait_json_file(sync_dir / "ui_stop_fresh_done.json", proc)
                        stdout, stderr = proc.communicate(timeout=20)
                        if proc.returncode != 0 or "ALL_Q166_STOP_CHECKS_PASS" not in stdout:
                            raise AssertionError(f"stop edge failed rc={proc.returncode}: {stderr[-2000:]} {stdout[-1500:]}")
                        fresh_rid = fresh_done["fresh"]["run_id"]
                        assert fresh_rid != rid
                        fresh_final = wait_until(
                            lambda: (
                                lambda v: v if v.get("complete") else None
                            )(client.get(fixture.base_url + f"/chat/runs/{fresh_rid}", headers=fixture.headers()).json()),
                            timeout=8.0,
                            label="fresh admission complete",
                        )
                        assert fresh_final["state"] == "succeeded"
                        assert fresh_final["delivery_status"] == "complete"
                        assert [d["text"] for d in fresh_final["deltas"]] == ["Hello", " world"]
                        wait_until(lambda: not fake_iq_processes(), timeout=5.0, label="fresh child reaped")
                        wait_until(
                            lambda: len(ledger_entries(fixture.ledger_path)) >= 2,
                            timeout=5.0,
                            label="silent Stop fresh ledger entry",
                        )
                        ledger = ledger_entries(fixture.ledger_path)
                        assert len(ledger) == 2 and all(entry["gen_count"] == 1 and entry["reaped"] for entry in ledger)
                        result = {
                            "edge": fresh_done,
                            "cancelled": final,
                            "fresh": fresh_final,
                            "stdout": stdout,
                            "stderr": stderr,
                        }
                    else:
                        fault_done = _wait_json_file(sync_dir / "ui_fault_done.json", proc)
                        stdout, stderr = proc.communicate(timeout=20)
                        if proc.returncode != 0 or "ALL_Q166_FAULT_CHECKS_PASS" not in stdout:
                            raise AssertionError(f"fault edge failed rc={proc.returncode}: {stderr[-2000:]} {stdout[-1500:]}")
                        rid = fault_done["bound"]["run_id"]
                        read = wait_until(
                            lambda: (
                                lambda v: v if v.get("terminal") else None
                            )(client.get(fixture.base_url + f"/chat/runs/{rid}", headers=fixture.headers()).json()),
                            timeout=8.0,
                            label="fault delivery terminal",
                        )
                        assert read["state"] == "succeeded" and read["generation_state"] == "succeeded"
                        assert read["delivery_status"] == "incomplete"
                        assert read["delivery_complete"] is False and read["complete"] is False
                        assert read["delivery_reason"] == "edge_delivery_fault:drop_done_after_compute"
                        result_http = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                        assert result_http["result"]["state"] == "succeeded"
                        assert result_http["result"]["output_ids"] == [201, 202]
                        assert len(read["deltas"]) == 2
                        wait_until(lambda: not fake_iq_processes(), timeout=5.0, label="fault child reaped")
                        ledger = ledger_entries(fixture.ledger_path)
                        assert len(ledger) == 1 and ledger[0]["gen_count"] == 1 and ledger[0]["reaped"] is True
                        result = {
                            "edge": fault_done,
                            "chat_read": read,
                            "result": result_http,
                            "stdout": stdout,
                            "stderr": stderr,
                        }
                finally:
                    client.close()
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                        proc.communicate(timeout=5)
            finally:
                cleanup = stop_chrome(chrome, profile)
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.communicate(timeout=5)
                if request_log.is_file() and evidence_dir:
                    raw = request_log.read_text(encoding="utf-8")
                    (evidence_dir / f"{scenario}-fixture-requests.jsonl").write_text(raw, encoding="utf-8")
                if evidence_dir and fixture.ledger_path.is_file():
                    (evidence_dir / f"{scenario}-worker-ledger.jsonl").write_text(
                        fixture.ledger_path.read_text(encoding="utf-8"), encoding="utf-8"
                    )
        assert cleanup["chrome_leftover_processes"] == []
        assert fake_iq_processes() == []
        result["cleanup"] = cleanup
        return result
