"""Collect Q4SM-166 offline fixture browser/MCP/edge evidence for the frozen receipt."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from diagnostics.tests.q166.browser_chat_binding import run_chat_binding_browser
from diagnostics.tests.q166.browser_ui_edge import run_chat_ui_edge
from diagnostics.tests.slice.support import REPO_ROOT, canonical_digest, fake_iq_processes


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def collect(evidence_dir: Path) -> dict[str, Any]:
    out = Path(evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD^"], cwd=str(REPO_ROOT), text=True).strip()
    candidate = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=str(REPO_ROOT), text=True).strip()
    browser = run_chat_binding_browser(out)
    _write_text(out / "browser-cdp.log", browser["stdout"] + ("\n--- stderr ---\n" + browser["stderr"] if browser["stderr"] else ""))
    edges: dict[str, Any] = {}
    for scenario in ("nosignal", "stop", "fault"):
        edge = run_chat_ui_edge(scenario, out)
        _write_text(
            out / f"edge-{scenario}-cdp.log",
            edge["stdout"] + ("\n--- stderr ---\n" + edge["stderr"] if edge["stderr"] else ""),
        )
        edges[scenario] = {
            "checks": edge.get("edge", {}).get("checks", {}),
            "cleanup": edge.get("cleanup", {}),
            "cancelled_state": edge.get("cancelled", {}).get("state"),
            "fresh_state": edge.get("fresh", {}).get("state"),
            "fault_generation_state": edge.get("chat_read", {}).get("generation_state"),
            "fault_delivery_status": edge.get("chat_read", {}).get("delivery_status"),
            "fault_delivery_reason": edge.get("chat_read", {}).get("delivery_reason"),
            "fault_result_output_ids": edge.get("result", {}).get("result", {}).get("output_ids"),
        }
    transcript = browser["transcript"]
    mcp_final = transcript["mcp_final"]
    ledger_path = out / "worker-ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else []
    summary = {
        "parent": base,
        "candidate": candidate,
        "tree": tree,
        "browser_checks": browser["network"].get("checks", {}),
        "browser_cleanup": browser["cleanup"],
        "browser_mcp_body_parity": transcript.get("browser_mcp_body_parity"),
        "mobile_profiled_run": browser["network"].get("phases", {}).get(
            "mobile_profiled_run"
        ),
        "browser_screenshots": {
            "desktop_bytes": browser["screenshot_desktop_bytes"],
            "mobile_390_bytes": browser["screenshot_mobile_bytes"],
        },
        "barrier_order": {
            "browser_ui_observed_before_release": transcript.get("ui_observed", {}).get("inspector", {}).get("token3", ""),
            "mcp_observed_before_release": transcript["mcp_before_done"],
            "browser_completed_after_release": {
                "state": transcript["ui_completed"]["inspector"]["state"],
                "result_output_ids": transcript["ui_completed"]["inspector"]["result_output_ids"],
                "delivery_status": transcript["ui_completed"]["inspector"]["delivery_status"],
            },
            "reverse_ui_cancel": transcript["reverse"]["mcp_final"]["result"]["result"]["state"],
        },
        "body_digests": {
            "events_sha256": canonical_digest(mcp_final["events"]),
            "result_sha256": canonical_digest(mcp_final["result"]),
            "chat_read_sha256": canonical_digest(mcp_final["chat_read"]),
            "reverse_events_sha256": canonical_digest(transcript["reverse"]["mcp_final"]["events"]),
            "reverse_result_sha256": canonical_digest(transcript["reverse"]["mcp_final"]["result"]),
        },
        "worker_ledger": [
            {
                "run_id": entry.get("run_id"),
                "pid": entry.get("pid"),
                "sent_lines": entry.get("sent_lines"),
                "gen_count": entry.get("gen_count"),
                "quit_count": entry.get("quit_count"),
                "exit_code": entry.get("exit_code"),
                "reaped": entry.get("reaped"),
                "state": entry.get("state"),
                "cleanup_actions": entry.get("cleanup_actions"),
            }
            for entry in ledger
        ],
        "edges": edges,
        "final_cleanup": {
            "fake_iq_processes_after": fake_iq_processes(),
        },
    }
    _write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect Q4SM-166 offline chat binding evidence")
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args(argv)
    summary = collect(Path(args.evidence_dir))
    print(json.dumps({"browser_checks": summary["browser_checks"], "edges": summary["edges"]}, sort_keys=True))
    print("Q166_CHAT_BINDING_EVIDENCE_COLLECTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
