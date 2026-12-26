"""Collect Q4SM-165 review-fix evidence (CDP Fetch holds, MCP fresh runs, browser body comparison)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from diagnostics.tests.harness.browser_harness import (
    run_harness_main,
    run_harness_negative,
    run_harness_read_reconcile,
    run_harness_refresh_hold,
)
from diagnostics.tests.harness.public_build import run_public_build_cdp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args()
    evidence_dir = Path(args.evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}
    read_result = run_harness_read_reconcile(evidence_dir)
    summary["read_reconcile"] = {
        "returncode": read_result["returncode"],
        "checks_passed": read_result["checks_passed"],
        "cleanup": read_result["cleanup"],
        "checks": read_result["evidence"]["checks"],
    }
    refresh_result = run_harness_refresh_hold(evidence_dir)
    summary["refresh_hold"] = {
        "returncode": refresh_result["returncode"],
        "checks_passed": refresh_result["checks_passed"],
        "cleanup": refresh_result["cleanup"],
        "checks": refresh_result["evidence"]["checks"],
        "mcp_calls": len(refresh_result["transcript"]["calls"]),
    }
    main_result = run_harness_main(evidence_dir)
    summary["main_concurrent_mcp"] = {
        "returncode": main_result["returncode"],
        "cleanup": main_result["cleanup"],
        "checks": main_result["network"]["checks"],
        "browser_capture": main_result["transcript"]["browser_capture"],
    }
    for scenario in ("nosignal", "missingassets", "offline"):
        result = run_harness_negative(scenario, evidence_dir)
        summary[scenario] = {
            "returncode": result["returncode"],
            "cleanup": result["cleanup"],
            "checks": result["network"]["checks"],
        }
    public_result = run_public_build_cdp(evidence_dir)
    summary["public_build_cdp"] = {
        "returncode": public_result["returncode"],
        "cleanup": public_result["cleanup"],
    }
    (evidence_dir / "collector-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("HARNESS_FIXES_EVIDENCE_COLLECTED")
    print(json.dumps({k: (v.get("returncode") if isinstance(v, dict) else v) for k, v in summary.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
