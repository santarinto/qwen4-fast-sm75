"""Collect Q4SM-165 offline fixture/Inspector browser + MCP evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from diagnostics.tests.harness.browser_harness import run_harness_main, run_harness_negative
from diagnostics.tests.harness.public_build import run_public_build_cdp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args()
    evidence_dir = Path(args.evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    main_result = run_harness_main(evidence_dir)
    summary["main"] = {
        "returncode": main_result["returncode"],
        "cleanup": main_result["cleanup"],
        "checks": main_result["network"]["checks"],
    }
    for scenario in ("nosignal", "missingassets", "offline"):
        result = run_harness_negative(scenario, evidence_dir)
        summary[scenario] = {
            "returncode": result["returncode"],
            "cleanup": result["cleanup"],
            "checks": result["network"]["checks"],
            "notes": result["network"].get("notes", []),
        }
    public_result = run_public_build_cdp(evidence_dir)
    summary["public_build_cdp"] = {
        "returncode": public_result["returncode"],
        "cleanup": public_result["cleanup"],
    }
    (evidence_dir / "collector-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("HARNESS_EVIDENCE_COLLECTED")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
