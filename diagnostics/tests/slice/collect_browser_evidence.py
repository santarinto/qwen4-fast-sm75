"""Collect browser + real stdio MCP handshake evidence (screenshots/logs/cleanup)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from diagnostics.tests.slice.browser_handshake import run_browser_mcp_handshake


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args()
    evidence_dir = Path(args.evidence_dir)
    result = run_browser_mcp_handshake(evidence_dir)
    print("BROWSER_EVIDENCE_COLLECTED")
    print(json.dumps({"cleanup": result["cleanup"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
