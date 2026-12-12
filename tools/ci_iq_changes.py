#!/usr/bin/env python3
"""Select the optional CUDA CI builds and verify their stable required-check gates."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

SHA = re.compile(r"[0-9a-f]{40}")
BUILD_NAMES = {
    "CMakeLists.txt", "Makefile", "makefile", "GNUmakefile", "meson.build",
    "meson_options.txt", "build.ninja", "setup.py", "pyproject.toml",
    "install.sh", "deploy.sh", "deploy.ps1",
}
BUILD_TOOLS = {
    "tools/bench_sm75_dp4a_vs_s8tc.sh", "tools/check_ptxas_spills.py",
    "tools/check_sm75_build.sh", "tools/ci_compile_iq.sh",
    "tools/ci_iq_changes.py", "tools/test_ci_iq_changes.py",
}


def affects_cuda_build(path):
    p = PurePosixPath(path)
    return (path.startswith(("csrc/", "cmake/", ".github/workflows/", ".github/actions/"))
            or p.suffix.lower() in {".cu", ".cuh", ".cmake", ".vcxproj", ".props", ".targets", ".sln"}
            or p.name in BUILD_NAMES or p.name.startswith("Makefile.") or path in BUILD_TOOLS)


def changed_paths(base, head, cwd=None, *, merge_base=False):
    refs = [f"{base}...{head}"] if merge_base else [base, head]
    raw = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", *refs],
        cwd=cwd, stderr=subprocess.PIPE,
    )
    return [os.fsdecode(p) for p in raw.split(b"\0") if p]


def ampere_required(event_name, event, reader=changed_paths):
    if event_name == "workflow_dispatch":
        return True, "manual validation"
    if event_name == "push":
        # Pushes land on main, so always run the full CUDA builds there;
        # only pull requests may skip them for docs-only changes.
        return True, "push to main: full validation"
    if event_name == "pull_request":
        pr = event.get("pull_request", {})
        base, head = pr.get("base", {}).get("sha", ""), pr.get("head", {}).get("sha", "")
    else:
        return True, "unrecognized event: conservative build"
    if any(not SHA.fullmatch(s) or s == "0" * 40 for s in (base, head)):
        return True, "missing diff endpoints: conservative build"
    try:
        paths = reader(base, head, merge_base=(event_name == "pull_request"))
    except (OSError, subprocess.CalledProcessError):
        return True, "diff unavailable: conservative build"
    required = any(affects_cuda_build(p) for p in paths)
    return required, "CUDA/build change" if required else "no CUDA/build changes"


def gate_passes(filter_result, required, build_result):
    if filter_result != "success":
        return False
    return ((required == "true" and build_result == "success")
            or (required == "false" and build_result == "skipped"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    detect = sub.add_parser("detect")
    detect.add_argument("--event-name", default=os.environ.get("GITHUB_EVENT_NAME"))
    detect.add_argument("--event-path", default=os.environ.get("GITHUB_EVENT_PATH"))
    detect.add_argument("--output", default=os.environ.get("GITHUB_OUTPUT"))
    sub.add_parser("gate")
    args = ap.parse_args()
    if args.command == "gate":
        if not gate_passes(os.environ.get("FILTER_RESULT"), os.environ.get("COMPILE_REQUIRED"),
                           os.environ.get("BUILD_RESULT")):
            ap.exit(1, "CUDA gate failed: detection or the required build did not succeed.\n")
        print("CUDA gate passed (successful build or explicit no-change skip).")
        return
    if not args.event_name or not args.event_path:
        ap.error("An event name and event payload are required")
    event = json.loads(Path(args.event_path).read_text())
    required, reason = ampere_required(args.event_name, event)
    value = str(required).lower()
    if args.output:
        with open(args.output, "a") as f:
            f.write(f"cuda_build_changed={value}\n")
    print(f"cuda_build_changed={value}: {reason}")


if __name__ == "__main__":
    main()
