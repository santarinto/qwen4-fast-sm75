"""Collect evaluation identities without recording filesystem paths or GPU UUIDs."""
import csv
import hashlib
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe(*command):
    try:
        return subprocess.check_output(
            command, cwd=ROOT, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def collect_provenance(binary=None):
    status = _probe("git", "status", "--porcelain")
    nvcc = _probe("nvcc", "--version") or ""
    toolkit = re.search(r"release ([\d.]+), V([\d.]+)", nvcc)
    inventory = _probe("nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,driver_version",
                       "--format=csv,noheader")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = []
    selectors = None if visible is None else visible.split(",")
    for row in csv.reader((inventory or "").splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        index, uuid, name, cap, driver = (v.strip() for v in row)
        # Numeric CUDA ordinals need not match nvidia-smi indices. Match them
        # only when CUDA is explicitly ordered by PCI bus.
        if selectors is not None and not any(
            (s.startswith("GPU-") and uuid.startswith(s))
            or (os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and s == index)
            for s in selectors
        ):
            continue
        gpus.append({"name": name, "compute_cap": cap, "driver_version": driver})
    return {
        "git_commit": _probe("git", "rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "binary_sha256": sha256_file(binary) if binary is not None else None,
        "local_nvcc_release": toolkit[1] if toolkit else None,
        "local_nvcc_version": toolkit[2] if toolkit else None,
        "visible_gpu_inventory": gpus,
    }


def engine_gpu(stdout):
    match = re.search(r"^GPU: (.+?) \(sm_(\d+)(\d),", stdout, re.MULTILINE)
    return {"name": match[1], "compute_cap": f"{match[2]}.{match[3]}"} if match else None
