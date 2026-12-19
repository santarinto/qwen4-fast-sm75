#!/usr/bin/env bash
# Fast, resumable one-command deploy for qwen4_fast (Linux CUDA IQ).
# Flow:
#   1. Instant hardware/RAM/VRAM & shared-cache preflight (zero double-downloads across clones).
#   2. Up-front interactive choices (~8s): client/harness, project folder, CLI install, phone QR.
#   3. Isolated lightweight venv (tokenizers + jinja2 only; zero PyTorch / global pip pollution)
#      + fast SHA-256-verified prebuilt release binary with automatic tag-tracked upgrades
#      & .prev atomic swap (1-2s; --build-from-source available).
#   4. Aggregate GB / MB/s / ETA resumable weight download (~/.qwen4_fast/models shared cache).
#   5. Straight into warm server daemon + chosen coding harness (installs Day-2 `qwen4` CLI!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

REPO_OWNER="${QWEN4_REPO_OWNER:-santarinto}"
REPO_NAME="${QWEN4_REPO_NAME:-qwen4-fast-sm75}"
STATE_FILE="${HOME}/.qwen4_fast/state.json"
HF_REPO="${QWEN4_HF_REPO:-chenwainuo/Qwen4-35B-A3B-qwen4_fast}"
MODELS_DIR="${QWEN4_MODELS_DIR:-}"
TRACK="auto"
SKIP_RUN=0
RUN_BENCH=0
SERVE=0
SERVE_HOST="127.0.0.1"
SERVE_PORT="8080"
PREC_FLAG="--fp6"
HARNESS="auto"
PROJECT_NAME=""
PHONE=0
BUILD_FROM_SOURCE=0
FORCE_UPGRADE=0
[[ "${QWEN4_FORCE_BINARY_UPDATE:-0}" == "1" ]] && FORCE_UPGRADE=1

UPGRADE_TMP_DIR=""
cleanup_upgrade_tmp() {
  if [[ -n "${UPGRADE_TMP_DIR:-}" && -d "${UPGRADE_TMP_DIR}" ]]; then
    rm -rf "${UPGRADE_TMP_DIR}"
  fi
}
trap cleanup_upgrade_tmp EXIT

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)        MODELS_DIR="$2"; shift 2 ;;
    --repo)              HF_REPO="$2"; shift 2 ;;
    --track)             TRACK="$2"; shift 2 ;;
    --fp4|--fp6)         echo "ERROR: Blackwell presets are disabled in this IQ-only fork." >&2; exit 1 ;;
    --skip-run)          SKIP_RUN=1; shift ;;
    --bench)             RUN_BENCH=1; shift ;;
    --serve)             SERVE=1; shift ;;
    --harness)           HARNESS="$2"; SERVE=1; shift 2 ;;
    --project)           PROJECT_NAME="$2"; SERVE=1; shift 2 ;;
    --phone|--lan)       PHONE=1; SERVE=1; shift ;;
    --host)              SERVE_HOST="$2"; shift 2 ;;
    --port)              SERVE_PORT="$2"; shift 2 ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    --force-upgrade)     FORCE_UPGRADE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash deploy.sh [options]
  --serve                 Launch local server + interactive harness & project scaffolder (skips 3-min bench)
  --harness <name>        opencode (recommended) | browser | api
  --project <name>        Create/open project folder (sibling ../<name> or absolute path)
  --phone / --lan         Enable Tailscale/LAN phone access with Bearer token + terminal QR code
  --models-dir <dir>      Override shared weight cache (default: auto-reuse or ~/.qwen4_fast/models)
  --track <t>             auto|ud_iq4_xs|iq3_xxs
  --bench                 Run full 0-diff parity + step profile benchmark
  --skip-run              Install binary & weights only
  --force-upgrade         Force re-download & atomic upgrade of the latest prebuilt engine binary
  --build-from-source     Compile C++/CUDA IQ locally instead of using prebuilt GitHub Release
  --host / --port         Server bind host & port (default: 127.0.0.1:8080)
EOF
      exit 0 ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
  esac
done

echo ""
echo "=== qwen4_fast Setup ==="

# ----------------------------------------------------------------------------
# Helper: Isolated lightweight Python venv (tokenizers + jinja2 ONLY; no transformers/PyTorch!)
# ----------------------------------------------------------------------------
setup_python_env() {
  local sys_py="python3"
  if ! command -v "${sys_py}" >/dev/null 2>&1; then
    echo "ERROR: python3 is required. Please install Python 3.9+ first." >&2
    exit 1
  fi
  # Reuse repo .venv if already populated, else create ~/.qwen4_fast/venv
  local venv_dir="${HOME}/.qwen4_fast/venv"
  if [[ -x "./.venv/bin/python" ]] && "./.venv/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="./.venv/bin/python"
    return 0
  fi
  if [[ -x "${venv_dir}/bin/python" ]] && "${venv_dir}/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${venv_dir}/bin/python"
    return 0
  fi
  # If system python already has all packages, use it directly with zero pip wait
  if "${sys_py}" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${sys_py}"
    return 0
  fi
  mkdir -p "${HOME}/.qwen4_fast"
  if "${sys_py}" -m venv "${venv_dir}" 2>/dev/null && [[ -x "${venv_dir}/bin/python" ]]; then
    PY_BIN="${venv_dir}/bin/python"
    echo "  Installing lightweight tokenizer + fast Xet download deps into ${venv_dir} (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  else
    PY_BIN="${sys_py}"
    echo "  Installing lightweight tokenizer + fast Xet download deps (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary --user tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary --break-system-packages tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  fi
}

# ----------------------------------------------------------------------------
# Helpers: Release tag state, SHA-256 verification & atomic swap (.prev backup)
# ----------------------------------------------------------------------------
read_state_binary_tag() {
  python3 - "${STATE_FILE}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    sys.exit(0)
try:
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        val = d.get("binary_release_tag") or d.get("engine_version") or ""
        if isinstance(val, str):
            print(val.strip())
except Exception:
    pass
PY
}

write_state_binary_tag() {
  local tag="$1"
  python3 - "${STATE_FILE}" "${tag}" <<'PY'
import json, os, sys
from pathlib import Path
p = Path(sys.argv[1])
tag = sys.argv[2]
p.parent.mkdir(parents=True, exist_ok=True)
data = {}
if p.exists():
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}
data["binary_release_tag"] = tag
tmp = p.with_name(p.name + ".tmp")
tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, p)
PY
}

resolve_latest_release_tag() {
  if [[ -n "${QWEN4_RELEASE_TAG:-}" ]]; then
    echo "${QWEN4_RELEASE_TAG}"
    return 0
  fi
  local eff_url=""
  eff_url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
    --connect-timeout 5 --max-time 10 \
    "https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ "${eff_url}" == *"/releases/tag/"* ]]; then
    local tag="${eff_url##*/releases/tag/}"
    tag="${tag%%\?*}"
    tag="${tag%%#*}"
    if [[ -n "${tag}" ]]; then
      echo "${tag}"
      return 0
    fi
  fi
  local api_json=""
  api_json=$(curl -fsSL --connect-timeout 5 --max-time 10 \
    -H "Accept: application/vnd.github+json" -H "User-Agent: qwen4_fast" \
    "https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ -n "${api_json}" ]]; then
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(str(d.get("tag_name","")).strip())' "${api_json}" 2>/dev/null || true
  fi
}

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print tolower($1)}'
  else
    python3 - "${file}" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest().lower())
PY
  fi
}

verify_release_sha256() {
  local tag="$1"
  local asset_name="$2"
  local local_file="$3"
  local tmp_dir="$4"
  local sums_url
  if [[ -n "${tag}" ]]; then
    sums_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${tag}/SHA256SUMS.txt"
  else
    sums_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/SHA256SUMS.txt"
  fi
  local sums_file="${tmp_dir}/SHA256SUMS.txt"
  local http_code="000"
  http_code=$(curl -sSL --retry 2 --retry-delay 1 --connect-timeout 5 --max-time 20 \
    -o "${sums_file}" -w '%{http_code}' "${sums_url}" 2>/dev/null || echo "000")

  if [[ "${http_code}" == "404" ]]; then
    echo "  ⚠ Warning: release ${tag:-latest} lacks SHA256SUMS.txt (older release); skipping SHA-256 verification." >&2
    return 0
  fi
  if [[ "${http_code}" != "200" ]]; then
    echo "ERROR: Failed to fetch SHA256SUMS.txt from ${sums_url} (HTTP ${http_code}). Refusing unverified binary." >&2
    exit 1
  fi

  local expected=""
  expected=$(python3 - "${sums_file}" "${asset_name}" <<'PY'
import os, sys
sums_path, target = sys.argv[1], sys.argv[2]
with open(sums_path, "r", encoding="utf-8", errors="replace") as f:
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest = parts[0].strip().lower()
        fname = parts[1].strip().lstrip("*").strip()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            if fname == target or os.path.basename(fname) == target:
                print(digest)
                sys.exit(0)
PY
  )
  if [[ -z "${expected}" ]]; then
    echo "ERROR: SHA256SUMS.txt on release ${tag:-latest} does not contain an entry for ${asset_name}." >&2
    exit 1
  fi

  local actual
  actual=$(compute_sha256 "${local_file}")
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: SHA-256 checksum mismatch for ${asset_name}!" >&2
    echo "  Expected: ${expected}" >&2
    echo "  Actual  : ${actual}" >&2
    echo "  Refusing to install potentially corrupted or tampered binary." >&2
    exit 1
  fi
  echo "  ✓ SHA-256 verified (${actual:0:12}...)"
}

backup_existing_binary() {
  local bin="$1"
  if [[ -e "./${bin}" ]]; then
    cp -pf "./${bin}" "./${bin}.prev.tmp"
    mv -f "./${bin}.prev.tmp" "./${bin}.prev"
  fi
}

# --- CUDA runtime wheel fallback (kept standalone for CPU-only tests) ---
install_missing_cuda_runtime_wheels() {
  local target_bin="$1"
  local py_bin="$2"
  [[ -x "${target_bin}" ]] || return 0
  command -v ldd >/dev/null 2>&1 || return 0
  local ldd_out=""
  ldd_out="$(ldd "${target_bin}" 2>/dev/null || true)"
  if ! grep -qE 'lib(cublas|cublasLt|cudart).*not found' <<<"${ldd_out}"; then
    return 0
  fi
  # Match the wheel family to the library major the binary actually needs,
  # so an older CUDA 12 release selected via QWEN4_RELEASE_TAG still starts.
  local cuda_major=""
  if [[ "${ldd_out}" =~ libcublas\.so\.([0-9]+) ]]; then
    cuda_major="${BASH_REMATCH[1]}"
  elif [[ "${ldd_out}" =~ libcudart\.so\.([0-9]+) ]]; then
    cuda_major="${BASH_REMATCH[1]}"
  fi
  cuda_major="${cuda_major:-13}"
  local cublas_wheel="nvidia-cublas"
  local cudart_wheel="nvidia-cuda-runtime"
  if [[ "${cuda_major}" == "12" ]]; then
    cublas_wheel="nvidia-cublas-cu12"
    cudart_wheel="nvidia-cuda-runtime-cu12"
  fi
  echo "  Installing lightweight CUDA ${cuda_major} runtime wheels (${cublas_wheel}) into Python runtime..."
  "${py_bin}" -m pip install -q --prefer-binary "${cublas_wheel}" "${cudart_wheel}" 2>/dev/null || true
}
export_cuda_wheel_library_path() {
  local py_bin="$1"
  local dirs=""
  dirs="$("${py_bin}" -c '
import site
from pathlib import Path
try:
    roots = list(site.getsitepackages())
except Exception:
    roots = []
try:
    roots.append(site.getusersitepackages())
except Exception:
    pass
seen = []
for sp in roots:
    nv = Path(sp) / "nvidia"
    if nv.is_dir():
        for d in sorted(nv.glob("*/lib")):
            if d.is_dir() and str(d) not in seen:
                seen.append(str(d))
print(":".join(seen))
' 2>/dev/null || true)"
  [[ -n "${dirs}" ]] || return 0
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${dirs}:${LD_LIBRARY_PATH}"
  else
    export LD_LIBRARY_PATH="${dirs}"
  fi
}
# --- End CUDA runtime wheel fallback ---

install_prebuilt_archive() {
  local tag="$1"
  local asset_name="$2"
  local target_bin="$3"
  shift 3
  local expected_bins=("$@")

  local download_url
  if [[ -n "${tag}" ]]; then
    download_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${tag}/${asset_name}"
  else
    download_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/${asset_name}"
  fi

  UPGRADE_TMP_DIR="$(mktemp -d "${SCRIPT_DIR}/.qwen4_upgrade.XXXXXX")"
  local archive_path="${UPGRADE_TMP_DIR}/${asset_name}"
  local extract_dir="${UPGRADE_TMP_DIR}/extract"
  mkdir -p "${extract_dir}"

  if ! curl -fsSL --retry 2 --retry-delay 1 "${download_url}" -o "${archive_path}"; then
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  # Hard-fails (exit 1) on checksum mismatch; soft-warns only on HTTP 404 (older releases).
  verify_release_sha256 "${tag}" "${asset_name}" "${archive_path}" "${UPGRADE_TMP_DIR}"

  if ! tar -xzf "${archive_path}" -C "${extract_dir}" 2>/dev/null; then
    echo "ERROR: Failed to extract ${asset_name}." >&2
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  if [[ ! -f "${extract_dir}/${target_bin}" ]]; then
    echo "ERROR: Expected binary ${target_bin} not found inside ${asset_name}." >&2
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  local b
  for b in "${expected_bins[@]}"; do
    if [[ -f "${extract_dir}/${b}" ]]; then
      chmod +x "${extract_dir}/${b}"
      backup_existing_binary "${b}"
      mv -f "${extract_dir}/${b}" "./${b}"
    fi
  done

  rm -rf "${UPGRADE_TMP_DIR}"
  UPGRADE_TMP_DIR=""

  if [[ -n "${tag}" ]]; then
    write_state_binary_tag "${tag}"
  fi
  return 0
}

# ----------------------------------------------------------------------------
# Platform Detection (CUDA IQ only)
# ----------------------------------------------------------------------------
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "ERROR: Metal is disabled in this fork; use Linux or Windows CUDA IQ." >&2
  exit 1
fi
case "${TRACK}" in
  auto|ud_iq4_xs|iq3_xxs) ;;
  *) echo "ERROR: This fork supports only auto, ud_iq4_xs and iq3_xxs tracks." >&2; exit 1 ;;
esac
export PATH="/usr/local/cuda/bin:${PATH}"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. An NVIDIA CUDA GPU (8 GB+ VRAM) is required." >&2
  exit 1
fi
# Respect CUDA_VISIBLE_DEVICES; otherwise pick the highest-VRAM NVIDIA GPU
GPU_INFO=$(python3 - <<'PY'
import os, subprocess, sys
lines = subprocess.check_output(
  ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
  text=True
).strip().splitlines()
gpus = []
for ln in lines:
  p = [x.strip() for x in ln.split(",")]
  if len(p) >= 4:
      gpus.append((p[0], p[1], int(float(p[2])), p[3]))
# Fail closed for mixed hardware: selection and CUDA masks may identify different GPUs.
if not gpus or any(g[3] not in {"8.0", "8.6", "8.9", "9.0"} for g in gpus):
  sys.exit("ERROR: GPU configuration is not supported by this fork's installer "
           "(all detected GPUs must be sm_80/86/89/90). Existing installation is unchanged.")
cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
pick = None
if cvd and cvd not in ("all", "-1"):
  fid = cvd.split(",")[0].strip()
  pick = next((g for g in gpus if g[0] == fid), None)
if pick is None:
  pick = max(gpus, key=lambda g: (g[2], float(g[3])))
print(f"{pick[0]}|{pick[1]}|{pick[2]}|{pick[3]}")
PY
)
IFS='|' read -r GPU_IDX GPU_NAME VRAM_MB CC_RAW <<< "${GPU_INFO}"
CC_MAJOR=${CC_RAW%%.*}
CC_MINOR=${CC_RAW#*.}
SM_NUM="${CC_MAJOR}${CC_MINOR}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && "${GPU_IDX}" != "0" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
fi
echo "  Device : ${GPU_NAME} (${VRAM_MB} MiB VRAM · sm_${SM_NUM})"
if (( VRAM_MB < 7000 )); then
  echo "ERROR: Qwen4-35B-A3B requires at least 8 GB NVIDIA VRAM (detected ${VRAM_MB} MiB on ${GPU_NAME})." >&2
  exit 1
fi
if (( VRAM_MB < 11000 )); then
  echo "  8 GB GPU tier detected (${VRAM_MB} MiB): hot-VRAM/cold-UVA IQ3_XXS with 32K INT8 KV (32 GB+ system RAM recommended)."
fi
if [[ "$TRACK" == "auto" ]]; then
  if (( VRAM_MB >= 22000 )); then
    TRACK="ud_iq4_xs"
  else
    TRACK="iq3_xxs"
  fi
fi
SERVE_TRACK="${TRACK}"

# Resolve shared models directory immediately (auto-reuses existing ./models or ~/.qwen4_fast/models!)
RESOLVE_ARGS=(--track "${TRACK}" --resolve-only)
[[ -n "${MODELS_DIR}" ]] && RESOLVE_ARGS+=(--models-dir "${MODELS_DIR}")
RES_JSON=$(python3 tools/download_weights.py "${RESOLVE_ARGS[@]}")
MODELS_DIR=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["models_dir"])' "${RES_JSON}")
ALREADY_CACHED=$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["cached"] else "0")' "${RES_JSON}")
if [[ "${ALREADY_CACHED}" == "1" ]]; then
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (already downloaded ✓)"
else
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (shared across all projects)"
fi

# ----------------------------------------------------------------------------
# Step 1 (Up Front ~8s!): Collect client/project/phone choices & install CLI tool FIRST!
# ----------------------------------------------------------------------------
CHOICES_FILE=""
if (( SERVE == 1 )); then
  mkdir -p "${HOME}/.qwen4_fast"
  CHOICES_FILE="${HOME}/.qwen4_fast/pending_choices.json"
  COLLECT_ARGS=(--collect-choices "${CHOICES_FILE}" --harness "${HARNESS}")
  [[ -n "${PROJECT_NAME}" ]] && COLLECT_ARGS+=(--project "${PROJECT_NAME}")
  (( PHONE == 1 )) && COLLECT_ARGS+=(--phone)
  python3 tools/scaffold.py "${COLLECT_ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# Step 2: Lightweight Python deps + Verified Prebuilt Binary (with auto-upgrade & .prev swap)
# ----------------------------------------------------------------------------
echo ""
echo "[1/3] Setting up lightweight Python runtime & native engine binary..."
setup_python_env

INSTALLED_TAG="$(read_state_binary_tag)"

TARGET_BIN="qwen4_fast_iq"
ASSET_NAME="qwen4_fast-linux-x86_64.tar.gz"
HAS_PREBUILT_ARCH=0
[[ "$(uname -m)" == "x86_64" ]] && HAS_PREBUILT_ARCH=1

NEED_BIN=0
IS_UPGRADE=0
LATEST_TAG=""

if (( BUILD_FROM_SOURCE == 1 )); then
  NEED_BIN=1
elif [[ ! -x "./${TARGET_BIN}" ]]; then
  NEED_BIN=1
  if (( HAS_PREBUILT_ARCH == 1 )); then
    LATEST_TAG="$(resolve_latest_release_tag)"
  fi
elif (( HAS_PREBUILT_ARCH == 1 )); then
  LATEST_TAG="$(resolve_latest_release_tag)"
  if (( FORCE_UPGRADE == 1 )); then
    NEED_BIN=1
    IS_UPGRADE=1
    echo "  Forcing binary upgrade for ./${TARGET_BIN} (${INSTALLED_TAG:-untracked} -> ${LATEST_TAG:-latest})..."
  elif [[ -z "${LATEST_TAG}" ]]; then
    echo "  ✓ Reusing existing ./${TARGET_BIN}${INSTALLED_TAG:+ (${INSTALLED_TAG})} (offline / release check skipped)"
  elif [[ "${INSTALLED_TAG}" == "${LATEST_TAG}" ]]; then
    echo "  ✓ Up to date: ./${TARGET_BIN} (${INSTALLED_TAG})"
  else
    NEED_BIN=1
    IS_UPGRADE=1
    echo "  New release available for ./${TARGET_BIN}: ${INSTALLED_TAG:-untracked} -> ${LATEST_TAG}"
  fi
else
  echo "  ✓ Reusing existing ./${TARGET_BIN}${INSTALLED_TAG:+ (${INSTALLED_TAG})}"
fi

if (( NEED_BIN == 1 )); then
  GOT_BIN=0
  if (( BUILD_FROM_SOURCE == 0 && HAS_PREBUILT_ARCH == 1 )); then
    echo "  Fetching prebuilt Linux CUDA fatbin (${TARGET_BIN}, ${LATEST_TAG:-latest})..."
    if install_prebuilt_archive "${LATEST_TAG}" "${ASSET_NAME}" "${TARGET_BIN}" "qwen4_fast_iq"; then
      GOT_BIN=1
      if (( IS_UPGRADE == 1 )); then
        echo "  ✓ Upgraded ./${TARGET_BIN} -> ${LATEST_TAG:-latest} (previous binary backed up as ./${TARGET_BIN}.prev)"
      else
        echo "  ✓ Ready: ./${TARGET_BIN} (${LATEST_TAG:-latest}, prebuilt multi-arch CUDA)"
      fi
    elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 0 )); then
      echo "  ⚠ Could not download ${LATEST_TAG:-latest}; keeping existing ./${TARGET_BIN}." >&2
      GOT_BIN=1
    elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 1 )); then
      echo "ERROR: --force-upgrade requested, but failed to download ${ASSET_NAME}." >&2
      exit 1
    fi
  fi
  if (( GOT_BIN == 0 )); then
    if ! command -v nvcc >/dev/null 2>&1; then
      echo "ERROR: Prebuilt binary unavailable for $(uname -m) and nvcc not found. Install CUDA Toolkit 13.5+." >&2
      exit 1
    fi
    echo "  Compiling qwen4_fast_iq for sm_${SM_NUM}..."
    backup_existing_binary "qwen4_fast_iq"
    nvcc -O3 -std=c++17 -Icsrc --use_fast_math \
      -gencode "arch=compute_${SM_NUM},code=sm_${SM_NUM}" \
      csrc/engine_iq.cu -lcublas -o qwen4_fast_iq.new
    mv -f qwen4_fast_iq.new qwen4_fast_iq
    write_state_binary_tag "local-source"
  fi
fi

# Ensure CUDA runtime libraries are resolvable even without a system CUDA Toolkit
install_missing_cuda_runtime_wheels "./${TARGET_BIN}" "${PY_BIN}"
export_cuda_wheel_library_path "${PY_BIN}"

# ----------------------------------------------------------------------------
# Step 3: Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
# ----------------------------------------------------------------------------
echo ""
echo "[2/3] Checking & downloading pre-packed ${TRACK} weights..."
DL_ARGS=(--repo "${HF_REPO}" --track "${TRACK}" --models-dir "${MODELS_DIR}")
"${PY_BIN}" tools/download_weights.py "${DL_ARGS[@]}"

# Install convenient Day-2 `qwen4` CLI command
"${PY_BIN}" tools/scaffold.py --install-shim >/dev/null 2>&1 || true

# ----------------------------------------------------------------------------
# Step 4: Launch chosen harness (when --serve) OR run live-streaming parity bench!
# ----------------------------------------------------------------------------
if (( SERVE == 1 )); then
  echo ""
  echo "[3/3] Booting local server & launching your selected client..."
  APPLY_ARGS=(
    --models-dir "${MODELS_DIR}"
    --track "${SERVE_TRACK}"
    "${PREC_FLAG}"
    --host "${SERVE_HOST}"
    --port "${SERVE_PORT}"
  )
  [[ -n "${CHOICES_FILE}" && -f "${CHOICES_FILE}" ]] && APPLY_ARGS+=(--apply-choices "${CHOICES_FILE}")
  exec "${PY_BIN}" tools/scaffold.py "${APPLY_ARGS[@]}"
fi

if (( SKIP_RUN == 0 || RUN_BENCH == 1 )); then
  echo ""
  echo "[3/3] Running verification benchmark (streaming live output)..."
  EXTRA_ARGS=()
  if [[ "${TRACK}" == "ud_iq4_xs" ]]; then
    MODEL_FILE="${MODELS_DIR}/ud_iq4_xs/qwen4_ud_iq4xs.q4iq"
    if (( VRAM_MB >= 32000 )); then
      KV_MODE="bf16"
    else
      KV_MODE="int8"
    fi
  else
    MODEL_FILE="${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq"
    if (( VRAM_MB >= 22000 )); then
      KV_MODE="bf16"
      BENCH_SEQ=65536
    elif (( VRAM_MB >= 15000 )); then
      KV_MODE="int8"
      BENCH_SEQ=65536
    elif (( VRAM_MB >= 11000 )); then
      KV_MODE="int8"
      BENCH_SEQ=65536
      EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
      echo "  12 GB tier detected: enabling hot-VRAM expert profile (11.63 GiB VRAM)."
    else
      KV_MODE="int8"
      BENCH_SEQ=32768
      EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
      echo "  8 GB tier detected: enabling hot-VRAM/cold-UVA expert profile + 32K INT8 KV."
    fi
  fi
  "${PY_BIN}" tools/bench_iq_3090_4070.py \
    --bin ./qwen4_fast_iq \
    --model "${MODEL_FILE}" \
    --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
    --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
    --tokenizer "${MODELS_DIR}/tokenizer-compat" \
    --mode both --max-seq "${BENCH_SEQ:-65536}" --kv "${KV_MODE}" --profile-step \
    "${EXTRA_ARGS[@]}"

fi

echo ""
echo "=== Deploy complete! ==="
echo "Start coding (OpenCode / Browser Chat UI / Phone QR) anytime with:"
echo "  qwen4   (or: ${PY_BIN} tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track \"${SERVE_TRACK}\" ${PREC_FLAG} --port ${SERVE_PORT})"
