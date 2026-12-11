#!/usr/bin/env bash
# True 1-line installer for qwen4_fast + OpenCode (Linux CUDA IQ):
#   curl -fsSL https://raw.githubusercontent.com/santarinto/qwen4-fast-sm75/main/install.sh | bash
# Wrapped in main() so piped `curl | bash` is truncation-safe.

# Compare GitHub repository identities across the standard HTTPS/SSH clone URLs.
repo_identity() {
  local url="$1"
  case "$url" in
    https://github.com/*) url="${url#https://github.com/}" ;;
    git@github.com:*) url="${url#git@github.com:}" ;;
    ssh://git@github.com/*) url="${url#ssh://git@github.com/}" ;;
    *) printf '%s\n' "$url"; return ;;
  esac
  url="${url%/}"
  url="${url%.git}"
  printf 'github.com/%s\n' "$url" | tr '[:upper:]' '[:lower:]'
}

main() {
  set -euo pipefail

  local repo_url="${QWEN4_REPO_URL:-https://github.com/santarinto/qwen4-fast-sm75.git}"
  local install_dir="${QWEN4_DIR:-${HOME}/qwen4_fast}"

  echo ""
  echo "=== qwen4_fast 1-Line Installer ==="

  if ! command -v git >/dev/null 2>&1; then
    echo "ERROR: git is required. Install git and re-run." >&2
    exit 1
  fi

  if [[ -d "${install_dir}/.git" ]]; then
    local branch tracking_remote tracking_url
    branch="$(git -C "${install_dir}" symbolic-ref --quiet --short HEAD)" || {
      echo "ERROR: Existing checkout has no current branch. No deployment was started." >&2; exit 1;
    }
    tracking_remote="$(git -C "${install_dir}" config --get "branch.${branch}.remote")" || tracking_remote=""
    tracking_url="$(git -C "${install_dir}" remote get-url "${tracking_remote}" 2>/dev/null)" || tracking_url=""
    if [[ -z "$tracking_url" || "$(repo_identity "$tracking_url")" != "$(repo_identity "$repo_url")" ]]; then
      echo "ERROR: Existing checkout does not track the requested repository. Use a separate QWEN4_DIR or configure tracking explicitly. No deployment was started." >&2
      exit 1
    fi
    echo "  Updating verified existing install in ${install_dir}..."
    if ! git -C "${install_dir}" pull --ff-only -q "$tracking_remote" 2>/dev/null; then
      echo "ERROR: Could not update the verified checkout. No deployment was started." >&2
      exit 1
    fi
  else
    echo "  Cloning qwen4_fast into ${install_dir}..."
    git clone --depth 1 -q "${repo_url}" "${install_dir}"
  fi

  cd "${install_dir}"

  # Reattach controlling terminal when invoked via `curl ... | bash` so interactive setup & OpenCode TUI work cleanly!
  if [[ ! -t 0 ]] && [[ -r /dev/tty ]]; then
    exec bash deploy.sh --serve "$@" </dev/tty
  else
    exec bash deploy.sh --serve "$@"
  fi
}

main "$@"
