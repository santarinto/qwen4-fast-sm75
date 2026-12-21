#!/usr/bin/env bash
# Set GLM_MODEL_DIR to the directory containing the three S24 shards.
set -euo pipefail
cd -- "$(dirname -- "$0")"
lock="${GPU_LOCK:-gpu-lock}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

idle() {
    local jobs apps stats
    jobs=$(ps -eo args=) || return 1
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    stats=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    printf 'GPU index, MiB, utilization %%\n%s\n' "$stats" >&2
    # A compile-only wrapper may have "bench" in its parent directory.
    # Keep checking the command, the arguments and all other processes.
    jobs=$(sed -E 's@/[[:alnum:]_-]+-bench/[[:alpha:]]+[0-9]+/run_build[.]sh@/run_build.sh@g' <<<"$jobs") || return 1
    if grep -Eiq 'deepseek|ds[_-]?v?4|bench(mark)?' <<<"$jobs"; then
        echo "DeepSeek or benchmark process detected" >&2
        return 1
    fi
    [[ -z "$apps" ]] && awk -F, '
        !/^[01], *0, *0$/ {bad=1}
        END {exit (bad || NR != 2)}
    ' <<<"$stats"
}

if [[ ${1:-} != --locked ]]; then
    status=$("$lock" status)
    printf '%s\n' "$status" | grep -E '^(Status:|  label:)' >&2
    if ! grep -q '^Status: FREE' <<<"$status" || ! idle; then
        echo "Skipping GPU sanity" >&2
        exit 75
    fi
    # A recurrent case includes four independent full prefills and one live sequence.
    timeout=60
    if [[ ${GLM_BLOCK:-0} == recurrent ]]; then timeout=300; fi
    exec "$lock" run --maintenance never --label q4sm82-glm0 --timeout "$timeout" -- bash "$PWD/sanity.sh" --locked
fi

status=$("$lock" status)
grep -qx "  child_pid: $$" <<<"$status" || exit 75
idle || exit 75
set --
case "${GLM_BLOCK:-0}" in
    0) driver=parity.py ;;
    3) driver=block3.py ;;
    q8) driver=q8.py ;;
    step2) driver=decode.py ;;
    recurrent) driver=recurrent.py ; set -- --prompt "${GLM_PROMPT:?set GLM_PROMPT to code or text}" ;;
    trunk) driver=q8.py ; set -- --trunk ;;
    *) exit 64 ;;
esac
exec "${PYTHON:-python3}" "$driver" --cuda "$@" "${GLM_MODEL_DIR:?set GLM_MODEL_DIR}"/*.gguf
