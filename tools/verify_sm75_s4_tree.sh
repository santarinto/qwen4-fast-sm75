#!/usr/bin/env bash
# Phase 2a stand gate: bounded suffix lookup with DFlash2 fallback on sm_75.
set -euo pipefail
# This check parses graph-status diagnostics, which are opt-in via Q4SM_DEBUG.
export Q4SM_DEBUG=1
engine=${1:?Usage: verify_sm75_s4_tree.sh ENGINE_OR_build MODEL PLE_GGUF DFLASH [EXTRA_IDS_FILE]}
args=(--model "${2:?missing model}" --ple-gguf "${3:?missing PLE}" --kv bf16
      --max-seq 4096 --max-new 33 --temp 0 --stop-ids -1)
draft=(--dflash "${4:?missing drafter}")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $engine == build ]]; then
    for sm in 75 80; do
        bin=$scratch/engine-sm$sm
        "${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -arch="sm_$sm" -I"$root/csrc" \
            -Xptxas=-v,-warn-spills "$root/csrc/engine_iq.cu" -lcublas -o "$bin" > "$bin.ptxas" 2>&1 ||
            { cat "$bin.ptxas"; exit 1; }
        python3 "$root/tools/check_ptxas_spills.py" "$bin.ptxas"
        "${CUOBJDUMP:-cuobjdump}" --dump-resource-usage "$bin" > "$bin.resources"
        python3 - "$bin.resources" <<'PY'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
for field in ("STACK", "LOCAL"):
    values = re.findall(rf"\b{field}:\s*(\d+)", text)
    if not values or any(int(v) for v in values):
        sys.exit(f"Missing or nonzero {field} in {sys.argv[1]}")
PY
        echo "sm_$sm: stack, local memory and spills are zero"
    done
    engine=$scratch/engine-sm75
fi
python3 - "$root/tests/sm75_s1_prompts.json" "${5:-}" > "$scratch/ids" <<'PY'
import json, sys
from pathlib import Path
prompts = [p["ids"] for p in json.loads(Path(sys.argv[1]).read_text())]
prompts += [[198 + (31*i+n)%8192 for i in range(n)] for n in (2049, 2052, 2116)]
# Periodic context plus a truncated final repeat to invite suffix acceptance.
unit = prompts[1][3:12]
prompts += [unit * repeats + unit[:tail] for repeats in (5, 228) for tail in (3, 7)]
if sys.argv[2]:
    prompts += [list(map(int, line.split(","))) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
for p in prompts:
    if not 4 <= len(p) <= 4047 or any(t < 0 for t in p):
        sys.exit("Expected 4–4047 nonnegative IDs per prompt")
    print(*p, sep=",")
print(*(unit * (4093 // len(unit)) + unit[:4093 % len(unit)]), sep=",")
PY

run() { "$engine" "${args[@]}" "$@"; }
rows() { sed -n "s/^ALL_${2}_IDS://p" "$1"; }
export Q4SM_SM75_TRACE_VERIFY=1
run --mode nospec --ids-file "$scratch/ids" > "$scratch/ref"
rows "$scratch/ref" NOSPEC > "$scratch/expected"
awk -F, '
    NR==FNR {want[FNR]=(4096-NF < 33 ? 4096-NF : 33); n=FNR; next}
    NF!=want[FNR] || /[^0-9,]/ {exit 1}
    END {if (NR!=n*2) exit 1}
' "$scratch/ids" "$scratch/expected"
sanitize() {
    local tool=$1 log=$2
    shift 2
    local opts=()
    if [[ $tool == memcheck ]]; then opts=(--padding 32); fi
    compute-sanitizer --tool "$tool" "${opts[@]}" --error-exitcode 3 --log-file "$log" \
        "$engine" "${args[@]}" "$@" || { cat "$log" >&2; return 1; }
    if [[ $tool == racecheck ]]; then
        grep -F 'RACECHECK SUMMARY: 0 hazards' "$log" >&2
    else
        grep -F 'ERROR SUMMARY: 0 errors' "$log" >&2
    fi
}

for eager in 0 1; do
    export Q4SM_SM75_EAGER_VERIFY=$eager
    path=graphed
    if [[ $eager == 1 ]]; then path=eager; fi
    for mode in dflash2 hybrid; do
        spec=("${draft[@]}" --mode "$mode" --ids-file "$scratch/ids")
        plain=$scratch/$mode.$eager
        run "${spec[@]}" > "$plain"
        grep -Fxq "sm_75 linear verify/commit: $path" "$plain"
        diff -u "$scratch/expected" <(rows "$plain" DFLASH2)
        sanitize memcheck "$scratch/memcheck" "${spec[@]}" > "$scratch/checked"
        diff -u "$scratch/expected" <(rows "$scratch/checked" DFLASH2)
        diff -u <(sed -n '/^SM75_VERIFY /p' "$plain") <(sed -n '/^SM75_VERIFY /p' "$scratch/checked")
        echo "$mode $path: 0 greedy mismatches, including under memcheck"
        sed -n '/^\[\(DFLASH2\|HYBRID\)\]/s/ | first 16 ids:.*//p' "$plain"
    done
done
for mode in dflash2 hybrid; do
    diff -u <(sed -n '/^SM75_VERIFY /p' "$scratch/$mode.0") <(sed -n '/^SM75_VERIFY /p' "$scratch/$mode.1")
done

# Pick a stop that cuts a suffix block that would otherwise commit more rows.
# Independently require a partial suffix acceptance followed by another verify.
python3 - "$scratch" <<'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
trace = re.compile(r"^SM75_VERIFY source=(\w+) pos=(\d+) eligible=(\d+) commit=(\d+) stop=(\d+)$", re.M)
prompts = (p / "ids").read_text().splitlines()
outputs = (p / "expected").read_text().splitlines()
blocks = (p / "hybrid.0").read_text().split("=== PROMPT_IDX ")[1:]
assert len(prompts) == len(outputs) == len(blocks)
stopped = rollback = False
for prompt, output, block in zip(prompts, outputs, blocks):
    ids = output.split(",")
    pos = len(prompt.split(","))
    offset = 1  # The first token is emitted by prefill.
    steps = trace.findall(block)
    for j, (source, base, eligible, commit, stop) in enumerate(steps):
        base, eligible, commit, stop = map(int, (base, eligible, commit, stop))
        assert base == pos + offset - 1 and 1 <= commit <= eligible <= min(8, len(ids)-offset, 4095-base) and stop == 0
        assert base >= 2051 or base + eligible <= 2051
        if source == "suffix" and len(ids) == 33:
            if not rollback and 1 < commit < eligible and j+1 < len(steps):
                # Rebuild the prefix from scratch and predict the token after the rejection.
                (p / "replay").write_text(prompt + "," + ",".join(ids[:offset+commit]) + "\n")
                (p / "next").write_text(ids[offset+commit] + "\n")
                rollback = True
            if not stopped and commit >= 2 and ids[offset] not in ids[:offset]:
                (p / "stop_ids").write_text(prompt + "\n")
                (p / "stop_prefix").write_text(",".join(ids[:offset+1]) + "\n")
                (p / "stop_pos").write_text(f"{base}\n")
                stopped = True
        offset += commit
    assert offset == len(ids), "Trace must cover every emitted token after prefill"
if not (stopped and rollback):
    sys.exit("Suffix stop/rollback coverage missing; add model-specific copy/edit prompts via EXTRA_IDS_FILE")
PY
run --mode nospec --max-new 1 --ids-file "$scratch/replay" > "$scratch/rebuilt"
diff -u "$scratch/next" <(rows "$scratch/rebuilt" NOSPEC)
stop=$(sed 's/.*,//' "$scratch/stop_prefix")
stop_pos=$(cat "$scratch/stop_pos")
for eager in 0 1; do
    export Q4SM_SM75_EAGER_VERIFY=$eager
    run "${draft[@]}" --mode hybrid --ids-file "$scratch/stop_ids" --stop-ids "$stop" > "$scratch/stopped"
    diff -u "$scratch/stop_prefix" <(rows "$scratch/stopped" DFLASH2)
    grep -Eq "^SM75_VERIFY source=suffix pos=$stop_pos eligible=[2-8] commit=1 stop=1$" "$scratch/stopped"
done
echo "Suffix rollback, fresh prefix replay and in-block stop: passed"

# Reuse one process across requests, applying the same seed and filters to all modes.
for eager in 0 1; do
    export Q4SM_SM75_EAGER_VERIFY=$eager
    python3 - "$scratch/stop_ids" > "$scratch/requests" <<'PY'
import sys
from pathlib import Path
prompt = Path(sys.argv[1]).read_text().strip()
for seed in range(41, 49):
    for temp, top_p, top_k in ((0.8, 0.9, 32), (1.1, 1.0, 64), (0.6, 0.7, 1)):
        for mode in ("nospec", "dflash2", "hybrid"):
            print("GEN_S", mode, 33, temp, top_p, top_k, seed, -1, prompt)
PY
    run "${draft[@]}" --allow-sampling --serve-stdin < "$scratch/requests" > "$scratch/samples.$eager"
    python3 - "$scratch/samples.$eager" <<'PY'
import sys
from pathlib import Path
rows, tokens = [], []
suffix = sampled_suffix = False
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith("T "):
        tokens.extend(map(int, line[2:].split(",")))
    elif line.startswith("SM75_VERIFY source=suffix "):
        suffix = True
    elif line.startswith("ERR "):
        sys.exit(line)
    elif line.startswith("DONE "):
        assert int(line.split()[1]) == len(tokens) == 33
        if len(rows) % 3 == 2:
            sampled_suffix |= suffix
        rows.append(tokens)
        suffix = False
        tokens = []
assert len(rows) == 72 and not tokens
assert sampled_suffix, "No sampled hybrid request exercised suffix verification"
for i in range(0, len(rows), 3):
    assert rows[i] == rows[i+1] == rows[i+2], f"Sampled sequence differs for case {i//3}"
PY
done
diff -u <(sed -n '/^T /p' "$scratch/samples.0" | cut -c3- | tr '\n' ',') \
    <(sed -n '/^T /p' "$scratch/samples.1" | cut -c3- | tr '\n' ',')
echo "Sampled token parity and request reset: passed"

# No device kernels are added here. Optionally audit the reused kernels on a
# known suffix fixture; make this mandatory if a later increment adds kernels.
if [[ ${Q4SM_SM75_SYNC_AUDIT:-0} == 1 ]]; then
    export Q4SM_SM75_EAGER_VERIFY=0
    for tool in racecheck synccheck; do
        sanitize "$tool" "$scratch/$tool" "${draft[@]}" --mode hybrid \
            --ids-file "$scratch/stop_ids" --stop-ids "$stop" > "$scratch/audited"
        diff -u "$scratch/stop_prefix" <(rows "$scratch/audited" DFLASH2)
        grep -Eq "^SM75_VERIFY source=suffix pos=$stop_pos eligible=[2-8] commit=1 stop=1$" "$scratch/audited"
        echo "$tool: passed with matching token IDs"
    done
fi
