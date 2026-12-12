#!/usr/bin/env bash
# Run on a reserved TU102. Raw output can contain private model paths.
set -euo pipefail
umask 077
: "${MODEL:?Set MODEL to the packed UD-IQ4_XS target}" "${PLE:?Set PLE to its embedding GGUF}" "${DFLASH:?Set DFLASH to the matching drafter}"
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
cleanup() {
    if (($1 == 0)); then rm -rf "$work"
    else echo "Stand check failed. Private diagnostics retained in $work" >&2
    fi
}
trap 'cleanup "$?"' EXIT
export Q4SM_IQ_MATMUL_MODE=${Q4SM_IQ_MATMUL_MODE:-s8tc} Q4SM_PF_CHUNK=64
args=(--model "$MODEL" --ple-gguf "$PLE" --kv int8 --max-seq 65536 --temp 0 --stop-ids -1 --max-new 33)
spec=(--mode dflash2 --dflash "$DFLASH")
for v in 0 1; do
    "${NVCC:-nvcc}" -arch=sm_75 -std=c++17 -O3 --use_fast_math -I"$root/csrc" \
        -DQ4SM_SM75_IQ4XS_OPT=$v "$root/csrc/engine_iq.cu" -lcublas -o "$work/bin$v"
done
python3 - "$root/tests/sm75_s1_prompts.json" > "$work/ids" <<'PY'
import json, sys
for p in json.load(open(sys.argv[1])):
    print(','.join(map(str, p['ids'])))
for n in (64, 65, 2049, 2116):
    print(','.join(str(198 + (31*i+n)%8192) for i in range(n)))
PY
# Select the 65-token fixture: a full prefill chunk and a tail.
tail -3 "$work/ids" | head -1 > "$work/logit_ids"
rows=$(wc -l < "$work/ids")
profile() {
    grep -Fq 'Ready! max_seq=65536 (INT8 KV,' "$1"
    grep -Eq '^Experts resident: ([1-9][0-9]*)/\1 ' "$1"
}
tokens() {
    profile "$1"
    sed -n "s/^ALL_${2}_IDS://p" "$1" > "$work/tokens"
    awk -F, -v n="$rows" 'NF!=33 || !/^[0-9]+(,[0-9]+)*$/ {bad=1} END {exit bad || NR!=n}' "$work/tokens"
}
for v in 0 1; do
    bin="$work/bin$v"
    "$bin" "${args[@]}" --mode nospec --ids-file "$work/logit_ids" --dump-logits "$work/logits$v" > "$work/dump"
    profile "$work/dump"
    python3 - "$work/logits$v" <<'PYLOGITS'
import struct, sys
from pathlib import Path
p = Path(sys.argv[1])
with p.open('rb') as f:
    if (struct.unpack('<4I', f.read(16)) != (0x474c3451, 65, 248320, 16)
            or p.stat().st_size != 16+65*248320*2):
        sys.exit('Incomplete FP16 prompt logits')
PYLOGITS
    if ((v)); then cmp "$work/logits0" "$work/logits1"; fi
    "$bin" "${args[@]}" --mode nospec --ids-file "$work/ids" > "$work/out"
    tokens "$work/out" NOSPEC
    if ((v)); then cmp "$work/ref" "$work/tokens"; else cp "$work/tokens" "$work/ref"; fi
    for eager in 0 1; do
        export Q4SM_SM75_EAGER_VERIFY=$eager
        path=graphed; if ((eager)); then path=eager; fi
        for tool in plain memcheck racecheck synccheck; do
            echo "Checking variant=$v path=$path tool=$tool" >&2
            prefix=()
            if [[ $tool != plain ]]; then
                : > "$work/check"
                prefix=(compute-sanitizer --tool "$tool" --error-exitcode 3 --log-file "$work/check")
            fi
            "${prefix[@]}" "$bin" "${args[@]}" "${spec[@]}" --ids-file "$work/ids" > "$work/out"
            grep -Fxq "sm_75 linear verify/commit: $path" "$work/out"
            if [[ $tool == racecheck ]]; then
                grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$work/check"
            elif [[ $tool != plain ]]; then
                grep -Fq 'ERROR SUMMARY: 0 errors' "$work/check"
            fi
            tokens "$work/out" DFLASH2
            cmp "$work/ref" "$work/tokens"
            sed -nE 's/^\[DFLASH2\].*avg_accept=([0-9.]+).*/\1/p' "$work/out" > "$work/accept"
            awk -v n="$rows" '$1<1 || $1>8 {bad=1} END {exit bad || NR!=n}' "$work/accept"
            if [[ ! -e $work/ref_accept ]]; then cp "$work/accept" "$work/ref_accept"; fi
            cmp "$work/ref_accept" "$work/accept"
        done
    done
done
# Fresh processes; warm the model with a duplicate of the first prompt.
{ head -1 "$work/ids"; cat "$work/ids"; } > "$work/bench"
export Q4SM_SM75_EAGER_VERIFY=0
for pair in 1 2 3 4 5 6; do
    order=(0 1); if ((pair % 2 == 0)); then order=(1 0); fi
    for mode in nospec dflash2; do
        flags=(--mode nospec); if [[ $mode == dflash2 ]]; then flags=("${spec[@]}"); fi
        for v in "${order[@]}"; do
            "$work/bin$v" "${args[@]}" "${flags[@]}" --ids-file "$work/bench" > "$work/out"
            profile "$work/out"
            echo "pair=$pair variant=$v mode=$mode"
            python3 - "$work/out" "$mode" "$rows" <<'PYMETRICS'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
mode = sys.argv[2].upper()
pattern = (rf'^\[{mode}\] +33 tokens \| ([\d.]+) tok/s \| '
           + (r'avg_accept=([\d.]+) \| ' if mode == 'DFLASH2' else '')
           + r'prefill=([\d.]+) tok/s')
matches = re.findall(pattern, text, re.M)
if len(matches) != int(sys.argv[3]) + 1:
    sys.exit('Incomplete benchmark rows')
for prompt, row in enumerate(matches[1:]):
    if not all(float(x) > 0 for x in row):
        sys.exit('Invalid benchmark rate')
    result = f'prompt={prompt} decode_tok_s={row[0]} prefill_tok_s={row[-1]}'
    if mode == 'DFLASH2':
        # The anchor is emitted before verification. T is clipped to the
        # remaining budget. Each step emits one target token plus its matches.
        steps = [i for i in range(4, 33) if f'{32/i:.3f}' == row[1]]
        if len(steps) != 1:
            sys.exit('Inconsistent acceptance statistics')
        result += f' avg_accept={row[1]} verify_steps={steps[0]} accepted_draft_tokens={32-steps[0]}'
    print(result)
PYMETRICS
        done
    done
done
