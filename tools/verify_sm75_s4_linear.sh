#!/usr/bin/env bash
# Gate A on a reserved Turing GPU. Pass "build" to compile in scratch.
set -euo pipefail
# This check parses debug status lines and tests the fixed width-8 linear policy.
export Q4SM_DEBUG=1
export Q4SM_SM75_VERIFY_T=8
engine=${1:?Usage: verify_sm75_s4_linear.sh ENGINE_OR_build MODEL PLE_GGUF DFLASH}
args=(--model "${2:?missing model}" --ple-gguf "${3:?missing PLE}" --kv bf16
      --max-seq 4096 --max-new 33 --temp 0 --stop-ids -1)
df=(--mode dflash2 --dflash "${4:?missing drafter}")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $engine == build ]]; then
    src=$root/csrc
    engine=$scratch/engine
    "${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -arch=sm_75 -I"$src" "$src/engine_iq.cu" -lcublas -o "$engine"
fi
python3 - "$scratch/ids" "$root/tests/sm75_s1_prompts.json" <<'PY'
import json, sys
from pathlib import Path
with open(sys.argv[1], 'w') as f:
    for prompt in json.loads(Path(sys.argv[2]).read_text()):
        print(','.join(map(str, prompt['ids'])), file=f)
    for n in (2049, 2052, 2116):
        print(','.join(str(198+(31*i+n)%8192) for i in range(n)), file=f)
PY
head -1 "$scratch/ids" > "$scratch/short"
run() { "$engine" "${args[@]}" "$@"; }
run --mode nospec --ids-file "$scratch/ids" > "$scratch/ref"
rows() { sed -n "s/^ALL_${2}_IDS://p" "$1"; }
rows "$scratch/ref" NOSPEC > "$scratch/expected"
awk -F, 'NF!=33 || /[^0-9,]/ {exit 1} END {if(NR!=6) exit 1}' "$scratch/expected"
for eager in 1 0; do
    export Q4SM_SM75_EAGER_VERIFY=$eager
    run "${df[@]}" --ids-file "$scratch/ids" > "$scratch/df"
    path=graphed
    if [[ $eager == 1 ]]; then path=eager; fi
    grep -Fxq "sm_75 linear verify/commit: $path" "$scratch/df"
    diff -u "$scratch/expected" <(rows "$scratch/df" DFLASH2)
    # Four full blocks would yield exactly 32 decode tokens. More steps on
    # a short prompt proves we continued from a partially accepted block.
    python3 - "$scratch/df" <<'PYMETRICS'
import re, sys
from pathlib import Path
metrics = re.findall(r'^\[DFLASH2\] 33 tokens \| ([\d.]+) tok/s \| avg_accept=([\d.]+)', Path(sys.argv[1]).read_text(), re.M)
if len(metrics) != 6 or not all(float(rate) > 0 and 1 <= float(avg) <= 8 for rate, avg in metrics):
    sys.exit("Incomplete throughput or acceptance report")
if all(float(avg) == 8 for _, avg in metrics[:3]):
    sys.exit("Short prompts did not exercise partial acceptance; add a rollback fixture")
PYMETRICS
    echo "$path: 0 greedy token mismatches"
    sed -n '/^\[DFLASH2\]/s/ | first 16 ids:.*//p' "$scratch/df"
done
# Stop after the anchor, using the first different token in the serial oracle.
stop=$(awk -F, 'NR==1 {for(i=2;i<=NF;i++) if($i!=$1){print $i;exit}}' "$scratch/expected")
[[ -n $stop ]] || { echo "Stop fixture needs two distinct tokens" >&2; exit 1; }
awk -v stop="$stop" -F, 'NR==1 {for(i=1;i<=NF;i++){printf "%s%s",i==1?"":",",$i;if($i==stop)break};print ""}' "$scratch/expected" > "$scratch/prefix"
run "${df[@]}" --stop-ids "$stop" --ids-file "$scratch/short" > "$scratch/stop"
diff -u "$scratch/prefix" <(rows "$scratch/stop" DFLASH2)
sample=(--temp 0.8 --top-k 32 --top-p 0.9 --seed 41 --ids-file "$scratch/short")
run --mode nospec "${sample[@]}" > "$scratch/s0"
run "${df[@]}" "${sample[@]}" > "$scratch/s1"
rows "$scratch/s0" NOSPEC > "$scratch/sampled"
awk -F, 'NF!=33 || /[^0-9,]/ {exit 1} END {if(NR!=1) exit 1}' "$scratch/sampled"
diff -u "$scratch/sampled" <(rows "$scratch/s1" DFLASH2)
compute-sanitizer --tool memcheck --padding 32 --error-exitcode 3 --log-file "$scratch/memcheck" \
    "$engine" "${args[@]}" "${df[@]}" --ids-file "$scratch/ids" > "$scratch/checked"
grep -F 'ERROR SUMMARY: 0 errors' "$scratch/memcheck"
# A clean ERROR SUMMARY alone is not enough: the sanitizer run must also
# reproduce the oracle tokens and the plain graphed run's acceptance
# statistics on every prompt (padding/timing must not change results).
rows "$scratch/checked" DFLASH2 > "$scratch/checked_ids"
diff -u "$scratch/expected" "$scratch/checked_ids"
python3 - "$scratch/df" "$scratch/checked" <<'PYMEMCHECK'
import re, sys
from pathlib import Path

def accepts(path):
    text = Path(path).read_text()
    return [float(x) for x in re.findall(r'avg_accept=([\d.]+)', text)]

want, got = accepts(sys.argv[1]), accepts(sys.argv[2])
if not want or want != got:
    sys.exit(f"Memcheck avg_accept drift: plain={want} memcheck={got}")
PYMEMCHECK
echo "memcheck: 0 greedy token mismatches, avg_accept matches plain graphed run"
