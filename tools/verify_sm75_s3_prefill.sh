#!/usr/bin/env bash
# Run on one reserved sm_75 GPU. Private logs and logits stay in temporary storage.
# Independence (Q4SM-41 F2): the reference case runs the serial path
# (Q4SM_MOE_MERGE=0, PF_CHUNK=1, merged windows impossible); the candidates
# run merged windows (merge 4/8, chunk 64). Each engine prefill prints one
# [merge] line with the actual merged-window count, and this script asserts
# reference=0 windows and candidates>0 (also for the dump runs), so a PASS
# cannot silently come from both sides taking -- or both skipping -- the
# merged path. Logits are dumped through the same prefill() (merged-window
# grouping included), never through a private forward loop. Dump prompts
# span 255..513 so FULL merge windows (512 rows = 8x64) are compared, not
# only tiny slices (P1-2).
set -euo pipefail
# The verifier parses merged-arena diagnostics, which are opt-in via Q4SM_DEBUG.
export Q4SM_DEBUG=1
engine=${1:?Usage: verify_sm75_s3_prefill.sh ENGINE MODEL PLE_GGUF}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
args=(--model "${2:?missing model}" --ple-gguf "${3:?missing PLE}" --mode nospec
      --kv bf16 --max-seq 4096 --temp 0 --stop-ids -1 --max-new 8)
export Q4SM_IQ_MATMUL_MODE="${Q4SM_IQ_MATMUL_MODE:-auto}"
python3 - "$scratch" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
lines = [','.join(str(198 + (31*i + n) % 8192) for i in range(n)) + '\n'
         for n in (1, 7, 8, 16, 63, 64, 65, 129, 2050, 2051, 2052, 2116)]
(root / 'ids').write_text(''.join(lines))
dump_lengths = (1, 7, 8, 16, 63, 64, 65, 129, 255, 256, 257, 511, 512, 513)
dump_lines = [','.join(str(198 + (31*i + n) % 8192) for i in range(n)) + '\n' for n in dump_lengths]
(root / 'dump_ids').write_text(''.join(dump_lines))
(root / 'memcheck_ids').write_text(''.join(lines[:8] + lines[-1:]))
PY

merged_windows() { grep -o 'windows=[0-9]*' "$1" | cut -d= -f2 | awk '{s += $1} END {print s + 0}'; }

run_case() {
    local name="$1" chunk="$2" merge="$3"
    Q4SM_PF_CHUNK=$chunk Q4SM_MOE_MERGE=$merge "$engine" "${args[@]}" \
        --ids-file "$scratch/ids" >"$scratch/run.$name" 2>&1
    grep -Fxq "sm_75 S3: pf_chunk=$chunk mode=$Q4SM_IQ_MATMUL_MODE, nospec, no WY/drafter." "$scratch/run.$name"
    # Stile-aware assertions: some packs contain a non-stile MoE layer
    # (e.g. one IQ1_M GU expert type), which legitimately disables the
    # merged arena for the whole pack (engine init prints
    # "merged-slice arena skipped (stile_ok=0"). That must be loud, not
    # silent: candidates then assert windows==0 explicitly and the gate
    # degrades to chunking parity (still catches the merge_slices
    # downgrade via the [merge] lines in the python check below).
    local wins stile
    wins=$(merged_windows "$scratch/run.$name")
    if grep -q "merged-slice arena skipped (stile_ok=0" "$scratch/run.$name"; then stile=0
    elif grep -q "merged-slice MoE: windows of up to" "$scratch/run.$name"; then stile=1
    else stile=unknown; fi
    if [[ $name == ref ]]; then
        [[ $wins == 0 ]] || { echo "reference unexpectedly merged (windows=$wins)" >&2; exit 1; }
    elif [[ $stile == 1 ]]; then
        (( wins > 0 )) || { echo "candidate $name did not take merged path (windows=$wins)" >&2; exit 1; }
    elif [[ $stile == 0 ]]; then
        [[ $wins == 0 ]] || { echo "candidate $name merged despite stile_ok=0 (windows=$wins)" >&2; exit 1; }
        echo "$name: merged unavailable (stile_ok=0): chunking parity only"
    else
        echo "FAIL: $name no merged-slice init evidence in run log" >&2; exit 1
    fi
    echo "$name: merged windows=$wins stile_ok=$stile"
    Q4SM_PF_CHUNK=$chunk Q4SM_MOE_MERGE=$merge "$engine" "${args[@]}" \
        --ids-file "$scratch/dump_ids" --dump-logits "$scratch/logits.$name" >"$scratch/dump.$name" 2>&1
    wins=$(merged_windows "$scratch/dump.$name")
    if grep -q "merged-slice arena skipped (stile_ok=0" "$scratch/dump.$name"; then stile=0
    elif grep -q "merged-slice MoE: windows of up to" "$scratch/dump.$name"; then stile=1
    else stile=unknown; fi
    if [[ $name == ref ]]; then
        [[ $wins == 0 ]] || { echo "reference dump unexpectedly merged (windows=$wins)" >&2; exit 1; }
    elif [[ $stile == 1 ]]; then
        (( wins > 0 )) || { echo "candidate $name dump did not take merged path (windows=$wins)" >&2; exit 1; }
    elif [[ $stile == 0 ]]; then
        [[ $wins == 0 ]] || { echo "candidate $name dump merged despite stile_ok=0 (windows=$wins)" >&2; exit 1; }
        echo "$name dump: merged unavailable (stile_ok=0): chunking parity only"
    else
        echo "FAIL: $name dump no merged-slice init evidence in dump log" >&2; exit 1
    fi
    echo "$name dump: merged windows=$wins stile_ok=$stile"
}

run_case ref 1 0
run_case cand4 64 4
run_case cand8 64 8

python3 - "$scratch" <<'PY'
from pathlib import Path
import re, struct, sys
import numpy as np

root = Path(sys.argv[1])
def prompt_lengths(name):
    return [row.count(',') + 1 for row in (root / name).read_text().splitlines()]

lengths = prompt_lengths('ids')
short_lengths = prompt_lengths('dump_ids')
cases = ('ref', 'cand4', 'cand8')
runs, rates, logits = {}, {}, {}
for case in cases:
    text = (root / f'run.{case}').read_text()
    rows = re.findall(r'^ALL_NOSPEC_IDS:([0-9,]+)$', text, re.M)
    if len(rows) != len(lengths) or any(len(r.split(',')) != 8 for r in rows):
        sys.exit(f'Incomplete token outputs for {case}')
    runs[case] = rows
    rates[case] = [float(x) for x in re.findall(r'^\[NOSPEC\].*prefill=([0-9.]+) tok/s', text, re.M)]
    path = root / f'logits.{case}'
    with path.open('rb') as f:
        header = struct.unpack('<4I', f.read(16))
    if header != (0x474c3451, sum(short_lengths), 248320, 16) or path.stat().st_size != 16 + 2*header[1]*header[2]:
        sys.exit(f'Incomplete logits dump for {case}')
    logits[case] = np.memmap(path, dtype='<f2', mode='r', offset=16, shape=header[1:3])
for case in cases:
    if len(rates[case]) != len(lengths) or not all(x > 0 for x in rates[case]):
        sys.exit(f'Missing prefill throughput for {case}')

# P1-1: assert the ACTUAL merged path taken. The engine prints one [merge]
# line per prefill with its effective merge_slices (after any VRAM
# downgrade 8->4->0 in init) and the window count for that prompt. A
# silent downgrade must FAIL here, not pass with fewer windows.
def sim_windows(n, merge, cap=64):
    def rows(first):
        rem = n - first
        if first < 2051:
            rem = min(rem, 2051 - first)
        return min(cap, rem)
    wins, p = 0, 0
    while p < n:
        ns, tmp = 0, p
        while ns < merge and tmp < n:
            r = rows(tmp)
            if r <= 0:
                break
            ns += 1
            tmp += r
            if r < cap or tmp == 2051:
                break
        if ns >= 2:
            wins += 1
            p = tmp
        else:
            p += rows(p)
    return wins

want_merge = {'ref': 0, 'cand4': 4, 'cand8': 8}
def stile_of(text):
    if 'merged-slice arena skipped (stile_ok=0' in text:
        return 0
    if 'merged-slice MoE: windows of up to' in text:
        return 1
    return None

def check_merge_events(path, lens, case, tag):
    text = path.read_text()
    ev = [(int(w), int(m)) for w, m in
          re.findall(r'\[merge\] windows=(\d+) slices=\d+ merge_slices=(\d+)', text)]
    if len(ev) != len(lens):
        sys.exit(f'{case} {tag}: expected {len(lens)} [merge] lines, got {len(ev)}')
    stile = stile_of(text)
    if case != 'ref' and stile is None:
        sys.exit(f'{case} {tag}: no merged-slice init evidence in engine log')
    for (w, m), n in zip(ev, lens):
        if m != want_merge[case]:
            sys.exit(f'{case} {tag}: effective merge_slices={m} != requested '
                     f'{want_merge[case]} (silent fallback?) at prompt length {n}')
        # Non-stile pack (any layer with a non-stile MoE type, e.g. an
        # IQ1_M GU): the arena is legitimately skipped, windows stay 0,
        # and this gate degrades loudly to chunking parity.
        exp = 0 if (case == 'ref' or stile == 0) else sim_windows(n, want_merge[case])
        if w != exp:
            sys.exit(f'{case} {tag}: windows={w} != expected {exp} at prompt length {n}')
    note = ' (merged unavailable, stile_ok=0: chunking parity only)' if stile == 0 else ''
    print(f'{case} {tag}: merged windows verified (total={sum(w for w, _ in ev)}, '
          f'merge_slices={want_merge[case]}){note}')

for case in cases:
    check_merge_events(root / f'run.{case}', lengths, case, 'run')
    check_merge_events(root / f'dump.{case}', short_lengths, case, 'dump')
print('prompt_tokens,ref_serial_tok_s,cand4_tok_s,cand8_tok_s')
for i, n in enumerate(lengths):
    for cand in ('cand4', 'cand8'):
        if runs['ref'][i] != runs[cand][i]:
            sys.exit(f'Greedy token mismatch at prompt length {n} ({cand} vs ref)')
    print(f"{n},{rates['ref'][i]},{rates['cand4'][i]},{rates['cand8'][i]}")
# Logits rows are laid out by DUMP prompt lengths, independent of the
# generation list above. Index them with their own running offset and
# assert exact exhaustion (regression: reusing generation lengths here
# walked off the end of the dump at prompt 2051 under perfect parity).
dump_total = int(logits['ref'].shape[0])
pos = 0
for n in short_lengths:
    for cand in ('cand4', 'cand8'):
        for j in range(pos, pos+n):
            a, b = logits['ref'][j], logits[cand][j]
            if not np.isfinite(a).all() or not np.array_equal(a, b):
                sys.exit(f'Logits mismatch or nonfinite value at dump prompt length {n}, row {j-pos} ({cand} vs ref)')
    pos += n
if pos != dump_total:
    sys.exit(f'Logits dump row count mismatch: walked {pos} of {dump_total} rows')
PY
Q4SM_PF_CHUNK=64 Q4SM_MOE_MERGE=8 compute-sanitizer --tool memcheck --padding 32 --error-exitcode 3 --log-file "$scratch/memcheck" \
    "$engine" "${args[@]}" --ids-file "$scratch/memcheck_ids" >"$scratch/checked"
grep -F 'ERROR SUMMARY: 0 errors' "$scratch/memcheck"
