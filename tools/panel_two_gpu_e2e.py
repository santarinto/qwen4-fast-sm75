#!/usr/bin/env python3
"""E2E panel runner for the two-GPU study (TASK-003 item 3).

Runs INSIDE an already-held run lock provided by the caller's GPU-run
wrapper (does not take flock): the wrapper sets Q4SM_RUN_DIR and owns the
process group.  Supports:
  * layout single: one engine on GPU0 or GPU1;
  * layout replicas: two engines (GPU0+GPU1), full 14-prompt panel per round,
    with round barriers after the warmup round and before each measured round;
  * layout pp2: one engine process with CUDA_VISIBLE_DEVICES=0,1 (future PP2).
Modes: nospec / dflash2.  Paths to engine, model, PLE and drafter are user
supplied.  Output is written only inside $Q4SM_RUN_DIR (own run directory).

Transport:
  * single/pp2/tp2 default --transport ids-file (rc5 native panel, --ids-file).
  * single --transport serve-stdin is available so single-GPU controls use
    the same serve-stdin transport as replica runs; pp2/tp2 reject it
    (ids-file only, enforced by the engine and by this runner).
  * replicas always use --serve-stdin: both processes are started, READY is
    awaited, round 0 (warmup) is completed, then a barrier synchronizes before
    measured rounds 1-3.  A round wall window is measured from the actual first
    host submission to the last DONE receipt across both replicas:
    2*14*max_new tokens / wall_s.  Sum of active process rates is reported
    separately and is never substituted for the wall duration.

Protocol aggregation (CODEX-PROTOCOL.md / panel-engine_rc5-v1): 14 prompts
(7 task types x 2), 4 rounds = 56 requests per process; round 0 warmup, rounds
1-3 measured; per-prompt median of 3 rounds, uniform task-type weighting,
ratio-of-sums.  Per-round aggregates and (max-min)/median dispersion are also
reported.  Raw stdout logs and responses.jsonl (all output IDs, DONE fields,
timings) are archived and flushed incrementally.  Early exit, ERR lines,
timeouts and non-128 outputs are treated as errors; raw data is retained.

Env for engine processes: Q4SM_* (except Q4SM_RUN_DIR) and QWEN4_* are removed;
CUDA_DEVICE_ORDER=PCI_BUS_ID and layout-specific CUDA_VISIBLE_DEVICES are set.
Unless --numa none, single/replicas are wrapped in
`numactl --cpunodebind=<GPU-node> --preferred=<GPU-node>` (never --membind).
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import select
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

PROMPTS_TSV_SHA = "72301b3a8998298da6bf6b908f4434b1811adbf3b31a6d23228afa84d42a4a66"
IDS_ROUNDS_SHA = "40e6cfb3fb39aec362e0fffdd71993855fd0b1dadebec2b200ed772e81a817b6"
DEFAULT_PROMPTS_DIR = Path(os.environ.get(
    "Q4SM_PROMPTS_DIR",
    str(Path(__file__).resolve().parent.parent / "benchmarks" / "panel-prompts")))
ROUNDS = 4
MEASURED_ROUNDS = (1, 2, 3)
SPEED_RE = re.compile(
    r"^\[(HYBRID|DFLASH2|NOSPEC)\]\s+(\d+) tokens \| ([\d.]+) tok/s"
    r"(?: \| avg_accept=([\d.]+))? \| prefill=([\d.]+) tok/s \(ttft=([\d.]+)s\)", re.M)
PROMPT_IDX_RE = re.compile(r"^=== PROMPT_IDX (\d+) \((\d+) tokens\) ===", re.M)
READY_RE = re.compile(r"Ready! max_seq=(\d+) \((\w+) KV")
RESIDENT_RE = re.compile(r"Experts resident: .*")
DONE_RE = re.compile(r"^DONE (\d+) ([\d.]+) ([\d.]+) ([\d.]+)$")
PP2_CONFIRM_RE = re.compile(r"^PP2_ACTIVE(?:\s|$)", re.M)
TP2_CONFIRM_RE = re.compile(r"^TP2_ACTIVE(?:\s|$)", re.M)


def protocol_name(ple_path, transport, rounds=ROUNDS):
    """Return the exact protocol name for this PLE variant, transport and short-panel mode."""
    stem = Path(ple_path).name.lower()
    if "iq4_nl" in stem:
        base = "panel-rc5-iq4nl"
    elif "bf16" in stem:
        base = "panel-engine_rc5-v1"
    else:
        raise RuntimeError(
            f"cannot determine PLE protocol from filename (expected IQ4_NL or BF16): {ple_path}")
    if rounds == 3:
        base += "-short3"
    return f"{base}-{transport}"


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(path):
    p = Path(path).resolve()
    st = p.stat()
    return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load_protocol(prompts_dir, errors, rounds=ROUNDS):
    prompts_dir = Path(prompts_dir).resolve()
    p_tsv = prompts_dir / "panel-prompts.tsv"
    p_ids = prompts_dir / "panel-ids-rounds.txt"
    for p, expected, label in ((p_tsv, PROMPTS_TSV_SHA, "panel-prompts.tsv"),
                               (p_ids, IDS_ROUNDS_SHA, "panel-ids-rounds.txt")):
        if not p.is_file() or p.is_symlink():
            raise RuntimeError(f"missing/non-regular protocol file: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"{label} sha256 mismatch: {actual} != {expected}")
    prompts = []
    lines = p_tsv.read_text().splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise RuntimeError(f"bad prompt row: {line!r}")
        pid, ttype, plen = parts[0], parts[1], int(parts[2])
        prompts.append({"prompt_id": pid, "task_type": ttype, "prompt_len": plen,
                        "prompt_sha": parts[3] if len(parts) > 3 else ""})
    if len(prompts) != 14:
        raise RuntimeError(f"expected 14 panel prompts, got {len(prompts)}")
    id_lines = [ln.strip() for ln in p_ids.read_text().splitlines() if ln.strip()]
    if len(id_lines) != ROUNDS * len(prompts):
        raise RuntimeError(f"expected {ROUNDS * len(prompts)} ids lines, got {len(id_lines)}")
    id_lists = []
    for idx, line in enumerate(id_lines):
        ids = [int(x) for x in line.split(",") if x.strip()]
        plen = prompts[idx % len(prompts)]["prompt_len"]
        if len(ids) != plen:
            raise RuntimeError(f"ids line {idx} length {len(ids)} != prompt_len {plen}")
        id_lists.append(ids)
    id_lists = id_lists[:rounds * len(prompts)]
    return {"dir": str(prompts_dir), "prompts_tsv_sha256": PROMPTS_TSV_SHA,
            "panel_ids_rounds_sha256": IDS_ROUNDS_SHA,
            "rounds": rounds, "requests_per_process": len(id_lists)}, prompts, id_lists


def child_env(visible, extra_env=None):
    env = {}
    for k, v in os.environ.items():
        if k == "Q4SM_RUN_DIR":
            env[k] = v
        elif k.startswith("Q4SM_") or k.startswith("QWEN4_"):
            continue
        else:
            env[k] = v
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(visible)
    if extra_env:
        for k, v in extra_env.items():
            env[k] = v
    return env


def gpu_numa_nodes():
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise RuntimeError("--numa auto requires nvidia-smi; use --numa none")
    out = subprocess.check_output(
        [smi, "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=30)
    nodes = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        idx_s, bus = [x.strip() for x in line.split(",")[:2]]
        idx = int(idx_s)
        # Normalize 8-digit domain from nvidia-smi to sysfs 4-digit form.
        norm = bus
        if ":" in bus and len(bus.split(":")[0]) == 8:
            dom, rest = bus.split(":", 1)
            norm = f"{int(dom, 16):04x}:{rest}"
        for candidate in (bus, norm):
            path = Path("/sys/bus/pci/devices") / candidate / "numa_node"
            if path.is_file():
                node = int(path.read_text().strip())
                if node >= 0:
                    nodes[idx] = node
                break
        if idx not in nodes:
            raise RuntimeError(f"cannot resolve NUMA node for GPU {idx} ({bus})")
    return nodes


def numa_prefix(gpu, mode, nodes):
    if mode == "none":
        return []
    numactl = shutil.which("numactl")
    if not numactl:
        raise RuntimeError("--numa auto requires numactl; use --numa none")
    if gpu not in nodes:
        raise RuntimeError(f"no NUMA node resolved for GPU {gpu}")
    node = nodes[gpu]
    return [numactl, f"--cpunodebind={node}", f"--preferred={node}"]


def engine_base_args(args):
    cmd = [str(args.engine), "--model", str(args.model), "--ple-gguf", str(args.ple),
           "--embed-uva", "--kv", "int8", "--max-seq", str(args.max_seq),
           "--stop-ids", "-1", "--temp", "0", "--seed", "42", "--mode", args.mode]
    if args.mode == "dflash2":
        cmd += ["--no-tree", "--dflash", str(args.dflash)]
    if getattr(args, "pp2_overlap", False):
        cmd += ["--pp2-overlap"]
    cmd += list(getattr(args, "engine_arg", []) or [])
    return cmd


def engine_command(args, transport, ids_path=None):
    cmd = engine_base_args(args)
    if args.layout == "pp2":
        cmd += ["--pp2"]
    elif args.layout == "tp2":
        cmd += ["--tp2"]
    if transport == "ids-file":
        cmd += ["--max-new", str(args.max_new), "--ids-file", str(ids_path)]
    else:
        cmd += ["--serve-stdin"]
    return cmd


def ratio_sums(rows, max_new):
    types = sorted({r["task_type"] for r in rows})
    def weight(r):
        cnt = sum(1 for x in rows if x["task_type"] == r["task_type"])
        return 1.0 / (len(types) * cnt)
    sw_n = sw_dec = sw_plen = sw_pre = sw_ttft = sw_e2e_t = sw_e2e_n = 0.0
    total_w = 0.0
    for r in rows:
        w = weight(r)
        total_w += w
        sw_n += w * (max_new - 1)
        sw_dec += w * r["decode_s"]
        sw_plen += w * r["prompt_len"]
        sw_pre += w * r["prefill_s"]
        sw_ttft += w * r["ttft_s"]
        sw_e2e_t += w * (r["prefill_s"] + r["decode_s"])
        sw_e2e_n += w * (r["prompt_len"] + max_new - 1)
    acc_vals = [(weight(r), r["avg_accept"]) for r in rows if r.get("avg_accept") is not None]
    acc = (sum(w * a for w, a in acc_vals) / sum(w for w, _ in acc_vals)) if acc_vals else None
    if not types or total_w <= 0 or sw_dec <= 0 or sw_pre <= 0 or sw_e2e_t <= 0:
        raise RuntimeError("cannot aggregate empty/invalid metric rows")
    return {
        "decode_tps": round(sw_n / sw_dec, 3),
        "prefill_tps": round(sw_plen / sw_pre, 3),
        "ttft_s": round(sw_ttft / total_w, 4),
        "e2e_tps": round(sw_e2e_n / sw_e2e_t, 3),
        "avg_accept": round(acc, 4) if acc is not None else None,
    }


def summarize_records(records, prompts, max_new, mode, measured=MEASURED_ROUNDS):
    measured_records = [r for r in records if r["round"] in measured]
    per_prompt = []
    for pi, p in enumerate(prompts):
        rs = [r for r in measured_records if r["prompt_index"] == pi]
        if len(rs) != len(measured):
            raise RuntimeError(f"prompt {p['prompt_id']}: measured rows {len(rs)} != {len(measured)}")
        acc = [r["avg_accept"] for r in rs if r["avg_accept"] is not None]
        item = {
            "prompt_index": pi, "prompt_id": p["prompt_id"], "task_type": p["task_type"],
            "prompt_len": p["prompt_len"],
            "decode_tps": round(statistics.median([r["decode_tps"] for r in rs]), 3),
            "prefill_tps": round(statistics.median([r["prefill_tps"] for r in rs]), 3),
            "decode_s": round(statistics.median([r["decode_s"] for r in rs]), 6),
            "prefill_s": round(statistics.median([r["prefill_s"] for r in rs]), 6),
            "ttft_s": round(statistics.median([r["ttft_s"] for r in rs]), 6),
            "avg_accept": round(statistics.median(acc), 4) if acc else None,
        }
        if mode == "dflash2" and not acc:
            raise RuntimeError(f"prompt {p['prompt_id']}: missing avg_accept in dflash2")
        per_prompt.append(item)
    round_rows = []
    for rnd in measured:
        rr = [r for r in measured_records if r["round"] == rnd]
        if len(rr) != len(prompts):
            raise RuntimeError(f"round {rnd}: expected {len(prompts)} requests, got {len(rr)}")
        round_rows.append({"round": rnd, "requests": len(rr),
                           "aggregate": ratio_sums(rr, max_new)})
    dispersion = {}
    for key in ("decode_tps", "prefill_tps", "ttft_s", "e2e_tps", "avg_accept"):
        vals = [x["aggregate"][key] for x in round_rows if x["aggregate"].get(key) is not None]
        if len(vals) == len(measured) and statistics.median(vals) != 0:
            dispersion[key] = round((max(vals) - min(vals)) / statistics.median(vals), 4)
        else:
            dispersion[key] = None
    return {
        "aggregate": ratio_sums(per_prompt, max_new),
        "per_prompt": per_prompt,
        "rounds": round_rows,
        "dispersion": dispersion,
        "request_count": len(records),
        "warmup_round_requests": sum(1 for r in records if r["round"] == 0),
        "measured_rounds": list(measured),
    }


class Progress:
    def __init__(self, responses_path, errors, lock):
        self.responses_path = responses_path
        self.log = responses_path.open("w")
        self.errors = errors
        self.lock = lock

    def append(self, record):
        with self.lock:
            self.log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.log.flush()

    def flush(self):
        with self.lock:
            self.log.flush()

    def close(self):
        self.log.flush()
        self.log.close()


class EngineProcess:
    def __init__(self, proc_id, gpu, visible, command, env, raw_path, timeout):
        self.id = proc_id
        self.gpu = gpu
        self.visible = visible
        self.command = list(command)
        self.raw_path = Path(raw_path)
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw = self.raw_path.open("wb")
        try:
            self.proc = subprocess.Popen([str(x) for x in self.command],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, bufsize=0)
        except Exception:
            self.raw.close()
            raise
        self.buf = b""
        self.rc = None
        self.timeout = timeout
        self.saw_pp2_active = False

    def remaining(self, deadline):
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"{self.id}: timeout after {self.timeout}s")
        return rem

    def read_line(self, deadline):
        while b"\n" not in self.buf:
            rem = self.remaining(deadline)
            ready, _, _ = select.select([self.proc.stdout], [], [], rem)
            if not ready:
                raise TimeoutError(f"{self.id}: timeout after {self.timeout}s")
            block = os.read(self.proc.stdout.fileno(), 65536)
            if not block:
                self.raw.flush()
                if self.proc.poll() is None:
                    try:
                        self.rc = self.proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    self.rc = self.proc.returncode
                raise RuntimeError(f"{self.id}: engine stdout EOF (rc={self.rc})")
            self.raw.write(block)
            self.raw.flush()
            self.buf += block
        idx = self.buf.index(b"\n")
        line = self.buf[:idx].rstrip(b"\r")
        self.buf = self.buf[idx + 1:]
        return line.decode("utf-8", "replace")

    def send(self, text):
        try:
            self.proc.stdin.write(text.encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            if self.proc.poll() is None:
                try:
                    self.rc = self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            else:
                self.rc = self.proc.returncode
            raise RuntimeError(f"{self.id}: engine stdin closed (rc={self.rc})") from e

    def wait_ready(self, deadline, require_pp2=False):
        while True:
            line = self.read_line(deadline).strip()
            if line == "PP2_ACTIVE" or line.startswith("PP2_ACTIVE "):
                self.saw_pp2_active = True
            if line == "READY":
                if require_pp2 and not self.saw_pp2_active:
                    raise RuntimeError(f"{self.id}: engine did not emit PP2_ACTIVE confirmation")
                return
            if line.startswith("ERR "):
                raise RuntimeError(f"{self.id}: engine error: {line}")

    def request(self, mode, max_new, ids, deadline, meta):
        submitted = time.monotonic()
        self.send(f"GEN {mode} {max_new} - {','.join(map(str, ids))}\n")
        tokens = []
        while True:
            line = self.read_line(deadline)
            if line.startswith("T "):
                body = line[2:].strip()
                if body:
                    tokens.extend(int(x) for x in body.replace(",", " ").split())
            elif line.startswith("ERR "):
                raise RuntimeError(f"{self.id}: engine error: {line}")
            elif line.startswith("DONE "):
                finished = time.monotonic()
                m = DONE_RE.match(line.strip())
                if not m:
                    raise RuntimeError(f"{self.id}: malformed DONE line: {line!r}")
                size = int(m.group(1))
                pf_tps, dec_tps, avg_acc = map(float, m.groups()[1:])
                if size != max_new:
                    raise RuntimeError(f"{self.id}: early stop {size} != max_new {max_new}")
                if len(tokens) != size:
                    raise RuntimeError(f"{self.id}: streamed tokens {len(tokens)} != DONE size {size}")
                if not all(math.isfinite(x) for x in (pf_tps, dec_tps, avg_acc)) or pf_tps <= 0 or dec_tps <= 0:
                    raise RuntimeError(f"{self.id}: non-finite/non-positive metrics in {line!r}")
                prompt_len = meta["prompt_len"]
                prefill_s = prompt_len / pf_tps
                decode_s = (size - 1) / dec_tps
                rec = dict(meta)
                rec.update({
                    "process": self.id, "gpu": self.gpu,
                    "output_ids": tokens, "ntokens": size,
                    "prefill_tps": pf_tps, "decode_tps": dec_tps,
                    "avg_accept": avg_acc if mode == "dflash2" else None,
                    "ttft_s": prefill_s,
                    "prefill_s": prefill_s, "decode_s": decode_s,
                    "submitted": submitted, "finished": finished,
                    "wall_s": finished - submitted,
                })
                return rec
            # Other engine diagnostic lines stay in raw log.

    def _wait_with_drain(self, budget_s):
        """Wait for exit while archiving any further stdout (post-QUIT
        diagnostics such as HIST_TOTAL) into the raw log. Bounded."""
        fd = self.proc.stdout.fileno()
        end = time.monotonic() + budget_s
        while time.monotonic() < end:
            ready, _, _ = select.select([self.proc.stdout], [], [], 0.1)
            if ready:
                block = os.read(fd, 65536)
                if block:
                    self.raw.write(block)
                    self.raw.flush()
                else:
                    break
            if self.proc.poll() is not None:
                break
        return self.proc.poll() is not None

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            if not self._wait_with_drain(10):
                self.proc.terminate()
                if not self._wait_with_drain(5):
                    self.proc.kill()
                    self.proc.wait()
        self._wait_with_drain(2)
        if self.rc is None:
            self.rc = self.proc.returncode
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        self.raw.flush()
        self.raw.close()


def parse_ids_file_log(path, layout, mode, max_new, max_seq, prompts, id_lists, process_id,
                       gpu, progress, errors, rounds=ROUNDS):
    text = Path(path).read_text(errors="replace")
    ready = READY_RE.search(text)
    if ready:
        ms, kv = int(ready.group(1)), ready.group(2).lower()
        if ms != max_seq or kv != "int8":
            errors.append(f"Ready max_seq/kv drift: {ms}/{kv}, expected {max_seq}/int8")
    else:
        errors.append("missing 'Ready! max_seq=...' line in engine log")
    idx_rows = [(int(i), int(n)) for i, n in PROMPT_IDX_RE.findall(text)]
    expected_idx = [(i, prompts[i % len(prompts)]["prompt_len"])
                    for i in range(rounds * len(prompts))]
    if idx_rows != expected_idx:
        errors.append(f"PROMPT_IDX sequence mismatch: got {len(idx_rows)} rows")
    speeds = SPEED_RE.findall(text)
    ids_rows = re.findall(r"^ALL_(NOSPEC|DFLASH2)_IDS:(.*)$", text, re.M)
    if len(speeds) != rounds * len(prompts):
        errors.append(f"speed rows {len(speeds)} != {rounds * len(prompts)}")
    if len(ids_rows) != rounds * len(prompts):
        errors.append(f"ALL_*_IDS rows {len(ids_rows)} != {rounds * len(prompts)}")
    want_tag = "NOSPEC" if mode == "nospec" else "DFLASH2"
    records = []
    for idx in range(min(len(speeds), len(ids_rows), rounds * len(prompts))):
        tag, ntok_s, dec_s, acc_s, pf_s, ttft_s = speeds[idx]
        id_tag, ids_str = ids_rows[idx]
        rnd, pi = divmod(idx, len(prompts))
        p = prompts[pi]
        if tag != want_tag or id_tag != want_tag:
            errors.append(f"row {idx}: tag {tag}/{id_tag} != {want_tag}")
            continue
        ntok = int(ntok_s)
        if ntok != max_new:
            errors.append(f"row {idx}: early stop ntokens={ntok} != {max_new}")
            continue
        out_ids = [int(x) for x in ids_str.split(",") if x.strip()]
        if len(out_ids) != ntok:
            errors.append(f"row {idx}: ALL ids {len(out_ids)} != ntokens {ntok}")
            continue
        try:
            dec, acc, pf, ttft = float(dec_s), (float(acc_s) if acc_s else None), float(pf_s), float(ttft_s)
        except ValueError as e:
            errors.append(f"row {idx}: bad speed values: {e}")
            continue
        if not (math.isfinite(dec) and dec > 0 and math.isfinite(pf) and pf > 0 and math.isfinite(ttft) and ttft >= 0):
            errors.append(f"row {idx}: non-positive/non-finite metrics")
            continue
        if mode == "dflash2" and (acc is None or not math.isfinite(acc)):
            errors.append(f"row {idx}: dflash2 row missing avg_accept")
            continue
        rec = {
            "layout": layout, "transport": "ids-file", "mode": mode,
            "process": process_id, "gpu": gpu, "round": rnd, "prompt_index": pi,
            "prompt_id": p["prompt_id"], "task_type": p["task_type"],
            "prompt_len": p["prompt_len"], "output_ids": out_ids, "ntokens": ntok,
            "prefill_tps": pf, "decode_tps": dec,
            "avg_accept": acc if mode == "dflash2" else None,
            "ttft_s": ttft, "prefill_s": p["prompt_len"] / pf,
            "decode_s": (ntok - 1) / dec,
            "submitted": None, "finished": None, "wall_s": None,
        }
        progress.append(rec)
        records.append(rec)
    return records


def run_ids_file(args, proc_id, gpu, visible, command, env, out_dir, prompts, id_lists,
                 manifest_proc, progress, errors, numa_desc):
    raw_path = out_dir / "raw" / f"{proc_id}.ids-file.log"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_proc.update({"id": proc_id, "gpu": gpu, "visible_devices": visible,
                          "command": [str(x) for x in command], "numa_policy": numa_desc,
                          "raw_log": str(raw_path), "rc": None})
    rc = None
    try:
        with raw_path.open("wb") as raw:
            cp = subprocess.run([str(x) for x in command], stdout=raw, stderr=subprocess.STDOUT,
                                env=env, timeout=args.timeout)
        rc = cp.returncode
    except subprocess.TimeoutExpired:
        errors.append(f"{proc_id}: engine timeout after {args.timeout}s")
    except Exception as e:
        errors.append(f"{proc_id}: engine launch failed: {type(e).__name__}: {e}")
    manifest_proc["rc"] = rc
    if rc is not None and rc != 0:
        errors.append(f"{proc_id}: engine exited rc={rc}")
    if rc != 0:
        return []
    if args.layout in ("pp2", "tp2"):
        raw_text = raw_path.read_text(errors="replace")
        confirm_re = TP2_CONFIRM_RE if args.layout == "tp2" else PP2_CONFIRM_RE
        tag = "TP2_ACTIVE" if args.layout == "tp2" else "PP2_ACTIVE"
        if not confirm_re.search(raw_text):
            errors.append(f"{proc_id}: missing explicit {tag} confirmation in engine log")
            return []
    return parse_ids_file_log(raw_path, args.layout, args.mode, args.max_new, args.max_seq,
                              prompts, id_lists, proc_id, gpu, progress, errors, args.rounds)


def run_serve_single(args, proc_id, gpu, visible, command, env, out_dir, prompts, id_lists,
                     manifest_proc, progress, errors, numa_desc):
    raw_path = out_dir / "raw" / f"{proc_id}.serve-stdin.log"
    deadline = time.monotonic() + args.timeout
    proc = EngineProcess(proc_id, gpu, visible, command, env, raw_path, args.timeout)
    manifest_proc.update({"id": proc_id, "gpu": gpu, "visible_devices": visible,
                          "command": [str(x) for x in command], "numa_policy": numa_desc,
                          "raw_log": str(raw_path), "rc": None})
    records = []
    try:
        proc.wait_ready(deadline, require_pp2=(args.layout == "pp2"))
        for idx, ids in enumerate(id_lists):
            rnd, pi = divmod(idx, len(prompts))
            p = prompts[pi]
            meta = {"layout": args.layout, "transport": "serve-stdin", "mode": args.mode,
                    "round": rnd, "prompt_index": pi, "prompt_id": p["prompt_id"],
                    "task_type": p["task_type"], "prompt_len": p["prompt_len"]}
            rec = proc.request(args.mode, args.max_new, ids, deadline, meta)
            progress.append(rec)
            records.append(rec)
    finally:
        proc.close()
        manifest_proc["rc"] = proc.rc
        if proc.rc != 0:
            errors.append(f"{proc_id}: engine exited rc={proc.rc}")
    return records


def replica_round_worker(proc, args, prompts, id_lists, rnd, deadline, barrier, progress):
    try:
        barrier.wait(timeout=120)
        records = []
        for pi, p in enumerate(prompts):
            ids = id_lists[rnd * len(prompts) + pi]
            meta = {"layout": "replicas", "transport": "serve-stdin", "mode": args.mode,
                    "round": rnd, "prompt_index": pi, "prompt_id": p["prompt_id"],
                    "task_type": p["task_type"], "prompt_len": p["prompt_len"]}
            rec = proc.request(args.mode, args.max_new, ids, deadline, meta)
            progress.append(rec)
            records.append(rec)
        return records, None
    except Exception as e:
        return [], f"{proc.id} round {rnd}: {type(e).__name__}: {e}"


def run_replicas(args, commands, envs, out_dir, prompts, id_lists, manifest_procs,
                 progress, errors, numa_descs):
    deadline = time.monotonic() + args.timeout
    procs = []
    all_records = []
    try:
        for idx in range(2):
            pid = f"gpu{idx}"
            raw_path = out_dir / "raw" / f"{pid}.serve-stdin.log"
            proc = EngineProcess(pid, idx, str(idx), commands[idx], envs[idx], raw_path, args.timeout)
            manifest_procs.append({"id": pid, "gpu": idx, "visible_devices": str(idx),
                                   "command": [str(x) for x in commands[idx]],
                                   "numa_policy": numa_descs[idx], "raw_log": str(raw_path),
                                   "rc": None})
            procs.append(proc)
        for proc in procs:
            proc.wait_ready(deadline)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for rnd in range(args.rounds):
                barrier = threading.Barrier(3)
                futures = [pool.submit(replica_round_worker, proc, args, prompts, id_lists,
                                       rnd, deadline, barrier, progress) for proc in procs]
                try:
                    barrier.wait(timeout=120)
                except threading.BrokenBarrierError:
                    errors.append(f"round {rnd}: barrier failed")
                    break
                round_recs = []
                round_errors = []
                for fut in futures:
                    recs, err = fut.result()
                    round_recs.extend(recs)
                    if err:
                        round_errors.append(err)
                if round_errors:
                    errors.extend(round_errors)
                    break
                if len(round_recs) != 2 * len(prompts):
                    errors.append(f"round {rnd}: got {len(round_recs)} records, expected {2 * len(prompts)}")
                    break
                all_records.extend(round_recs)
    finally:
        for proc, info in zip(procs, manifest_procs):
            proc.close()
            info["rc"] = proc.rc
            if proc.rc != 0:
                errors.append(f"{proc.id}: engine exited rc={proc.rc}")
    return all_records


def build_round_wall(records, prompts, max_new, process_ids, measured_rounds=MEASURED_ROUNDS):
    round_wall = []
    expected_rows = len(process_ids) * len(prompts)
    for ridx in measured_rounds:
        rr = [r for r in records if r["round"] == ridx]
        if len(rr) != expected_rows:
            raise RuntimeError(f"round {ridx}: wall rows {len(rr)} != {expected_rows}")
        if any(r["submitted"] is None or r["finished"] is None for r in rr):
            raise RuntimeError(f"round {ridx}: missing host timestamps for wall")
        start = min(r["submitted"] for r in rr)
        end = max(r["finished"] for r in rr)
        wall = end - start
        total_tokens = expected_rows * max_new
        per_proc_wall = {}
        for pid in process_ids:
            pr = [r for r in rr if r["process"] == pid]
            if len(pr) != len(prompts):
                raise RuntimeError(f"round {ridx}: process {pid} wall rows {len(pr)} != {len(prompts)}")
            per_proc_wall[pid] = round(max(r["finished"] for r in pr) - min(r["submitted"] for r in pr), 6)
        round_wall.append({
            "round": ridx, "wall_s": round(wall, 6), "total_tokens": total_tokens,
            "wall_tps": round(total_tokens / wall, 3) if wall > 0 else None,
            "per_process_wall_s": per_proc_wall,
        })
    wall_vals = [x["wall_tps"] for x in round_wall if x["wall_tps"] is not None]
    wall_med = statistics.median(wall_vals) if wall_vals else None
    wall_disp = (round((max(wall_vals) - min(wall_vals)) / wall_med, 4)
                 if len(wall_vals) == len(measured_rounds) and wall_med else None)
    return round_wall, wall_med, wall_disp


def summarize_replicas(records, prompts, max_new, mode, measured_rounds=MEASURED_ROUNDS):
    process_ids = ("gpu0", "gpu1")
    per_process = {}
    for pid in process_ids:
        recs = [r for r in records if r["process"] == pid]
        per_process[pid] = summarize_records(recs, prompts, max_new, mode, measured_rounds)
    sum_active = {}
    sum_active_rounds = []
    for key in ("decode_tps", "prefill_tps", "e2e_tps"):
        vals = [per_process[pid]["aggregate"][key] for pid in process_ids
                if per_process[pid]["aggregate"].get(key) is not None]
        sum_active[key] = round(sum(vals), 3) if len(vals) == len(process_ids) else None
    for ridx in measured_rounds:
        item = {"round": ridx}
        for key in ("decode_tps", "prefill_tps", "e2e_tps"):
            vals = []
            for pid in process_ids:
                rr = next((x for x in per_process[pid]["rounds"] if x["round"] == ridx), None)
                if rr and rr["aggregate"].get(key) is not None:
                    vals.append(rr["aggregate"][key])
            item[key] = round(sum(vals), 3) if len(vals) == len(process_ids) else None
        sum_active_rounds.append(item)
    round_wall, wall_med, wall_disp = build_round_wall(records, prompts, max_new, process_ids, measured_rounds)
    return {
        "per_process": per_process,
        "sum_active": sum_active,
        "sum_active_rounds": sum_active_rounds,
        "round_wall": round_wall,
        "wall_tps_median": round(wall_med, 3) if wall_med is not None else None,
        "wall_tps_dispersion": wall_disp,
        "notes": {
            "sum_active": "sum of per-process aggregate active rates; NOT wall time",
            "round_wall": "2*14*max_new tokens / actual synchronous round window "
                          "(first host submit to last DONE across both replicas, measured rounds only)",
            "warmup": "round 0 (14 prompts per replica) excluded from measured aggregates/wall",
            "single_control": "run layout single with --transport serve-stdin for matched control",
        },
    }


def load_soak_reference(path, prompts, max_new, mode):
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"soak reference responses not found: {p}")
    ref = {}
    for lineno, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"soak reference {p}:{lineno}: bad JSON: {e}") from e
        if rec.get("mode") not in (None, mode):
            raise RuntimeError(f"soak reference mode {rec.get('mode')!r} != {mode!r}")
        pi = rec.get("prompt_index")
        if not isinstance(pi, int) or not (0 <= pi < len(prompts)):
            raise RuntimeError(f"soak reference {p}:{lineno}: invalid prompt_index {pi!r}")
        if rec.get("prompt_id") != prompts[pi]["prompt_id"]:
            raise RuntimeError(f"soak reference {p}:{lineno}: prompt_id mismatch for index {pi}")
        ids = rec.get("output_ids")
        if not isinstance(ids, list) or len(ids) != max_new or rec.get("ntokens") != max_new:
            raise RuntimeError(f"soak reference {p}:{lineno}: expected {max_new} output IDs")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in ids):
            raise RuntimeError(f"soak reference {p}:{lineno}: non-integer output IDs")
        ids = list(ids)
        if pi in ref and ref[pi] != ids:
            raise RuntimeError(f"soak reference {p}: inconsistent IDs across rows for prompt {pi}")
        ref[pi] = ids
    missing = [i for i in range(len(prompts)) if i not in ref]
    if missing:
        raise RuntimeError(f"soak reference {p}: missing prompts {missing}")
    return ref


def reference_check_ids(rec, ref_map):
    got = rec["output_ids"]
    exp = ref_map[rec["prompt_index"]]
    if len(got) != len(exp):
        return False, min(len(got), len(exp)), None, None
    for i, (a, b) in enumerate(zip(got, exp)):
        if a != b:
            return False, i, exp[i], a
    return True, None, None, None


def soak_round_worker(proc, args, prompts, id_lists, rnd, deadline, barrier, progress, ref_map):
    mismatches = []
    records = []
    try:
        barrier.wait(timeout=120)
        for pi, p in enumerate(prompts):
            if proc.proc.poll() is not None:
                raise RuntimeError(f"{proc.id}: engine exited unexpectedly rc={proc.proc.returncode}")
            ids = id_lists[(rnd % ROUNDS) * len(prompts) + pi]
            meta = {"layout": "replicas", "transport": "serve-stdin", "mode": args.mode,
                    "round": rnd, "prompt_index": pi, "prompt_id": p["prompt_id"],
                    "task_type": p["task_type"], "prompt_len": p["prompt_len"]}
            rec = proc.request(args.mode, args.max_new, ids, deadline, meta)
            ok, diff_idx, exp_tok, got_tok = reference_check_ids(rec, ref_map)
            rec["reference_match"] = ok
            rec["reference_first_diff_index"] = diff_idx
            if not ok:
                mm = {"round": rnd, "process": proc.id, "prompt_index": pi,
                      "prompt_id": p["prompt_id"], "first_diff_index": diff_idx,
                      "expected": exp_tok, "got": got_tok}
                mismatches.append(mm)
            progress.append(rec)
            records.append(rec)
        return records, mismatches, None
    except Exception as e:
        return records, mismatches, f"{proc.id} round {rnd}: {type(e).__name__}: {e}"


def build_soak_round_row(rnd, recs, prompts, max_new, origin):
    per_process = {}
    per_process_wall = {}
    per_process_wall_tps = {}
    for pid in ("gpu0", "gpu1"):
        pr = [r for r in recs if r["process"] == pid]
        first = min(r["submitted"] for r in pr)
        last = max(r["finished"] for r in pr)
        pwall = last - first
        agg = ratio_sums(pr, max_new)
        per_process[pid] = agg
        per_process_wall[pid] = round(pwall, 6)
        per_process_wall_tps[pid] = round(len(prompts) * max_new / pwall, 3) if pwall > 0 else None
    first = min(r["submitted"] for r in recs)
    last = max(r["finished"] for r in recs)
    wall = last - first
    total_tokens = len(recs) * max_new
    sum_active = {}
    for key in ("decode_tps", "prefill_tps", "e2e_tps"):
        sum_active[key] = round(sum(per_process[p].get(key) or 0.0 for p in ("gpu0", "gpu1")), 3)
    row = {
        "round": rnd,
        "requests": len(recs),
        "total_tokens": total_tokens,
        "wall_s": round(wall, 6),
        "wall_tps": round(total_tokens / wall, 3) if wall > 0 else None,
        "start_rel_s": round(first - origin, 6) if origin is not None else None,
        "end_rel_s": round(last - origin, 6) if origin is not None else None,
        "per_process_wall_s": per_process_wall,
        "per_process_wall_tps": per_process_wall_tps,
        "per_process": per_process,
        "sum_active": sum_active,
    }
    return row


def stats_summary(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None, "dispersion": None}
    med = statistics.median(vals)
    return {"median": round(med, 6), "min": round(min(vals), 6), "max": round(max(vals), 6),
            "dispersion": round((max(vals) - min(vals)) / med, 6) if med else None}


def summarize_soak(rows, warmup_row, args, prompts, max_new, mismatches, ref_info, aborted):
    total_tokens = sum(r["total_tokens"] for r in rows)
    elapsed_s = max((r["end_rel_s"] for r in rows if r["end_rel_s"] is not None), default=0.0)
    dispersion = {
        "wall_tps": stats_summary([r["wall_tps"] for r in rows]),
        "wall_s": stats_summary([r["wall_s"] for r in rows]),
        "sum_active": {k: stats_summary([r["sum_active"].get(k) for r in rows])
                       for k in ("decode_tps", "prefill_tps", "e2e_tps")},
        "per_process": {},
    }
    for pid in ("gpu0", "gpu1"):
        d = {k: stats_summary([r["per_process"][pid].get(k) for r in rows])
             for k in ("decode_tps", "prefill_tps", "e2e_tps", "ttft_s", "avg_accept")}
        d["wall_tps"] = stats_summary([r["per_process_wall_tps"].get(pid) for r in rows])
        dispersion["per_process"][pid] = d
    return {
        "mode": "soak",
        "target_seconds": args.soak_seconds,
        "elapsed_s": round(elapsed_s, 6),
        "measured_rounds": len(rows),
        "requests_measured": len(rows) * 2 * len(prompts),
        "requests_warmup": len(prompts) * 2 if warmup_row is not None else 0,
        "total_tokens": total_tokens,
        "wall_tps_soak": round(total_tokens / elapsed_s, 3) if elapsed_s > 0 else None,
        "aborted": aborted,
        "rounds": rows,
        "warmup": warmup_row,
        "dispersion": dispersion,
        "reference": {
            **ref_info,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
        },
        "notes": {
            "wall": "real common round window min(submitted) to max(finished) across both replicas; "
                    "time.monotonic() host timestamps in every response record",
            "soak_stop": "warmup round 0 + whole measured rounds until "
                         "(last_finished - first_submitted of first measured round) >= target_seconds",
            "rounds": "per-round combined and per-process active speeds + wall; "
                      "dispersion=(max-min)/median over all measured rounds",
            "reference": "every response ID including warmup checked against single-card reference",
        },
    }


def run_soak_replicas(args, commands, envs, out_dir, prompts, id_lists, manifest_procs,
                      progress, errors, numa_descs, ref_map, ref_info):
    deadline = time.monotonic() + args.timeout
    procs = []
    measured_rows = []
    warmup_row = None
    mismatches_all = []
    aborted = False
    try:
        for idx in range(2):
            pid = f"gpu{idx}"
            raw_path = out_dir / "raw" / f"{pid}.serve-stdin.log"
            proc = EngineProcess(pid, idx, str(idx), commands[idx], envs[idx], raw_path, args.timeout)
            manifest_procs.append({"id": pid, "gpu": idx, "visible_devices": str(idx),
                                   "command": [str(x) for x in commands[idx]],
                                   "numa_policy": numa_descs[idx], "raw_log": str(raw_path),
                                   "rc": None})
            procs.append(proc)
        for proc in procs:
            proc.wait_ready(deadline)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            rnd = 0
            soak_start = None
            while True:
                if rnd > 0:
                    for proc in procs:
                        rc = proc.proc.poll()
                        if rc is not None:
                            raise RuntimeError(f"{proc.id}: engine exited prematurely rc={rc}")
                barrier = threading.Barrier(3)
                futures = [pool.submit(soak_round_worker, proc, args, prompts, id_lists,
                                       rnd, deadline, barrier, progress, ref_map) for proc in procs]
                try:
                    barrier.wait(timeout=120)
                except threading.BrokenBarrierError:
                    errors.append(f"round {rnd}: barrier failed")
                    aborted = True
                    break
                round_recs = []
                round_mism = []
                round_errors = []
                for fut in futures:
                    recs, mism, err = fut.result()
                    round_recs.extend(recs)
                    round_mism.extend(mism)
                    if err:
                        round_errors.append(err)
                for mm in round_mism:
                    errors.append(
                        f"round {rnd} {mm['process']} prompt {mm['prompt_index']} "
                        f"({mm['prompt_id']}): reference ID mismatch at index "
                        f"{mm['first_diff_index']} expected {mm['expected']} got {mm['got']}")
                    mismatches_all.append(mm)
                if round_errors or len(round_recs) != 2 * len(prompts):
                    errors.extend(round_errors)
                    errors.append(f"round {rnd}: incomplete/aborted round "
                                  f"({len(round_recs)}/{2 * len(prompts)} responses)")
                    aborted = True
                    break
                # round boundary: both workers finished, flush archive streams
                progress.flush()
                for proc in procs:
                    proc.raw.flush()
                if rnd == 0:
                    warmup_row = build_soak_round_row(0, round_recs, prompts, args.max_new, None)
                    warmup_row["reference_mismatches"] = len(round_mism)
                else:
                    first = min(r["submitted"] for r in round_recs)
                    if soak_start is None:
                        soak_start = first
                    row = build_soak_round_row(rnd, round_recs, prompts, args.max_new, soak_start)
                    row["reference_mismatches"] = len(round_mism)
                    measured_rows.append(row)
                    last = max(r["finished"] for r in round_recs)
                    if last - soak_start >= args.soak_seconds:
                        break
                rnd += 1
    finally:
        for proc, info in zip(procs, manifest_procs):
            premature = proc.proc.poll()
            proc.close()
            info["rc"] = proc.rc
            if premature is not None:
                errors.append(f"{proc.id}: engine exited prematurely before QUIT rc={premature}")
            elif proc.rc != 0:
                errors.append(f"{proc.id}: engine exited rc={proc.rc}")
    metrics = summarize_soak(measured_rows, warmup_row, args, prompts, args.max_new,
                             mismatches_all, ref_info, aborted)
    metrics["requests_total"] = metrics["requests_measured"] + metrics["requests_warmup"]
    return metrics


def parse_args():
    p = argparse.ArgumentParser(description="Two-GPU E2E panel runner inside a held GPU-run lock (Q4SM_RUN_DIR set)")
    p.add_argument("--mode", required=True, choices=("nospec", "dflash2"))
    p.add_argument("--layout", choices=("single", "replicas", "pp2", "tp2"), default="single")
    p.add_argument("--gpu", type=int, choices=(0, 1), default=0, help="GPU for --layout single")
    p.add_argument("--engine", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ple", required=True)
    p.add_argument("--dflash", default=None)
    p.add_argument("--out-dir", default=None,
                   help="output subdir inside $Q4SM_RUN_DIR (default: $Q4SM_RUN_DIR/e2e)")
    p.add_argument("--prompts-dir", default=str(DEFAULT_PROMPTS_DIR))
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--max-seq", type=int, default=65536)
    p.add_argument("--timeout", type=float, default=2400.0,
                   help="overall cell timeout in seconds")
    p.add_argument("--transport", choices=("ids-file", "serve-stdin"), default=None)
    p.add_argument("--numa", choices=("auto", "none"), default="auto",
                   help="auto: numactl --cpunodebind=N --preferred=N for single/replicas")
    p.add_argument("--soak-seconds", type=float, default=0.0,
                   help="soak mode (replicas/serve-stdin only): after warmup run whole measured "
                        "rounds until elapsed >= seconds; 0 keeps normal 4-round panel")
    p.add_argument("--reference-responses", default=None,
                   help="single-card reference responses.jsonl for per-response ID check in soak mode")
    p.add_argument("--pp2-overlap", action="store_true",
                   help="pass --pp2-overlap to the PP2 engine (layout pp2 only)")
    p.add_argument("--rounds", type=int, choices=(3, 4), default=4,
                   help="panel rounds: 4 = full protocol (round 0 warmup + 1..3 measured, 56 req); "
                        "3 = short panel (round 0 warmup + 1..2 measured, 42 req)")
    p.add_argument("--topology", choices=("auto", "1gpu", "2gpu-pcie-nop2p", "2gpu-nvlink"),
                   default="auto",
                   help="explicit topology label stored in manifest/summary; auto => 1gpu for single, "
                        "2gpu-pcie-nop2p for pp2/replicas")
    p.add_argument("--quant", default=None, help="quant label stored in manifest/summary (e.g. IQ4_XS, Q8_0)")
    p.add_argument("--engine-name", default=None, help="engine label stored in manifest/summary")
    p.add_argument("--model-name", default=None, help="model label stored in manifest/summary")
    p.add_argument("--engine-arg", action="append", default=[],
                   help="extra explicit engine argument (repeatable; use --engine-arg=--flag form)")
    p.add_argument("--engine-env", action="append", default=[],
                   help="explicit Q4SM_*/QWEN4_* KEY=VALUE for the engine (repeatable)")
    args = p.parse_args()
    if args.pp2_overlap and args.layout != "pp2":
        raise SystemExit("--pp2-overlap requires --layout pp2")
    env_map = {}
    for kv in args.engine_env:
        if "=" not in kv:
            raise SystemExit(f"bad --engine-env {kv!r} (expected KEY=VALUE)")
        k, v = kv.split("=", 1)
        if not (k.startswith("Q4SM_") or k.startswith("QWEN4_")) or k == "Q4SM_RUN_DIR":
            raise SystemExit(f"illegal --engine-env key {k!r}")
        env_map[k] = v
    args.engine_env_map = env_map
    args.measured_rounds = tuple(range(1, args.rounds))
    args.warmup_round = 0
    if args.rounds == 3 and args.soak_seconds > 0:
        raise SystemExit("--rounds 3 is not supported with --soak-seconds")
    if args.topology == "auto":
        args.topology = ("1gpu" if args.layout == "single" else
                         ("2gpu-nvlink" if args.layout == "tp2" else "2gpu-pcie-nop2p"))
    if args.topology == "1gpu" and args.layout != "single":
        raise SystemExit("--topology 1gpu requires --layout single")
    if args.topology.startswith("2gpu") and args.layout not in ("pp2", "replicas", "tp2"):
        raise SystemExit(f"--topology {args.topology} requires --layout pp2/replicas/tp2")
    if args.layout == "tp2" and args.topology == "2gpu-pcie-nop2p":
        raise SystemExit("--layout tp2 requires --topology 2gpu-nvlink "
                         "(bidirectional peer access + native peer atomics)")
    if args.layout in ("tp2", "pp2") and args.transport == "serve-stdin":
        raise SystemExit(f"--layout {args.layout} supports --transport ids-file only")
    if args.layout == "replicas":
        if args.transport not in (None, "serve-stdin"):
            raise SystemExit("--layout replicas requires --transport serve-stdin")
        args.transport = "serve-stdin"
    elif args.transport is None:
        args.transport = "ids-file"
    if args.mode == "dflash2" and not args.dflash:
        raise SystemExit("--mode dflash2 requires --dflash")
    owned_flags = ("--model", "--ple-gguf", "--dflash")
    for tok in args.engine_arg or []:
        if tok in owned_flags or any(tok.startswith(f + "=") for f in owned_flags):
            raise SystemExit(
                f"--engine-arg may not override runner-owned flag {tok!r} "
                "(use --model/--ple/--dflash instead)")
    if args.max_new < 2:
        raise SystemExit("--max-new must be >= 2 (one-token panels have no decode interval)")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise SystemExit("invalid --timeout (must be finite and > 0)")
    if not math.isfinite(args.soak_seconds) or args.soak_seconds < 0:
        raise SystemExit("--soak-seconds must be finite and >= 0")
    if args.soak_seconds > 0:
        if args.layout != "replicas":
            raise SystemExit("--soak-seconds is supported only with --layout replicas")
        if not args.reference_responses:
            raise SystemExit("--soak-seconds requires --reference-responses PATH")
        if args.timeout <= args.soak_seconds + 60.0:
            raise SystemExit("--soak-seconds requires --timeout > soak duration + 60s load margin")
    elif args.reference_responses:
        raise SystemExit("--reference-responses requires --soak-seconds")
    return args


def main():
    args = parse_args()
    run_dir_raw = os.environ.get("Q4SM_RUN_DIR")
    if not run_dir_raw:
        print("error: invoke inside a held GPU-run lock (Q4SM_RUN_DIR missing; no flock taken here)",
              file=sys.stderr)
        return 2
    run_dir = Path(run_dir_raw).resolve(strict=True)
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        print(f"error: {meta_path} missing (invoke inside a held GPU-run lock)", file=sys.stderr)
        return 2
    meta = json.loads(meta_path.read_text())
    if meta.get("status") != "running" or ("pgid" in meta and meta["pgid"] != os.getpgid(0)):
        print("error: run metadata does not own this running process group", file=sys.stderr)
        return 2
    forbidden_dirs = [Path(p) for p in
                      os.environ.get("Q4SM_FORBIDDEN_RUN_DIRS", "").split(":") if p]

    def under_forbidden(path):
        for forbidden in forbidden_dirs:
            try:
                path.relative_to(forbidden.resolve())
                return True
            except ValueError:
                pass
        return False

    if under_forbidden(run_dir):
        print(f"error: refusing Q4SM_RUN_DIR under a forbidden directory: {run_dir}",
              file=sys.stderr)
        return 2
    if args.out_dir:
        out_dir = (Path(args.out_dir) if Path(args.out_dir).is_absolute()
                   else run_dir / args.out_dir).resolve()
    else:
        out_dir = run_dir / "e2e"
    try:
        out_dir.relative_to(run_dir)
    except ValueError:
        print("error: --out-dir must be inside $Q4SM_RUN_DIR (own run directory)", file=sys.stderr)
        return 2
    if under_forbidden(out_dir):
        print(f"error: refusing --out-dir under a forbidden directory: {out_dir}",
              file=sys.stderr)
        return 2
    hist_out = args.engine_env_map.get("Q4SM_HIST_OUT")
    if hist_out:
        hist_path = Path(hist_out).resolve()
        try:
            hist_path.relative_to(run_dir)
        except ValueError:
            print(f"error: Q4SM_HIST_OUT must be inside $Q4SM_RUN_DIR: {hist_path}",
                  file=sys.stderr)
            return 2
        if under_forbidden(hist_path):
            print(f"error: refusing Q4SM_HIST_OUT under a forbidden directory: {hist_path}",
                  file=sys.stderr)
            return 2
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"error: out-dir already exists: {out_dir}", file=sys.stderr)
        return 2
    (out_dir / "raw").mkdir()

    args.engine = Path(args.engine).resolve(strict=True)
    args.model = Path(args.model).resolve(strict=True)
    args.ple = Path(args.ple).resolve(strict=True)
    if args.dflash:
        args.dflash = Path(args.dflash).resolve(strict=True)
    if args.reference_responses:
        try:
            args.reference_responses = Path(args.reference_responses).resolve(strict=True)
        except OSError as e:
            print(f"error: reference responses not found: {e}", file=sys.stderr)
            return 2
    if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
        print(f"error: engine not executable: {args.engine}", file=sys.stderr)
        return 2
    for label, path in (("model", args.model), ("ple", args.ple),
                        ("dflash", args.dflash), ("reference", args.reference_responses)):
        if path is not None and not Path(path).is_file():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 2
    try:
        protocol = protocol_name(args.ple, args.transport, args.rounds)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    errors = []
    lock = threading.Lock()
    progress = Progress(out_dir / "responses.jsonl", errors, lock)
    started = utc_now()
    engine_sha = sha256_file(args.engine)
    engine_name = args.engine_name or Path(args.engine).name
    model_name = args.model_name or Path(args.model).name
    quant_label = args.quant or Path(args.model).stem
    overlap_label = "on" if args.pp2_overlap else "off"
    manifest = {
        "status": "running", "started_utc": started, "run_dir": str(run_dir),
        "gpu_run_meta": meta, "script": str(Path(__file__).resolve()),
        "protocol_name": protocol,
        "topology": args.topology,
        "engine": engine_name, "engine_path": str(args.engine), "engine_sha256": engine_sha,
        "model": model_name, "model_path": str(args.model),
        "quant": quant_label,
        "mode": args.mode, "overlap": overlap_label,
        "rounds": args.rounds, "warmup_round": args.warmup_round,
        "measured_rounds": list(args.measured_rounds),
        "layout": args.layout, "transport": args.transport,
        "paths": {
            "engine": dict(file_info(args.engine), sha256=engine_sha),
            "model": file_info(args.model), "ple": file_info(args.ple),
            "dflash": file_info(args.dflash) if args.dflash else None,
        },
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                 if not (not args.soak_seconds and k in ("soak_seconds", "reference_responses"))},
        "processes": [],
        "errors": errors,
    }
    summary = {"protocol": protocol, "topology": args.topology,
               "engine": engine_name, "engine_path": str(args.engine), "engine_sha256": engine_sha,
               "model": model_name, "model_path": str(args.model),
               "quant": quant_label, "mode": args.mode, "overlap": overlap_label,
               "rounds": args.rounds, "warmup_round": args.warmup_round,
               "measured_rounds": list(args.measured_rounds),
               "layout": args.layout,
               "transport": args.transport, "max_new": args.max_new, "max_seq": args.max_seq,
               "errors": errors}
    try:
        proto_info, prompts, id_lists = load_protocol(args.prompts_dir, errors, args.rounds)
        manifest["protocol"] = proto_info
        summary["protocol_info"] = proto_info
        ids_rounds = Path(args.prompts_dir).resolve() / "panel-ids-rounds.txt"
        if args.rounds == 3:
            # Short panel: feed the engine only the first 3 rounds (round 0 warmup
            # + rounds 1-2 measured = 42 requests). Source file SHA-256 was verified
            # above; the derived prefix is archived next to the cell outputs.
            src_lines = [ln for ln in ids_rounds.read_text().splitlines() if ln.strip()]
            short_path = out_dir / "panel-ids-short3.txt"
            short_path.write_text("\n".join(src_lines[:args.rounds * len(prompts)]) + "\n")
            ids_rounds = short_path
            proto_info["short3_derived_ids"] = {
                "path": str(short_path),
                "sha256": sha256_file(short_path),
                "lines": args.rounds * len(prompts),
            }
        max_new = args.max_new
        soak_ref_map = None
        soak_ref_info = None
        if args.soak_seconds > 0:
            soak_ref_info = dict(file_info(args.reference_responses),
                                 sha256=sha256_file(args.reference_responses))
            manifest["soak_reference"] = soak_ref_info
            summary["soak_seconds"] = args.soak_seconds
            soak_ref_map = load_soak_reference(args.reference_responses, prompts, max_new, args.mode)
        deadline = time.monotonic() + args.timeout
        nodes = {}
        if args.numa == "auto" and args.layout not in ("pp2", "tp2"):
            nodes = gpu_numa_nodes()
            manifest["gpu_numa_nodes"] = nodes

        if args.layout in ("single", "pp2", "tp2"):
            if args.layout == "single":
                proc_id = f"gpu{args.gpu}"
                gpus = [args.gpu]
                visible = str(args.gpu)
                numa_desc = numa_prefix(args.gpu, args.numa, nodes) if args.numa == "auto" else "none"
            elif args.layout == "pp2":
                proc_id = "pp2"
                gpus = [0, 1]
                visible = "0,1"
                numa_desc = "none (pp2 process sees 0,1; external numactl if needed)"
            else:
                proc_id = "tp2"
                gpus = [0, 1]
                visible = "0,1"
                numa_desc = "none (tp2 process sees 0,1; per-rank NUMA binding inside engine)"
            base_cmd = engine_command(args, args.transport, ids_rounds)
            command = (numa_desc + base_cmd) if isinstance(numa_desc, list) else base_cmd
            numa_text = " ".join(numa_desc) if isinstance(numa_desc, list) else numa_desc
            env = child_env(visible, args.engine_env_map)
            proc_info = {}
            manifest["processes"].append(proc_info)
            summary["gpus"] = gpus
            summary["visible_devices"] = visible
            if args.transport == "ids-file":
                records = run_ids_file(args, proc_id, args.gpu if args.layout == "single" else None,
                                       visible, command, env, out_dir, prompts, id_lists,
                                       proc_info, progress, errors, numa_text)
            else:
                records = run_serve_single(args, proc_id,
                                           args.gpu if args.layout == "single" else None,
                                           visible, command, env, out_dir, prompts, id_lists,
                                           proc_info, progress, errors, numa_text)
            if records:
                metrics = summarize_records(records, prompts, max_new, args.mode,
                                            args.measured_rounds)
                if args.transport == "serve-stdin":
                    pids = sorted({r["process"] for r in records})
                    round_wall, wall_med, wall_disp = build_round_wall(
                        records, prompts, max_new, pids, args.measured_rounds)
                    metrics["round_wall"] = round_wall
                    metrics["wall_tps_median"] = round(wall_med, 3) if wall_med is not None else None
                    metrics["wall_tps_dispersion"] = wall_disp
                    metrics["notes"] = {
                        "round_wall": "14*max_new tokens / actual round window "
                                      "(first host submit to last DONE, measured rounds only)",
                        "warmup": "round 0 (14 prompts) excluded from measured aggregates/wall",
                    }
                summary["metrics"] = metrics
            else:
                summary["metrics"] = None
                errors.append("no parsed records")
            summary["records"] = len(records)
        else:
            nodes = nodes if nodes else (gpu_numa_nodes() if args.numa == "auto" else {})
            commands, envs, numa_descs, texts = [], [], [], []
            for gpu in (0, 1):
                prefix = numa_prefix(gpu, args.numa, nodes) if args.numa == "auto" else []
                commands.append(prefix + engine_command(args, "serve-stdin", ids_rounds))
                envs.append(child_env(str(gpu), args.engine_env_map))
                numa_descs.append(prefix)
                texts.append(" ".join(prefix) if prefix else "none")
            manifest["gpu_numa_nodes"] = nodes
            # Pass the manifest list directly so process entries survive a
            # spawn failure in the second replica (no post-hoc extend).
            manifest_procs = manifest["processes"]
            summary["gpus"] = [0, 1]
            summary["visible_devices"] = ["0", "1"]
            if args.soak_seconds > 0:
                soak_metrics = run_soak_replicas(
                    args, commands, envs, out_dir, prompts, id_lists, manifest_procs,
                    progress, errors, texts, soak_ref_map, soak_ref_info)
                summary["metrics"] = {"replicas": soak_metrics}
                summary["records"] = soak_metrics.get("requests_total", 0)
            else:
                records = run_replicas(args, commands, envs, out_dir, prompts, id_lists,
                                       manifest_procs, progress, errors, texts)
                if records:
                    summary["metrics"] = {"replicas": summarize_replicas(
                        records, prompts, max_new, args.mode, args.measured_rounds)}
                else:
                    summary["metrics"] = None
                    errors.append("no parsed replica records")
                summary["records"] = len(records)
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
    finally:
        progress.close()
        manifest["ended_utc"] = utc_now()
        manifest["status"] = "ok" if not errors else "failed"
        manifest["errors"] = errors
        summary["ended_utc"] = manifest["ended_utc"]
        summary["status"] = manifest["status"]
        summary["errors"] = errors
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": manifest["status"], "out_dir": str(out_dir),
                      "summary": str(out_dir / "summary.json"),
                      "errors": errors}, ensure_ascii=False), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
