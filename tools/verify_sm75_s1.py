#!/usr/bin/env python3
"""Verify S1 nospec repeatability on an exclusively reserved, idle sm_75 GPU.

The caller must hold the stand's GPU lock and check availability before launch.
Only sanitized measurements/IDs go into --output; --raw-log must stay private.
This checks S1, not speculative parity or model quality (S2/S4).
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Engine:
    def __init__(self, command, timeout, raw):
        self.proc = subprocess.Popen(command, env=dict(os.environ, Q4SM_PF_CHUNK="1"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.lines = queue.Queue()
        self.timeout = timeout
        self.raw = raw
        self.banner = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            deadline = time.monotonic() + timeout
            while True:
                line = self.line(deadline)
                # Store only explicitly recognized, path-free diagnostics.
                if line.startswith(("GPU: ", "Ready! ", "sm_75 S1:", "sm_75 S3:", "CUDA Graphs captured")):
                    self.banner.append(line)
                if line == "READY":
                    break
            if not any(x.startswith(("sm_75 S1:", "sm_75 S3: pf_chunk=1 ")) for x in self.banner):
                raise RuntimeError("Engine did not report the sm_75 S1 path")
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.proc.stdout:
            if self.raw:
                self.raw.write(line)
                self.raw.flush()
            self.lines.put(line.rstrip("\r\n"))
        self.lines.put(None)

    def line(self, deadline):
        try:
            line = self.lines.get(timeout=max(0.001, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError("Engine response timed out") from None
        if line is None:
            raise RuntimeError("Engine exited before completing the response; inspect private log")
        return line

    def generate(self, name, ids, count):
        start = time.monotonic()
        self.proc.stdin.write(f"GEN nospec {count} -1 {','.join(map(str, ids))}\n")
        self.proc.stdin.flush()
        deadline = start + self.timeout
        out, first = [], None
        while True:
            line = self.line(deadline)
            if line.startswith("T "):
                out.append(int(line[2:]))
                if first is None:
                    first = time.monotonic() - start
                    print(f"FIRST_TOKEN {name}: {out[0]}", flush=True)
            elif line.startswith("DONE "):
                parts = line.split()
                if len(parts) != 5 or int(parts[1]) != len(out) or len(out) != count:
                    raise RuntimeError("Unexpected generated token count")
                tps = float(parts[3])
                if tps <= 0 or any(x < 0 or x >= 248320 for x in out):
                    raise RuntimeError("Invalid decode rate or output ID")
                return {"name": name, "prompt_tokens": len(ids), "prompt_ids": ids,
                        "generated_ids": out, "generated_tokens": len(out),
                        "decode_tokens": len(out) - 1, "decode_tok_s": tps,
                        "prefill_tok_s": float(parts[2]), "observed_ttft_s": first,
                        "decode_rate_source": "engine (generated_tokens - 1) / dec_sec; rounded to 0.1"}
            elif line.startswith("ERR "):
                raise RuntimeError("Engine rejected the S1 request")

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()  # Only this harness's child process.
                    self.proc.wait(timeout=5)
        self.reader.join(timeout=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--prompts", required=True, help="JSON list of {name, ids}")
    ap.add_argument("--sha", required=True, help="Exact source commit of the tested binary")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--raw-log", type=Path)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="Skip the two long boundary prompts")
    args = ap.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.sha) or args.max_new < 4:
        ap.error("A full source SHA and --max-new >= 4 are required")
    prompts = json.loads(Path(args.prompts).read_text())
    if not prompts or any(not p["ids"] or any(not isinstance(i, int) or i < 0 or i >= 248320
                                             for i in p["ids"]) for p in prompts):
        ap.error("Prompts must contain nonempty lists of valid token IDs")
    if not args.quick:
        # Synthetic repeated-token prefix: exercises dense -> sparse selection,
        # both during graph decode and during serial prefill. Not a quality test.
        suffix = prompts[0]["ids"]
        for length in (2050, 2052):
            prompts.append({"name": f"boundary_{length}",
                            "ids": [198] * (length - len(suffix)) + suffix})
    names = [p["name"] for p in prompts]
    if len(names) != len(set(names)):
        ap.error("Prompt names must be unique, including generated boundary_2050 and boundary_2052")
    command = [args.engine, "--model", args.model, "--ple-gguf", args.ple_gguf,
               "--mode", "nospec", "--no-wy", "--kv", "bf16", "--max-seq", "4096",
               "--temp", "0", "--seed", "42", "--stop-ids", "-1", "--serve-stdin"]
    report = {"schema": 1, "stage": "S1", "status": "running",
              "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "source_sha": args.sha, "engine_sha256": sha256(args.engine),
              "model_sha256": sha256(args.model), "ple_sha256": sha256(args.ple_gguf),
              "parameters": {"mode": "nospec", "gpu_count": 1, "prompt_batch": 1,
                             "wy": False, "drafter": False, "kv": "bf16", "max_seq": 4096,
                             "temperature": 0, "seed": 42, "stop_ids": [-1],
                             "max_new": args.max_new, "serve_stdin": True, "stream_tokens": True,
                             "warmup": "engine startup: two-token prompt, four nospec outputs before READY"},
              "limitations": ["S1 repeatability only; Gate A and Gate B are not validated",
                               "Rough decode rate includes T-line output and host synchronization"],
              "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    raw = args.raw_log.open("w") if args.raw_log else None
    engine = None
    try:
        save()
        for process in range(2):
            engine = Engine(command, args.timeout, raw)
            report.setdefault("engine_banners", []).append(engine.banner)
            for repeat in range(2 if process == 0 else 1):
                for prompt in prompts:
                    record = engine.generate(prompt["name"], prompt["ids"], args.max_new)
                    record.update(process=process, repeat=repeat)
                    previous = next((r for r in report["runs"] if r["name"] == record["name"]), None)
                    record["repeat_matches"] = (None if previous is None else
                                                previous["generated_ids"] == record["generated_ids"])
                    report["runs"].append(record)
                    save()  # Preserve the first measured speed immediately.
                    print(f"MEASURED {record['name']}: {record['decode_tok_s']} tok/s; "
                          f"prompt={record['prompt_tokens']}; repeat={record['repeat_matches']}", flush=True)
                    if record["repeat_matches"] is False:
                        raise RuntimeError("Token repeatability mismatch")
            engine.close()
            if engine.proc.returncode:
                raise RuntimeError("Engine exited with a nonzero status")
            engine = None
        report["status"] = "pass"
        save()
    except BaseException as exc:
        report["status"] = "fail"
        report["failure_type"] = type(exc).__name__
        save()
        raise
    finally:
        if engine:
            engine.close()
        if raw:
            raw.close()


if __name__ == "__main__":
    main()
