import struct
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import (
    EngineWorker,
    LightweightQwen4Tokenizer,
    _lcp_and_crc32,
    _prompt_to_i64_array,
    binary_supports_prefix_cache,
    make_handler,
)


MOCK_DELTA_WORKER = r"""
import array
import json
import sys
import zlib

advertise_delta = ("--delta" in sys.argv)
inject_mismatch_once = ("--mismatch-once" in sys.argv)
log_path = sys.argv[sys.argv.index("--log") + 1]

if advertise_delta:
    print("CAPS cancel_sigusr1 delta_prompt", flush=True)
else:
    print("CAPS cancel_sigusr1", flush=True)
print("READY", flush=True)

last_prompt = []
mismatched = False

def crc32_i64(ids):
    arr = array.array("q", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return zlib.crc32(arr.tobytes()) & 0xFFFFFFFF

with open(log_path, "a", encoding="utf-8") as logf:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        parts = line.split()
        cmd = parts[0]
        is_delta = cmd in ("GEN_D", "GEN_DS")
        if cmd == "GEN_S":
            ids = [int(x) for x in parts[8].split(",") if x]
        elif cmd == "GEN_DS":
            plen = int(parts[8])
            crc = int(parts[9], 16)
            suf_s = parts[10]
            if inject_mismatch_once and not mismatched:
                mismatched = True
                logf.write(json.dumps({"cmd": cmd, "status": "mismatch"}) + "\n")
                logf.flush()
                print("ERR prefix_mismatch", flush=True)
                continue
            if plen > len(last_prompt) or crc32_i64(last_prompt[:plen]) != crc:
                print("ERR prefix_mismatch", flush=True)
                continue
            suf = [] if suf_s == "-" else [int(x) for x in suf_s.split(",") if x]
            ids = last_prompt[:plen] + suf
        elif cmd == "GEN":
            ids = [int(x) for x in parts[4].split(",") if x]
        elif cmd == "GEN_D":
            plen = int(parts[4])
            crc = int(parts[5], 16)
            suf_s = parts[6]
            if plen > len(last_prompt) or crc32_i64(last_prompt[:plen]) != crc:
                print("ERR prefix_mismatch", flush=True)
                continue
            suf = [] if suf_s == "-" else [int(x) for x in suf_s.split(",") if x]
            ids = last_prompt[:plen] + suf
        else:
            print("ERR bad_request", flush=True)
            continue

        last_prompt = ids
        logf.write(json.dumps({"cmd": cmd, "len": len(ids), "tail": ids[-4:]}) + "\n")
        logf.flush()
        print("T 42", flush=True)
        print("DONE 1 1000.0 100.0 1.000", flush=True)
"""


class _FakeEnc:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class _FakeHFTokenizer:
    """Deterministic tokenizer that splits strictly on `<|im_end|>` like Qwen4's added special token."""

    IM_END = "<|im_end|>"
    IM_END_ID = 248046

    def __init__(self):
        self.calls = []

    def token_to_id(self, tok):
        return self.IM_END_ID if tok == self.IM_END else None

    def encode(self, text, add_special_tokens=False):
        self.calls.append(text)
        ids = []
        offsets = []
        i = 0
        n = len(text)
        m = len(self.IM_END)
        while i < n:
            if text.startswith(self.IM_END, i):
                ids.append(self.IM_END_ID)
                offsets.append((i, i + m))
                i += m
            else:
                ids.append(ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
        return _FakeEnc(ids, offsets)


class TestServeFastpath(unittest.TestCase):
    def test_tcp_nodelay_enabled(self):
        handler_cls = make_handler(Mock())
        self.assertTrue(getattr(handler_cls, "disable_nagle_algorithm", False))

    def test_binary_supports_prefix_cache_probe(self):
        with tempfile.TemporaryDirectory() as td:
            yes_bin = Path(td) / "engine_yes"
            no_bin = Path(td) / "engine_no"
            yes_bin.write_bytes(b"\x00ELF...--prefix-cache-slots\x00...")
            no_bin.write_bytes(b"\x00ELF...--max-seq\x00...")
            self.assertTrue(binary_supports_prefix_cache(yes_bin))
            self.assertFalse(binary_supports_prefix_cache(no_bin))
            self.assertFalse(binary_supports_prefix_cache(Path(td) / "missing_bin"))

    def test_lcp_and_crc32_matches_ieee_le_int64(self):
        base = [1, 2, 3, 248046, 0x123456789ABCDEF] + list(range(100, 220))
        a = _prompt_to_i64_array(base + [999, 1000])
        b = _prompt_to_i64_array(base + [777, 888, 889])
        lcp, crc = _lcp_and_crc32(a, b)
        self.assertEqual(lcp, len(base))
        expected_crc = zlib.crc32(struct.pack(f"<{len(base)}q", *base)) & 0xFFFFFFFF
        self.assertEqual(crc, expected_crc)

        # Disjoint prompts
        lcp0, crc0 = _lcp_and_crc32(_prompt_to_i64_array([10, 20]), _prompt_to_i64_array([99, 20]))
        self.assertEqual((lcp0, crc0), (0, 0))

        # Exact match
        lcp_eq, crc_eq = _lcp_and_crc32(a, a)
        self.assertEqual(lcp_eq, len(a))
        self.assertEqual(crc_eq, zlib.crc32(struct.pack(f"<{len(a)}q", *(base + [999, 1000]))) & 0xFFFFFFFF)

    def test_incremental_im_end_bpe_cache_is_bit_exact(self):
        tok = LightweightQwen4Tokenizer.__new__(LightweightQwen4Tokenizer)
        fake = _FakeHFTokenizer()
        tok._tok = fake
        tok._im_end_id = _FakeHFTokenizer.IM_END_ID
        tok._cache_lock = threading.Lock()
        tok._cache_rendered = ""
        tok._cache_ids = []
        tok._cache_bounds = []

        t1 = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        r1 = tok._encode_with_im_end_cache(t1)
        self.assertEqual(r1, fake.encode(t1).ids)
        fake.calls.clear()

        # Exact duplicate hits O(1) cache without touching the tokenizer.
        r1_dup = tok._encode_with_im_end_cache(t1)
        self.assertEqual(r1_dup, r1)
        self.assertEqual(fake.calls, [])

        # Multi-turn append re-encodes only the suffix after the last `<|im_end|>`.
        t2 = t1 + "world<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
        r2 = tok._encode_with_im_end_cache(t2)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0], "\n<|im_start|>assistant\nworld<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(r2, _FakeHFTokenizer().encode(t2).ids)
        fake.calls.clear()

        # Branch divergence at turn 2 reuses turn 1's `<|im_end|>` boundary cleanly.
        t2_alt = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nalt<|im_end|>\n"
        r2_alt = tok._encode_with_im_end_cache(t2_alt)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0], "\n<|im_start|>assistant\nalt<|im_end|>\n")
        self.assertEqual(r2_alt, _FakeHFTokenizer().encode(t2_alt).ids)
        fake.calls.clear()

        # Complete cache miss re-encodes full prompt cleanly.
        t_other = "<|im_start|>system\nbrand new<|im_end|>\n"
        r_other = tok._encode_with_im_end_cache(t_other)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0], t_other)
        self.assertEqual(r_other, _FakeHFTokenizer().encode(t_other).ids)

    def test_engine_worker_delta_ipc_and_mismatch_retry(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mock_worker.py"
            log_file = Path(td) / "log.jsonl"
            script.write_text(MOCK_DELTA_WORKER, encoding="utf-8")

            worker = EngineWorker(
                [sys.executable, str(script), "--delta", "--mismatch-once", "--log", str(log_file)],
                default_mode="dflash2",
                sampling_enabled=True,
            )
            try:
                self.assertTrue(worker.delta_prompt_supported)
                p1 = list(range(1000, 1100))
                p2 = p1 + [2001, 2002, 2003]
                p3 = list(p2)  # exact same prompt -> suffix "-"

                # Turn 1: cold -> GEN_S
                ev1 = list(worker.stream_tokens(p1, 4, []))
                self.assertEqual(ev1[-1][0], "done")

                # Turn 2: delta -> mock injects ERR prefix_mismatch once -> auto-retries with GEN_S
                ev2 = list(worker.stream_tokens(p2, 4, []))
                self.assertEqual(ev2[-1][0], "done")

                # Turn 3: identical prompt -> GEN_DS with "-" suffix succeeds directly
                ev3 = list(worker.stream_tokens(p3, 4, []))
                self.assertEqual(ev3[-1][0], "done")

                # Turn 4: new suffix -> GEN_DS succeeds directly
                p4 = p3 + [3001, 3002]
                ev4 = list(worker.stream_tokens(p4, 4, []))
                self.assertEqual(ev4[-1][0], "done")
            finally:
                worker.stop()

            records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["cmd"] for r in records], ["GEN_S", "GEN_DS", "GEN_S", "GEN_DS", "GEN_DS"])
            self.assertEqual(records[1]["status"], "mismatch")
            self.assertEqual(records[2]["len"], len(p2))
            self.assertEqual(records[3]["len"], len(p3))
            self.assertEqual(records[4]["len"], len(p4))
            self.assertEqual(records[4]["tail"], [2002, 2003, 3001, 3002])

    def test_engine_worker_delta_ipc_greedy_and_legacy_fallback(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mock_worker.py"
            script.write_text(MOCK_DELTA_WORKER, encoding="utf-8")

            # Greedy (sampling_enabled=False) with delta_prompt
            log_greedy = Path(td) / "greedy.jsonl"
            w_greedy = EngineWorker(
                [sys.executable, str(script), "--delta", "--log", str(log_greedy)],
                default_mode="dflash2",
                sampling_enabled=False,
            )
            try:
                p1 = list(range(100, 180))
                p2 = p1 + [555, 666]
                list(w_greedy.stream_tokens(p1, 4, []))
                list(w_greedy.stream_tokens(p2, 4, []))
            finally:
                w_greedy.stop()
            rec_g = [json.loads(l) for l in log_greedy.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["cmd"] for r in rec_g], ["GEN", "GEN_D"])
            self.assertEqual(rec_g[1]["tail"], [178, 179, 555, 666])

            # Legacy binary without delta_prompt cap
            log_legacy = Path(td) / "legacy.jsonl"
            w_legacy = EngineWorker(
                [sys.executable, str(script), "--log", str(log_legacy)],
                default_mode="dflash2",
                sampling_enabled=True,
            )
            try:
                self.assertFalse(w_legacy.delta_prompt_supported)
                p1 = list(range(100, 180))
                p2 = p1 + [777]
                list(w_legacy.stream_tokens(p1, 4, []))
                list(w_legacy.stream_tokens(p2, 4, []))
            finally:
                w_legacy.stop()
            rec_l = [json.loads(l) for l in log_legacy.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["cmd"] for r in rec_l], ["GEN_S", "GEN_S"])


if __name__ == "__main__":
    unittest.main()
