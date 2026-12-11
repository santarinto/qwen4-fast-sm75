#!/usr/bin/env python3
"""
Exact full-248,320-vocab teacher-forced KL Divergence (KL(P_bf16 || P_quant)), Perplexity,
and Top-1/Top-5 agreement evaluator on real coding + tool-calling + reasoning trajectories.

Subcommands:
  1. `build-corpus`   : Tokenize a deterministic multi-domain coding/agent/reasoning corpus -> .ids + .meta.json
  2. `dump-bf16-ref`  : Compute exact uncompressed BF16 reference logits from Qwen/Qwen4-35B-A3B (PyTorch) -> .q4lg
  3. `record-dump`   : Record engine and corpus provenance beside a dump
  4. `compare`        : Compute exact FP32 KL(P_bf16 || P_quant), PPL, Top-1/Top-5 agreement across .q4lg files!
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from eval_provenance import collect_provenance, engine_gpu, sha256_file

Q4LG_MAGIC = 0x474C3451  # "Q4LG"
VOCAB_SIZE = 248320

# Deterministic real-world coding, multi-turn tool-calling, SWE diff, and science reasoning traces
CORPUS_SEQS = [
    # 1. Python algorithmic coding + reasoning
    (
        "coding_algo",
        "<|im_start|>user\nImplement a thread-safe LRU cache in Python with O(1) get/put, TTL expiration, and unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<|thought|>\nLet's design a thread-safe LRU cache with O(1) get and put plus optional TTL per key. "
        "Using a doubly linked list plus a dictionary gives strict O(1) updates, and a threading.RLock guards every mutation. "
        "We should lazily expire keys on get() and also evict expired entries when capacity is reached before dropping the LRU tail.\n</|thought|>\n"
        "```python\nimport threading\nimport time\nfrom dataclasses import dataclass\nfrom typing import Any, Dict, Optional\n\n"
        "@dataclass\nclass _Node:\n    key: Any\n    val: Any\n    expires_at: Optional[float]\n    prev: Optional['_Node'] = None\n    next: Optional['_Node'] = None\n\n"
        "class TTLLRUCache:\n    def __init__(self, capacity: int, default_ttl: Optional[float] = None):\n"
        "        if capacity <= 0:\n            raise ValueError('capacity must be > 0')\n"
        "        self.capacity = capacity\n        self.default_ttl = default_ttl\n        self._map: Dict[Any, _Node] = {}\n"
        "        self._lock = threading.RLock()\n        self._head = _Node(None, None, None)\n        self._tail = _Node(None, None, None)\n"
        "        self._head.next = self._tail\n        self._tail.prev = self._head\n\n"
        "    def _remove(self, node: _Node) -> None:\n        node.prev.next = node.next\n        node.next.prev = node.prev\n\n"
        "    def _add_front(self, node: _Node) -> None:\n        node.next = self._head.next\n        node.prev = self._head\n"
        "        self._head.next.prev = node\n        self._head.next = node\n\n"
        "    def get(self, key: Any, default: Any = None) -> Any:\n        now = time.monotonic()\n        with self._lock:\n"
        "            node = self._map.get(key)\n            if node is None:\n                return default\n"
        "            if node.expires_at is not None and node.expires_at <= now:\n                self._remove(node)\n                del self._map[key]\n                return default\n"
        "            self._remove(node)\n            self._add_front(node)\n            return node.val\n\n"
        "    def put(self, key: Any, val: Any, ttl: Optional[float] = None) -> None:\n        eff_ttl = self.default_ttl if ttl is None else ttl\n"
        "        exp = (time.monotonic() + eff_ttl) if eff_ttl is not None else None\n        with self._lock:\n"
        "            if key in self._map:\n                node = self._map[key]\n                node.val = val\n                node.expires_at = exp\n"
        "                self._remove(node)\n                self._add_front(node)\n                return\n"
        "            if len(self._map) >= self.capacity:\n                lru = self._tail.prev\n                self._remove(lru)\n                del self._map[lru.key]\n"
        "            node = _Node(key, val, exp)\n            self._map[key] = node\n            self._add_front(node)\n```\n<|im_end|>\n"
    ),
    # 2. Multi-turn OpenCode / Qwen4 XML tool-calling trajectory
    (
        "agent_toolcall",
        "<|im_start|>system\nYou are an autonomous coding agent. Use the provided tools carefully.\n"
        "# Tools\n<tools>\n<function>\n<name>read_file</name>\n<description>Read a file slice.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n<parameter><name>start</name><type>integer</type></parameter>\n</parameters>\n</function>\n"
        "<function>\n<name>edit_file</name>\n<description>Replace target text in file.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n<parameter><name>target</name><type>string</type></parameter>\n"
        "<parameter><name>replacement</name><type>string</type></parameter>\n</parameters>\n</function>\n"
        "<function>\n<name>run_tests</name>\n<description>Run pytest on a path.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n</parameters>\n</function>\n</tools><|im_end|>\n"
        "<|im_start|>user\nFix the off-by-one pagination bug in api/pagination.py and verify with pytest.<|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n<function=read_file>\n<parameter=path>api/pagination.py</parameter>\n<parameter=start>1</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\ndef paginate(items, page, per_page):\n    start = page * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end <= len(items)}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nTwo bugs are visible: `page` is 1-indexed so `start = (page - 1) * per_page`, and `has_next` should be `end < len(items)` so an exact multiple does not claim an empty trailing page.\n"
        "<tool_call>\n<function=edit_file>\n<parameter=path>api/pagination.py</parameter>\n"
        "<parameter=target>    start = page * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end <= len(items)}</parameter>\n"
        "<parameter=replacement>    if page < 1:\n        raise ValueError('page must be >= 1')\n    start = (page - 1) * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end < len(items)}</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>Edited api/pagination.py successfully.</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n<function=run_tests>\n<parameter=path>tests/test_pagination.py</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>12 passed in 0.14s</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nFixed both pagination bugs in `api/pagination.py` (1-indexed page offset + strict `end < len(items)` check) and verified all 12 tests pass.<|im_end|>\n"
    ),
    # 3. Systems / CUDA C++ engineering trace
    (
        "cuda_systems",
        "<|im_start|>user\nExplain why coalesced 16x32 tile-major packing improves INT8 Tensor Core GEMV throughput on Ampere and Blackwell GPUs, and write a clean warp-level dot reduction.<|im_end|>\n"
        "<|im_start|>assistant\nIn row-major GGML block layouts, adjacent threads in a warp access strided rows separated by `row_bytes`, which fragments 128-byte L2 cache lines and forces extra memory transactions per mma.sync instruction. "
        "By repacking dense weights once at load time into 16-row by 32-column tile-major slabs aligned to 16 bytes, all 32 lanes in a warp fetch contiguous 128-bit `uint4` words in a single coalesced sector load while keeping the exact dequantization scale and zero-point bits unchanged (zero quantization drift).\n"
        "```cpp\n__device__ __forceinline__ float warp_reduce_sum(float v) {\n"
        "    #pragma unroll\n    for (int off = 16; off > 0; off >>= 1) {\n"
        "        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);\n    }\n    return v;\n}\n"
        "__global__ void fused_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* y, int D, float eps) {\n"
        "    int b = blockIdx.x;\n    float ss = 0.0f;\n"
        "    for (int i = threadIdx.x; i < D; i += blockDim.x) {\n"
        "        float v = __bfloat162float(x[(size_t)b * D + i]);\n        ss += v * v;\n    }\n"
        "    ss = warp_reduce_sum(ss);\n    __shared__ float smem[8];\n"
        "    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;\n    __syncthreads();\n"
        "    if (threadIdx.x < 32) {\n"
        "        float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;\n"
        "        v = warp_reduce_sum(v);\n        if (threadIdx.x == 0) smem[0] = rsqrtf(v / (float)D + eps);\n    }\n"
        "    __syncthreads();\n    float inv = smem[0];\n"
        "    for (int i = threadIdx.x; i < D; i += blockDim.x) {\n"
        "        float v = __bfloat162float(x[(size_t)b * D + i]);\n"
        "        y[(size_t)b * D + i] = __float2bfloat16(v * inv * w[i]);\n    }\n}\n```\n<|im_end|>\n"
    ),
    # 4. Graduate physics & chemistry reasoning trace (GPQA-style)
    (
        "science_reasoning",
        "<|im_start|>user\nA quantum particle of mass m is confined to a 1D infinite square well of width L. At t=0 it is prepared in the normalized superposition psi(x,0) = (1/sqrt(2))*(phi_1(x) + phi_2(x)). Compute the expectation value <x>(t) and determine the oscillation frequency.<|im_end|>\n"
        "<|im_start|>assistant\nFor the infinite square well on [0, L], the stationary eigenstates are phi_n(x) = sqrt(2/L) * sin(n*pi*x/L) with energies E_n = n^2 * pi^2 * hbar^2 / (2 * m * L^2). "
        "At time t, psi(x,t) = (1/sqrt(2)) * (phi_1(x) * exp(-i*E_1*t/hbar) + phi_2(x) * exp(-i*E_2*t/hbar)). "
        "The diagonal matrix elements <phi_1|x|phi_1> = <phi_2|x|phi_2> = L/2 by symmetry around the midpoint L/2. "
        "The off-diagonal dipole matrix element is <phi_1|x|phi_2> = (2/L) * integral_0^L x * sin(pi*x/L) * sin(2*pi*x/L) dx. "
        "Using sin(A)*sin(B) = 0.5*(cos(A-B) - cos(A+B)) and integrating by parts gives <phi_1|x|phi_2> = -16*L / (9*pi^2). "
        "Therefore <x>(t) = L/2 - (16*L / (9*pi^2)) * cos(omega * t), where the angular oscillation frequency is omega = (E_2 - E_1)/hbar = 3 * pi^2 * hbar / (2 * m * L^2), "
        "and the linear frequency is f = omega / (2*pi) = 3 * pi * hbar / (4 * m * L^2) = 3 * h / (8 * m * L^2).<|im_end|>\n"
    ),
]


def cmd_build_corpus(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_ids = tok.encode("assistant", add_special_tokens=False)
    asst_tok_id = asst_ids[0] if asst_ids else 74455

    # Track A: Assistant-response-only spans from multi-domain coding/agent/CUDA/science chats
    # (masks OUT user/system prompt tokens where post-trained chat models had 0 SFT/RL loss!)
    meta = []
    out_ids = Path(args.out_ids)
    out_meta = Path(args.out_ids).with_suffix(".meta.json")
    out_ids.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with open(out_ids, "w", encoding="utf-8") as f:
        for name, text in CORPUS_SEQS:
            ids = tok.encode(text, add_special_tokens=False)
            # Mark positions i where ids[i] predicts ids[i+1] inside an assistant turn
            eval_pos = []
            in_asst = False
            for i in range(len(ids) - 1):
                if i >= 2 and ids[i - 2] == im_start_id and ids[i - 1] == asst_tok_id:
                    in_asst = True
                if ids[i] == im_end_id:
                    in_asst = False
                if in_asst:
                    eval_pos.append(i)
            f.write(",".join(str(x) for x in ids) + "\n")
            meta.append({
                "name": name,
                "track": "assistant_chat",
                "n_tokens": len(ids),
                "ids": ids,
                "eval_positions": eval_pos,
            })
            total += len(ids)

        # Track B: Standard WikiText-2-raw test chunks (8 x 512 = 4,096 tokens, llama.cpp/Unsloth parity!)
        if args.wikitext2:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq
            wp = hf_hub_download(
                "Salesforce/wikitext",
                "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
            tbl = pq.read_table(wp)
            text_all = "\n".join(p for p in tbl["text"].to_pylist() if p and p.strip())
            wt_ids = tok.encode(text_all, add_special_tokens=False)
            chunk_len = 512
            n_chunks = min(args.wt_chunks, len(wt_ids) // chunk_len)
            for ci in range(n_chunks):
                chunk = wt_ids[ci * chunk_len : (ci + 1) * chunk_len]
                f.write(",".join(str(x) for x in chunk) + "\n")
                meta.append({
                    "name": f"wikitext2_{ci}",
                    "track": "wikitext2_raw",
                    "n_tokens": len(chunk),
                    "ids": chunk,
                    "eval_positions": list(range(len(chunk) - 1)),
                })
                total += len(chunk)

    out_meta.write_text(json.dumps({"total_tokens": total, "sequences": meta}, indent=2) + "\n")
    asst_n = sum(len(s["eval_positions"]) for s in meta if s["track"] == "assistant_chat")
    wt_n = sum(len(s["eval_positions"]) for s in meta if s["track"] == "wikitext2_raw")
    print(f"Built KLD corpus: {len(meta)} seqs, {total} tokens (assistant_chat={asst_n}, wikitext2_raw={wt_n}) -> {out_ids}")


def cmd_dump_bf16_ref(args):
    import torch
    from transformers import AutoModelForCausalLM

    meta = json.loads(Path(args.meta).read_text())
    seqs = meta["sequences"]
    total = int(meta["total_tokens"])
    print(f"Loading BF16 reference model {args.model}...", flush=True)
    t0 = time.perf_counter()
    try:
        import transformers.integrations.moe as _tmoe
        _tmoe._DEVICE_STRATEGIES["cuda"] = lambda _dev: (4.8e12, False)
    except Exception:
        pass
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        use_kernels=False,
    )
    if hasattr(model, "set_experts_implementation"):
        try:
            model.set_experts_implementation("eager")
        except Exception:
            pass
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.1f}s", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<4I", Q4LG_MAGIC, total, VOCAB_SIZE, 16))
        with torch.no_grad():
            for s in seqs:
                ids = torch.tensor([s["ids"]], dtype=torch.long, device=model.device)
                logits = model(input_ids=ids).logits[0]  # [N, V]
                arr = logits.to(torch.float16).cpu().numpy()
                assert arr.shape == (len(s["ids"]), VOCAB_SIZE), f"Shape mismatch: {arr.shape}"
                f.write(arr.tobytes())
                print(f"  dumped {s['name']} ({len(s['ids'])} tok)", flush=True)
    provenance = collect_provenance()
    provenance["model_id"] = args.model if not Path(args.model).exists() else None
    provenance["model_commit"] = getattr(model.config, "_commit_hash", None)
    provenance["torch_cuda_version"] = torch.version.cuda
    provenance["torch_gpus"] = [
        {"name": torch.cuda.get_device_name(i),
         "compute_cap": ".".join(map(str, torch.cuda.get_device_capability(i)))}
        for i in range(torch.cuda.device_count())
    ]
    _write_dump_provenance(out_p, args.meta, provenance)
    print(f"Wrote BF16 reference logits -> {out_p} ({out_p.stat().st_size / 1e9:.2f} GB)")


def _write_dump_provenance(path, meta, provenance):
    record = {
        "dump_sha256": sha256_file(path),
        "metadata_sha256": sha256_file(meta),
        **provenance,
    }
    Path(str(path) + ".provenance.json").write_text(json.dumps(record, indent=2) + "\n")


def cmd_record_dump(args):
    """Run on the host that produced the engine dump."""
    meta = json.loads(Path(args.meta).read_text())
    ids = [[int(token) for token in line.split(",")]
           for line in Path(args.ids).read_text().splitlines() if line.strip()]
    if ids != [seq["ids"] for seq in meta["sequences"]]:
        raise ValueError("IDs file does not match corpus metadata")
    provenance = collect_provenance(args.bin)
    if args.engine_log:
        provenance["engine_gpu"] = engine_gpu(Path(args.engine_log).read_text())
    provenance["ids_sha256"] = sha256_file(args.ids)
    provenance["model_sha256"] = sha256_file(args.model) if args.model else None
    provenance["ple_sha256"] = sha256_file(args.ple) if args.ple else None
    _write_dump_provenance(args.dump, args.meta, provenance)


def _load_dump(path, rows, metadata_sha256):
    with path.open("rb") as stream:
        header = stream.read(16)
    if len(header) != 16:
        raise ValueError(f"{path.name}: incomplete Q4LG header")
    magic, n_tok, vocab, dtype = struct.unpack("<4I", header)
    if magic != Q4LG_MAGIC or dtype != 16 or n_tok != rows or vocab == 0:
        raise ValueError(f"{path.name}: invalid Q4LG header or row count")
    if path.stat().st_size != 16 + n_tok * vocab * 2:
        raise ValueError(f"{path.name}: incorrect Q4LG file size")
    logits = np.memmap(path, dtype="<f2", mode="r", offset=16, shape=(n_tok, vocab))
    if any(not np.isfinite(logits[i:i+32]).all() for i in range(0, n_tok, 32)):
        raise ValueError(f"{path.name}: nonfinite logits")
    digest = sha256_file(path)
    sidecar = Path(str(path) + ".provenance.json")
    if not sidecar.is_file():
        return logits, {"dump_sha256": digest, "status": "missing"}
    record = json.loads(sidecar.read_text())
    if record["dump_sha256"] != digest or record["metadata_sha256"] != metadata_sha256:
        raise ValueError(f"{path.name}: provenance does not match the dump or corpus")
    return logits, {**record, "status": "recorded"}


def _perplexity(nll):
    with np.errstate(over="ignore"):
        result = float(np.exp(np.mean(np.concatenate(nll), dtype=np.float64)))
    if not np.isfinite(result):
        raise ValueError("Perplexity exceeds finite range")
    return result


def _eval_track(ref_mm, cand_mms, valid_pos_arr, target_tok_arr, track_name: str):
    # Compute BF16 reference perplexity once
    ref_nll = []
    for start in range(0, len(valid_pos_arr), 64):
        idx = valid_pos_arr[start:start + 64]
        tgt = target_tok_arr[start:start + 64]
        p_logits = ref_mm[idx].astype(np.float32)
        p_max = p_logits.max(axis=-1, keepdims=True)
        p_lse = p_max + np.log(np.exp(p_logits - p_max).sum(axis=-1, keepdims=True))
        log_p = p_logits - p_lse
        ref_nll.append(-log_p[np.arange(len(idx)), tgt])
    ref_ppl = _perplexity(ref_nll)
    print(f"\n=== Track: {track_name} ({len(valid_pos_arr)} evaluated positions | reference PPL = {ref_ppl:.4f}) ===", flush=True)

    out = {"track": track_name, "n_positions": int(len(valid_pos_arr)), "ref_ppl": round(ref_ppl, 4), "quants": []}
    for label, cand_mm in cand_mms:
        kls = []
        nlls = []
        top1_eq = 0
        top5_eq = 0
        for start in range(0, len(valid_pos_arr), 64):
            idx = valid_pos_arr[start:start + 64]
            tgt = target_tok_arr[start:start + 64]
            p_l = ref_mm[idx].astype(np.float32)
            q_l = cand_mm[idx].astype(np.float32)

            p_max = p_l.max(axis=-1, keepdims=True)
            log_p = p_l - (p_max + np.log(np.exp(p_l - p_max).sum(axis=-1, keepdims=True)))
            p_prob = np.exp(log_p)

            q_max = q_l.max(axis=-1, keepdims=True)
            log_q = q_l - (q_max + np.log(np.exp(q_l - q_max).sum(axis=-1, keepdims=True)))

            kl_batch = np.maximum(0.0, np.sum(p_prob * (log_p - log_q), axis=-1))
            kls.append(kl_batch)
            nlls.append(-log_q[np.arange(len(idx)), tgt])

            p_top1 = np.argmax(p_l, axis=-1)
            q_top1 = np.argmax(q_l, axis=-1)
            top1_eq += int(np.sum(p_top1 == q_top1))
            top_k = min(5, q_l.shape[1])
            q_top5 = np.argpartition(q_l, -top_k, axis=-1)[:, -top_k:]
            top5_eq += int(np.sum(np.any(q_top5 == p_top1[:, None], axis=-1)))

        kl_all = np.concatenate(kls)
        ppl = _perplexity(nlls)
        rec = {
            "label": label,
            "mean_kld": round(float(np.mean(kl_all)), 5),
            "median_kld": round(float(np.median(kl_all)), 5),
            "p99_kld": round(float(np.percentile(kl_all, 99)), 5),
            "ppl": round(ppl, 4),
            "delta_ppl": round(ppl - ref_ppl, 4),
            "top1_match_pct": round(100.0 * top1_eq / len(valid_pos_arr), 2),
            "top5_match_pct": round(100.0 * top5_eq / len(valid_pos_arr), 2),
        }
        out["quants"].append(rec)
        print(
            f"  {label:24s} | mean KLD = {rec['mean_kld']:.5f} (med={rec['median_kld']:.5f}, p99={rec['p99_kld']:.4f}) "
            f"| PPL = {rec['ppl']:.4f} ({rec['delta_ppl']:+.4f}) "
            f"| Top1 = {rec['top1_match_pct']:.2f}% | Top5 = {rec['top5_match_pct']:.2f}%",
            flush=True,
        )
    return out


def cmd_compare(args):
    meta = json.loads(Path(args.meta).read_text())
    seqs = meta["sequences"]
    rows = sum(len(s["ids"]) for s in seqs)
    if not rows or meta["total_tokens"] != rows:
        raise ValueError("Invalid corpus total")
    metadata_sha = sha256_file(args.meta)
    ref_mm, ref_provenance = _load_dump(Path(args.ref), rows, metadata_sha)

    cand_mms = {}
    candidate_provenance = {}
    for spec in args.cand:
        label, path_str = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        if label in cand_mms:
            raise ValueError(f"Duplicate candidate label: {label}")
        logits, provenance = _load_dump(Path(path_str), rows, metadata_sha)
        if logits.shape != ref_mm.shape:
            raise ValueError(f"Shape mismatch: {label} {logits.shape} vs {ref_mm.shape}")
        cand_mms[label] = logits
        candidate_provenance[label] = provenance

    # Group evaluated next-token positions by track (plus overall masked)
    by_track: Dict[str, Tuple[List[int], List[int]]] = {}
    all_pos: List[int] = []
    all_tgt: List[int] = []
    off = 0
    for s in seqs:
        ids = s["ids"]
        track = s.get("track", "all")
        ep = s.get("eval_positions", list(range(len(ids) - 1)))
        if any(not 0 <= token < ref_mm.shape[1] for token in ids):
            raise ValueError("Corpus token outside vocabulary")
        if any(not 0 <= i < len(ids) - 1 for i in ep):
            raise ValueError("Corpus evaluation position outside sequence")
        tp, tt = by_track.setdefault(track, ([], []))
        for i in ep:
            tp.append(off + i)
            tt.append(ids[i + 1])
            all_pos.append(off + i)
            all_tgt.append(ids[i + 1])
        off += len(ids)

    if not all_pos:
        raise ValueError("Corpus does not contain evaluated positions")

    def evaluate(reference, candidates, tracks):
        return {track: _eval_track(reference, candidates, np.array(pos, np.int64),
                                   np.array(target, np.int64), track)
                for track, (pos, target) in tracks.items() if pos}

    tracks = {**by_track, "combined_masked": (all_pos, all_tgt)}
    bf16 = evaluate(ref_mm, list(cand_mms.items()), tracks)
    ampere = {"status": "pending", "reason": "Supply both ampere= and turing= candidates"}
    if {"ampere", "turing"} <= cand_mms.keys():
        missing = []
        for key in ("model_sha256", "ple_sha256"):
            a, t = (candidate_provenance[label].get(key) for label in ("ampere", "turing"))
            if a and t and a != t:
                raise ValueError(f"Ampere and Turing use different inputs: {key}")
            for label, digest in (("ampere", a), ("turing", t)):
                if not digest:
                    missing.append(f"{label}.{key}")
        ampere = {"status": "inconclusive" if missing else "compared",
                  "direction": "KL(Ampere || Turing)",
                  "tracks": evaluate(cand_mms["ampere"], [("turing", cand_mms["turing"])], tracks)}
        if missing:
            ampere["reason"] = "Missing model or PLE hashes"
            ampere["missing_hashes"] = missing

    combined = bf16.pop("combined_masked")
    results = {
        "ref_model": "Qwen/Qwen4-35B-A3B (uncompressed BF16)",
        "vocab_size": int(ref_mm.shape[1]),
        "provenance": {
            "comparison_host": collect_provenance(),
            "metadata_sha256": metadata_sha,
            "reference": ref_provenance,
            "candidates": candidate_provenance,
        },
        "tracks": bf16,
        "combined": combined,
        "ampere_comparison": ampere,
    }
    print(f"Ampere comparison: {ampere['status']}")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"\nSaved KLD summary -> {out_p}")
    return results


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-corpus")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out-ids", required=True)
    b.add_argument("--wikitext2", action="store_true")
    b.add_argument("--wt-chunks", type=int, default=8)

    d = sub.add_parser("dump-bf16-ref")
    d.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    d.add_argument("--meta", required=True)
    d.add_argument("--out", required=True)

    r = sub.add_parser("record-dump", help="Record provenance on the engine dump producer")
    r.add_argument("--dump", required=True)
    r.add_argument("--meta", required=True)
    r.add_argument("--ids", required=True)
    r.add_argument("--bin", required=True)
    r.add_argument("--engine-log")
    r.add_argument("--model", help="Engine model pack used for this dump")
    r.add_argument("--ple", help="Engine PLE GGUF used for this dump")

    c = sub.add_parser("compare")
    c.add_argument("--meta", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--cand", nargs="+", required=True, help="label=path.q4lg entries")
    c.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "build-corpus":
        cmd_build_corpus(args)
    elif args.cmd == "dump-bf16-ref":
        cmd_dump_bf16_ref(args)
    elif args.cmd in ("compare", "record-dump"):
        try:
            (cmd_compare if args.cmd == "compare" else cmd_record_dump)(args)
        except (OSError, ValueError, KeyError) as exc:
            ap.exit(2, f"{args.cmd}: {exc}\n")


if __name__ == "__main__":
    main()
