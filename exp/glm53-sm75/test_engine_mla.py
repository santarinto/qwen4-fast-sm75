"""Layer-3/7 MLA + router fixtures against the pinned GGML CPU oracle."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from block3 import select
from s24 import Model
from test_engine_dense import attention_reference, dense_stack_reference
from test_engine_input import ENGINE, IDS
from test_engine_kda import F32, Oracle
from test_glm import sparse_shards


TENSOR_COUNT = 18
TENSOR_DIGEST = "2927594889998525f6a1fb983e91191ea090721c1329f50914fa0898d4913870"
I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
FIELDS = (
    ("qr", 1536, "<f4"),
    ("kv", 512, "<f4"),
    ("output", 4096, "<f4"),
    ("ffn_norm", 4096, "<f4"),
    ("router_logits", 288, "<f4"),
    ("router_ids", 8, "<i4"),
    ("router_weights", 8, "<f4"),
)
RECORD_BYTES = sum(np.dtype(dtype).itemsize * count for _, count, dtype in FIELDS)


def invoke(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-mla", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=120)


def unpack(data, n):
    if len(data) != n * RECORD_BYTES:
        raise ValueError(f"expected {n * RECORD_BYTES} bytes, got {len(data)}")
    out = {name: np.empty((n, count), dtype=dtype) for name, count, dtype in FIELDS}
    offset = 0
    for token in range(n):
        for name, count, dtype in FIELDS:
            size = np.dtype(dtype).itemsize * count
            out[name][token] = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            offset += size
    return out


def mla_tensor_digest(model):
    names = sorted(k for k in model.tensors
                   if k.startswith("blk.3.") and "_shexp" not in k
                   and "indexer" not in k and "_exps" not in k)
    if len(names) != TENSOR_COUNT:
        raise ValueError(f"expected {TENSOR_COUNT} layer-3 tensors, got {len(names)}")
    digest = hashlib.sha256()
    for name in names:
        digest.update(model.read(name))
    return digest.hexdigest()


def project_q6_heads(model, oracle, name, x):
    key = f"blk.{oracle.layer}.{name}"
    t = model.tensors[key]
    cols, rows, heads = t.ne
    n = len(x)
    if x.shape != (n, heads, cols):
        raise ValueError((key, x.shape, t.ne))
    raw = np.frombuffer(model.read(key), np.uint8).reshape(heads, rows, t.row_bytes)
    out = np.empty((heads, n, rows), np.float32)
    codes = np.empty((n * cols // 256) * 292, np.uint8)
    for h in range(heads):
        inp = np.ascontiguousarray(x[:, h], np.float32)
        oracle.ops.quantize_row_q8_K(inp, codes, n * cols)
        if oracle.ops.dots(t.kind, cols, rows, n, raw[h], codes, out[h]):
            raise RuntimeError(key)
    return out.transpose(1, 0, 2)


def mla_reference_merge(model, ids, layer=3, incoming=None):
    n = len(ids)
    if not 1 <= n <= 144:
        raise ValueError("expected 1..144 tokens")
    oracle = Oracle(model, layer)
    ops = oracle.ops
    ops.norm.argtypes = [ct.c_int]*2 + [F32]*3
    ops.mix.argtypes = [ct.c_int] + [F32]*8
    ops.merge_hc.argtypes = [ct.c_int] + [F32]*5
    ops.absorb.argtypes = [ct.c_int] + [F32]*4
    ops.routing.argtypes = [ct.c_int] + [F32]*4 + [I32, F32]

    if incoming is None:
        if layer != 3:
            raise ValueError(f"layer {layer} requires an incoming residual")
        incoming = dense_stack_reference(model, ids)[:, 2]
    residual = np.ascontiguousarray(incoming, np.float32)
    if residual.shape != (n, 4, 4096):
        raise ValueError((layer, residual.shape))
    attn = attention_reference(model, residual, layer, oracle)

    def f32(name):
        return np.ascontiguousarray(np.frombuffer(model.read(f"blk.{layer}.{name}"), "<f4"), np.float32)

    def normalize(x, name):
        y = np.empty_like(x)
        if ops.norm(n, x.shape[1], np.ascontiguousarray(x, np.float32), f32(name), y):
            raise RuntimeError(name)
        return y

    qr = normalize(oracle.rows("attn_q_a", attn["norm"]), "attn_q_a_norm.weight")
    kv = normalize(oracle.rows("attn_kv_a_mqa", attn["norm"]), "attn_kv_a_norm.weight")
    q = oracle.rows("attn_q_b", qr).reshape(n, 64, 256)
    absorbed = project_q6_heads(model, oracle, "attn_k_b.weight", q)

    selected = [select(np.zeros((t + 1) // 4), t + 1) for t in range(n)]
    cache = np.zeros((256, 512), np.float32)
    cache[:n] = kv
    mask = np.full((n, 256), -np.inf, np.float32)
    for t, indices in enumerate(selected):
        mask[t, indices] = 0

    pieces = []
    for start in (0, 32):
        group = np.ascontiguousarray(absorbed[:, start:start + 32].transpose(1, 0, 2))
        y = np.empty_like(group)
        if ops.absorb(n, group, cache, mask, y):
            raise RuntimeError("absorb")
        pieces.append(y.transpose(1, 0, 2))
    combined = np.concatenate(pieces, axis=1)
    values = project_q6_heads(model, oracle, "attn_v_b.weight", combined).reshape(n, 64 * 256)
    output = oracle.rows("attn_output", values)

    mid = np.empty_like(residual)
    if ops.merge_hc(n, output, residual, attn["post"], attn["comb"], mid):
        raise RuntimeError("attention merge")
    weights = [f32(name) for name in
               ("hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight", "ffn_norm.weight")]
    ffn_norm = np.empty((n, 4096), np.float32)
    post = np.empty((n, 4), np.float32)
    comb = np.empty((n, 16), np.float32)
    if ops.mix(n, mid, *weights, ffn_norm, post, comb):
        raise RuntimeError("ffn mix")
    logits = np.empty((n, 288), np.float32)
    router_ids = np.empty((n, 8), np.int32)
    router_weights = np.empty((n, 8), np.float32)
    if ops.routing(n, ffn_norm, f32("ffn_gate_inp.weight"), f32("exp_probs_b.bias"),
                   logits, router_ids, router_weights):
        raise RuntimeError("routing")
    return dict(qr=qr, kv=kv, output=output, ffn_norm=ffn_norm,
                router_logits=logits, router_ids=router_ids, router_weights=router_weights), mid, post, comb


def mla_reference(model, ids):
    return mla_reference_merge(model, ids)[0]


class MlaReferenceLimitTests(unittest.TestCase):
    def test_reference_token_limit_boundaries(self):
        from unittest.mock import Mock, patch
        with patch.dict(mla_reference_merge.__globals__, {
                "Oracle": Mock(side_effect=RuntimeError("oracle reached"))}):
            with self.assertRaises(RuntimeError):
                mla_reference_merge(object(), [IDS[0]] * 144)
        for count in (0, 145, 1000):
            with self.subTest(count=count), self.assertRaises(ValueError):
                mla_reference_merge(object(), [IDS[0]] * count)
        with self.assertRaises(ValueError):
            mla_reference(object(), [IDS[0]] * 145)


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE to a built engine_iq binary")
class MlaTests(unittest.TestCase):
    def test_reject_ninth(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp)), IDS + IDS[:3])
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")
            self.assertTrue(run.stderr.strip())


@unittest.skipUnless(os.environ.get("GLM_MODEL_DIR"), "requires the three real S24 shards")
class RealMlaOracle(unittest.TestCase):
    def test_reference(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            digest = mla_tensor_digest(model)
            self.assertEqual(digest, TENSOR_DIGEST)
            print(f"layer3_tensor_digest={digest}", flush=True)
            with self.assertRaises(ValueError):
                mla_reference(model, [IDS[0]] * 145)
            for ids in (IDS, IDS[-1:]):
                got = mla_reference(model, ids)
                for name, count, dtype in FIELDS:
                    value = got[name]
                    self.assertEqual(value.shape, (len(ids), count))
                    self.assertTrue(np.isfinite(value).all(), (len(ids), name))
                    if name != "router_ids":
                        self.assertTrue(np.any(value), (len(ids), name))
                print(f"n={len(ids)} router_ids={got['router_ids'].tolist()} "
                      f"shape={got['output'].shape} finite=1", flush=True)


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealMla(unittest.TestCase):
    def test_short_prefixes(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.assertEqual(mla_tensor_digest(model), TENSOR_DIGEST)
            # Two complete indexer groups at the diagnostic context limit.
            for ids in (IDS, IDS[-1:], IDS + IDS[:2]):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = unpack(run.stdout, len(ids))
                want = mla_reference(model, ids)
                for name, _, _ in FIELDS:
                    value, expected = got[name], want[name]
                    with self.subTest(n=len(ids), field=name):
                        if name == "router_ids":
                            np.testing.assert_array_equal(value, expected)
                            print(f"n={len(ids)} {name} exact", flush=True)
                            continue
                        err = float(np.abs(value - expected).max())
                        print(f"n={len(ids)} {name} max_abs={err:.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                        np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
