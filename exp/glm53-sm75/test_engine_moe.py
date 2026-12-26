"""Layer-3/4/5/6/7 MoE fixtures against the pinned GGML CPU oracle."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from s24 import Model
from test_engine_dense import attention_reference
from test_engine_input import ENGINE, IDS
from test_engine_kda import F32, Oracle
from test_engine_mla import I32, mla_reference, mla_reference_merge, mla_tensor_digest, TENSOR_DIGEST
from test_glm import sparse_shards


EXPERTS_DIGEST = "43e169103ad672d01d45164f2038216fbfb4df9aecb56496d01df777c408b234"
FIELDS = (
    ("routed", 4096, "<f4"),
    ("shared", 4096, "<f4"),
    ("out", 4 * 4096, "<f4"),
)
BLOCK4_FIELDS = (
    ("router_ids", 8, "<i4"),
    ("router_weights", 8, "<f4"),
    ("routed", 4096, "<f4"),
    ("shared", 4096, "<f4"),
    ("out", 4 * 4096, "<f4"),
)
FIELDS_BY_LAYER = {3: FIELDS, 4: BLOCK4_FIELDS}
COMMANDS = {3: "--glm-s24-block3", 4: "--glm-s24-block4"}


def fields(layer=3):
    try:
        return FIELDS_BY_LAYER[layer]
    except KeyError:
        raise ValueError(f"unsupported MoE layer: {layer}") from None


def record_bytes(layer=3):
    return sum(np.dtype(dtype).itemsize * count for _, count, dtype in fields(layer))


RECORD_BYTES = record_bytes(3)


def invoke(paths, ids, layer=3):
    timeout = 240 if layer == 4 else 180
    return subprocess.run([ENGINE, COMMANDS[layer], *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=timeout)


def unpack(data, n, layer=3):
    spec = fields(layer)
    size = n * record_bytes(layer)
    if len(data) != size:
        raise ValueError(f"expected {size} bytes, got {len(data)}")
    out = {name: np.empty((n, count), dtype=dtype) for name, count, dtype in spec}
    offset = 0
    for token in range(n):
        for name, count, dtype in spec:
            size = np.dtype(dtype).itemsize * count
            out[name][token] = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            offset += size
    out["out"] = out["out"].reshape(n, 4, 4096)
    return out


def base_digest(model, layer):
    names = sorted(k for k in model.tensors
                   if k.startswith(f"blk.{layer}.") and "_exps." not in k
                   and "indexer" not in k)
    if not names:
        raise ValueError(f"no base tensors for layer {layer}")
    digest = hashlib.sha256()
    for name in names:
        digest.update(model.read(name))
    return digest.hexdigest()


def routing_reference(model, ids, layer=3):
    if layer == 3:
        return mla_reference(model, ids)
    if layer == 4:
        return block4_routing_reference(model, ids)
    raise ValueError(f"unsupported MoE layer: {layer}")


def selected_experts(model, sequences=(IDS, IDS[-1:]), layer=3):
    selected = set()
    for ids in sequences:
        selected.update(routing_reference(model, ids, layer)["router_ids"].ravel().tolist())
    return sorted(selected)


def expert_digest(model, experts, layer=3):
    digest = hashlib.sha256()
    for part in ("gate", "up", "down"):
        key = f"blk.{layer}.ffn_{part}_exps.weight"
        t = model.tensors[key]
        stride = t.nbytes // t.ne[2]
        for expert in sorted(experts):
            digest.update(model.read(key, expert * stride, stride))
    return digest.hexdigest()


def project_expert(model, oracle, part, expert, x, layer=3):
    key = f"blk.{layer}.ffn_{part}_exps.weight"
    t = model.tensors[key]
    cols, rows, count = t.ne
    if count != 288 or x.shape != (len(x), cols):
        raise ValueError((key, x.shape, t.ne))
    stride = t.nbytes // count
    if stride != rows * t.row_bytes:
        raise ValueError(key)
    raw = np.ascontiguousarray(np.frombuffer(model.read(key, expert * stride, stride), np.uint8))
    codes = np.empty((len(x) * cols // 256) * 292, np.uint8)
    oracle.ops.quantize_row_q8_K(np.ascontiguousarray(x, np.float32), codes, len(x) * cols)
    out = np.empty((len(x), rows), np.float32)
    if oracle.ops.dots(t.kind, cols, rows, len(x), raw, codes, out):
        raise RuntimeError((key, expert))
    return out


def moe_ffn_reference(model, layer, oracle, ffn_norm, residual, post, comb,
                      router_ids, router_weights):
    n = len(ffn_norm)
    ops = oracle.ops
    ops.swiglu.argtypes = [ct.c_int]*2 + [F32]*3
    ops.merge_hc.argtypes = [ct.c_int] + [F32]*5

    slots = np.empty((n, 8, 4096), np.float32)
    for expert in np.unique(router_ids):
        rows, pos = np.where(router_ids == expert)
        x = np.ascontiguousarray(ffn_norm[rows], np.float32)
        gate = project_expert(model, oracle, "gate", int(expert), x, layer)
        up = project_expert(model, oracle, "up", int(expert), x, layer)
        act = np.empty((len(rows), 2048), np.float32)
        if ops.swiglu(len(rows), 2048, gate, up, act):
            raise RuntimeError(f"expert swiglu layer {layer}")
        slots[rows, pos] = project_expert(model, oracle, "down", int(expert), act, layer)
    routed = sum(slots[:, i] * router_weights[:, i, None] for i in range(8))

    gate = oracle.rows("ffn_gate_shexp", ffn_norm)
    up = oracle.rows("ffn_up_shexp", ffn_norm)
    act = np.empty((n, 2048), np.float32)
    if ops.swiglu(n, 2048, gate, up, act):
        raise RuntimeError(f"shared swiglu layer {layer}")
    shared = oracle.rows("ffn_down_shexp", act)
    out = np.empty_like(residual)
    if ops.merge_hc(n, np.ascontiguousarray(routed + shared, np.float32),
                    residual, post, comb, out):
        raise RuntimeError(f"ffn merge layer {layer}")
    return dict(routed=routed, shared=shared, out=out)


def moe_reference(model, ids, layer=3):
    if layer == 3:
        mla, residual, post, comb = mla_reference_merge(model, ids)
        oracle = Oracle(model, 3)
        return moe_ffn_reference(model, 3, oracle, mla["ffn_norm"], residual, post, comb,
                                 mla["router_ids"], mla["router_weights"])
    if layer == 4:
        full = block4_reference(model, ids)
        return dict(routed=full["routed"], shared=full["shared"], out=full["out"])
    raise ValueError(f"unsupported MoE layer: {layer}")


def block4_routing_reference(model, ids, layer=4, incoming=None, oracle=None):
    n = len(ids)
    if not 1 <= n <= 144:
        raise ValueError("expected 1..144 tokens")
    if incoming is None:
        if layer != 4:
            raise ValueError(f"layer {layer} requires an incoming residual")
        incoming = moe_reference(model, ids, 3)["out"]
    inputs = np.ascontiguousarray(incoming, np.float32)
    if inputs.shape != (n, 4, 4096):
        raise ValueError((layer, inputs.shape))
    if oracle is None:
        oracle = Oracle(model, layer)
    ops = oracle.ops
    ops.merge_hc.argtypes = [ct.c_int] + [F32]*5
    ops.routing.argtypes = [ct.c_int] + [F32]*4 + [I32, F32]

    attn = attention_reference(model, inputs, layer, oracle)
    projected = oracle.run(attn["norm"])["output"]
    mid = np.empty_like(inputs)
    if ops.merge_hc(n, np.ascontiguousarray(projected, np.float32), inputs,
                    attn["post"], attn["comb"], mid):
        raise RuntimeError(f"layer{layer} attention merge")

    weights = [np.ascontiguousarray(np.frombuffer(
        model.read(f"blk.{layer}.{name}.weight"), "<f4"), np.float32)
        for name in ("hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm")]
    ffn_norm = np.empty((n, 4096), np.float32)
    post = np.empty((n, 4), np.float32)
    comb = np.empty((n, 16), np.float32)
    if ops.mix(n, mid, *weights, ffn_norm, post, comb):
        raise RuntimeError(f"layer{layer} ffn mix")

    logits = np.empty((n, 288), np.float32)
    router_ids = np.empty((n, 8), np.int32)
    router_weights = np.empty((n, 8), np.float32)
    if ops.routing(n, ffn_norm,
                   np.ascontiguousarray(np.frombuffer(
                       model.read(f"blk.{layer}.ffn_gate_inp.weight"), "<f4"), np.float32),
                   np.ascontiguousarray(np.frombuffer(
                       model.read(f"blk.{layer}.exp_probs_b.bias"), "<f4"), np.float32),
                   logits, router_ids, router_weights):
        raise RuntimeError(f"layer{layer} routing")
    return dict(ffn_norm=ffn_norm, mid=mid, post=post, comb=comb,
                router_logits=logits, router_ids=router_ids,
                router_weights=router_weights)


def block4_reference(model, ids):
    routing = block4_routing_reference(model, ids)
    oracle = Oracle(model, 4)
    got = moe_ffn_reference(model, 4, oracle, routing["ffn_norm"],
                            routing["mid"], routing["post"], routing["comb"],
                            routing["router_ids"], routing["router_weights"])
    return dict(router_ids=routing["router_ids"],
                router_weights=routing["router_weights"], **got)


class MoeReferenceLimitTests(unittest.TestCase):
    def test_block4_routing_limit_boundaries(self):
        from unittest.mock import Mock, patch
        incoming = np.zeros((144, 4, 4096), np.float32)
        with patch.dict(block4_routing_reference.__globals__, {
                "Oracle": Mock(side_effect=RuntimeError("oracle reached"))}):
            with self.assertRaises(RuntimeError):
                block4_routing_reference(object(), [0] * 144, incoming=incoming)
        for count in (0, 145, 1000):
            with self.subTest(count=count), self.assertRaises(ValueError):
                block4_routing_reference(object(), [0] * count)
        with self.assertRaises(ValueError):
            block4_reference(object(), [0] * 145)


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE to a built engine_iq binary")
class MoeTests(unittest.TestCase):
    def test_reject_bad_expert_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = "blk.3.ffn_up_exps.weight"
            run = invoke(sparse_shards(Path(tmp), bad=key), [0])
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(key.encode(), run.stderr)
            self.assertEqual(run.stdout, b"")

    def test_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp)), [0])
            self.assertEqual(run.returncode, 0, run.stderr)
            for field in unpack(run.stdout, 1).values():
                self.assertFalse(field.any())

    def test_reject_ninth(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp)), IDS + IDS[:3])
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")
            self.assertTrue(run.stderr.strip())


@unittest.skipUnless(os.environ.get("GLM_MODEL_DIR"), "requires the three real S24 shards")
class RealMoeOracle(unittest.TestCase):
    def test_reference(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.assertEqual(mla_tensor_digest(model), TENSOR_DIGEST)
            selected = selected_experts(model)
            digest = expert_digest(model, selected)
            self.assertEqual(digest, EXPERTS_DIGEST)
            print(f"selected_experts={len(selected)} experts_digest={digest}", flush=True)
            for ids in (IDS, IDS[-1:]):
                got = moe_reference(model, ids)
                for name, count, _ in FIELDS:
                    value = got[name].reshape(len(ids), -1)
                    self.assertEqual(value.shape, (len(ids), count))
                    self.assertTrue(np.isfinite(value).all(), (len(ids), name))
                    self.assertTrue(np.any(value), (len(ids), name))
                print(f"n={len(ids)} routed_absmax={float(np.abs(got['routed']).max()):.9g} "
                      f"shared_absmax={float(np.abs(got['shared']).max()):.9g} "
                      f"out_absmax={float(np.abs(got['out']).max()):.9g} finite=1", flush=True)


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealMoe(unittest.TestCase):
    def test_six_ids_and_fresh_last(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.assertEqual(mla_tensor_digest(model), TENSOR_DIGEST)
            self.assertEqual(expert_digest(model, selected_experts(model)), EXPERTS_DIGEST)
            for ids in (IDS, IDS[-1:]):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = unpack(run.stdout, len(ids))
                want = moe_reference(model, ids)
                for name, _, _ in FIELDS:
                    value, expected = got[name], want[name]
                    with self.subTest(n=len(ids), field=name):
                        err = float(np.abs(value - expected).max())
                        print(f"n={len(ids)} {name} max_abs={err:.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                        np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
