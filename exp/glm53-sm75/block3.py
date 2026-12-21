"""GLM-5.3-Flash S24 first DSA+MoE layer, reference and two-rank execution."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np

from parity import Block, Native, rms, sigmoid, silu, compare
from repack import tile
from s24 import Model, GGML_INFO
from pack_gguf_iq import dequant_ggml_blocks_f32

IDS = [154822, 154824, 154826, 25062, 287]


def softmax(x, axis=-1):
    p = np.exp(x - x.max(axis=axis, keepdims=True))
    return p / p.sum(axis=axis, keepdims=True)


def route(logits, bias):
    p = sigmoid(logits)
    order = np.argsort(-(p+bias), axis=-1, kind="stable")[:, :8]
    uncorrected = np.take_along_axis(p, order, axis=1)
    return order, 2.5 * uncorrected / np.maximum(uncorrected.sum(1, keepdims=True), 2**-14)


def select(scores, length, limit=512):
    """Scores for complete groups only. Emit selected slots in original time order."""
    groups = length // 4
    if scores.shape != (groups,) or length < 1 or limit < 1 or not np.isfinite(scores).all():
        raise ValueError("invalid indexer input")
    chosen = np.sort(np.argsort(-scores, kind="stable")[:limit])
    return np.r_[(4*chosen[:, None]+np.arange(4)).ravel(), np.arange(groups*4, length)]


def pool_and_score(q, key, gate, ape, weights):
    # Only pool full groups. At t, mask every group ending after t.
    n = len(key)//4
    logits = gate[:4*n].reshape(n, 4, 128) + ape
    pooled = (key[:4*n].reshape(n, 4, 128)*softmax(logits, 1)).sum(1)
    scores = np.einsum("thg,th->tg", np.maximum(q @ pooled.T, 0), weights / 64)
    return pooled, scores


def dense_mla(q, cache, wk, wv, selected):
    """Explicit expanded keys and values on a short prefix. GGUF wk is [512,256]."""
    keys = np.einsum("tk,hkd->thd", cache, wk)
    values = np.einsum("tk,hdk->thd", cache, wv)
    result = []
    for query, idx in zip(q, selected):
        probs = softmax(np.einsum("hd,shd->hs", query, keys[idx])/16)
        result.append(np.einsum("hs,shd->hd", probs, values[idx]))
    return np.stack(result)


def latent_mla(absorbed, cache, selected, native, rank):
    result = []
    for query, idx in zip(absorbed, selected):
        kv = cache[idx]
        if native.cuda:
            result.append(native.latent(query, kv, rank))
        else:
            result.append(softmax((query @ kv.T)/16) @ kv)
    return np.stack(result)


class GGML:
    """Independent GGML CPU decoders from the same llama.cpp tree as the probe."""
    def __init__(self, path):
        self.decode = {}
        lib = ct.CDLL(str(Path(path).resolve()))
        for kind, fmt in ((16, "iq2_xxs"), (18, "iq3_xxs"), (22, "iq2_s")):
            f = getattr(lib, "dequantize_row_" + fmt)
            f.argtypes = [np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
                          np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"), ct.c_int64]
            f.restype = None
            self.decode[kind] = f

    def project(self, raw, kind, x):
        _, bs, nb = GGML_INFO[kind]
        cols = x.shape[1]
        if cols % bs:
            raise ValueError("bad expert width")
        data = np.frombuffer(raw, np.uint8).reshape(-1, cols//bs*nb)
        result = []
        for start in range(0, len(data), 256):
            part = data[start:start+256]
            w = np.empty((len(part), cols), np.float32)
            self.decode[kind](part, w, w.size)
            result.append(x @ w.astype(np.float64).T)
        return np.concatenate(result, axis=1)


class DSA(Block):
    def __init__(self, model, native=None, ggml=None, layer=3):
        super().__init__(model, native, layer=layer)
        self.ggml = ggml
        self.ranks = range(2 if native else 1)

    def rows(self, name, x):
        if self.native:
            return np.concatenate([self.project(name, x, r, "rows") for r in self.ranks], axis=1)
        return self.project(name, x)

    def reduce(self, name, x):
        if self.native:
            return sum(self.project(name, part, r, "cols")
                       for r, part in enumerate(np.split(x, 2, axis=1)))
        return self.project(name, x)

    def heads(self, name, rank, x=None):
        key = f"blk.{self.layer}.attn_{name}_b.weight"
        tensor = self.m.tensors[key]
        cols, rows, heads = tensor.ne
        count = heads//len(self.ranks)
        size = count*rows*tensor.row_bytes
        if self.native and self.native.dense_model is not None:
            return np.stack([self.native.dense_matmul(self.m, key, (rank*count+i)*rows,
                                                      rows, x[:, i], rank)
                             for i in range(count)], axis=1)
        data = np.frombuffer(self.m.read(key, rank*size, size), np.uint8)
        if self.native:
            matrices = data.reshape(count, rows, tensor.row_bytes)
            return np.stack([self.native.matmul(w, tensor.kind, x[:, i], rank)
                             for i, w in enumerate(matrices)], axis=1)
        return dequant_ggml_blocks_f32(data, tensor.kind).reshape(heads, rows, cols).astype(np.float64)

    def normalize(self, x, name):
        return rms(x)*self.f32(name + "_norm.weight")

    def combine(self, absorbed, kv, selected, rank):
        return latent_mla(absorbed, kv, selected, self.native, rank)

    def index(self, kv, iq, k, gate, weights):
        pooled, scores = pool_and_score(iq, k, gate, self.f32("indexer_compressor_ape.weight"), weights)
        selected = [select(scores[t, :(t+1)//4], t+1) for t in range(len(iq))]
        return kv, pooled, scores, selected

    def attention(self, x):
        qr = self.normalize(self.rows("attn_q_a", x), "attn_q_a")
        kv = self.normalize(self.rows("attn_kv_a_mqa", x), "attn_kv_a")
        q = self.rows("attn_q_b", qr).reshape(len(x), 64, 256)
        iq = self.rows("indexer.attn_q_b", qr).reshape(len(x), 32, 128)
        k = self.rows("indexer.attn_k", x)
        k = k - k.mean(axis=1, keepdims=True)
        k /= np.sqrt((k*k).mean(axis=1, keepdims=True)+1e-6)
        k = k*self.f32("indexer.k_norm.weight") + self.f32("indexer.k_norm.bias")
        kv, pooled, scores, selected = self.index(kv, iq, k, self.rows("indexer_compressor_gate", x),
                                                  self.rows("indexer.proj", x))
        if self.native:
            pieces = []
            for rank, part in enumerate(np.split(q, 2, axis=1)):
                absorbed = self.heads("k", rank, part)
                combined = self.combine(absorbed, kv, selected, rank)
                pieces.append(self.heads("v", rank, combined))
            values = np.concatenate(pieces, axis=1)
        else:
            values = dense_mla(q, kv, self.heads("k", 0), self.heads("v", 0), selected)
        out = self.reduce("attn_output", values.reshape(len(x), -1))
        return dict(q_resid=qr, kv_cmpr=kv, pool=pooled, scores=scores, mla=values, attn_out=out), selected

    def activate(self, gate, up):
        return silu(np.minimum(gate, 10))*np.clip(up, -10, 10)

    def expert(self, expert_id, x):
        cache = getattr(self.native, "expert_cache", None)
        if cache is not None:
            slot = cache.get(self.m, self.layer, expert_id)
        elif self.native:
            blob = memoryview(self.m.expert(self.layer, expert_id))
            cursor = 0

        def project(proj, inputs):
            nonlocal cursor
            key = f"blk.{self.layer}.ffn_{proj}_exps.weight"
            t = self.m.tensors[key]
            if cache is not None:
                return self.native.matmul(slot[proj], t.kind, inputs, expert_id % 2)
            cols, rows, _ = t.ne
            length = rows*t.row_bytes
            if not self.native:
                raw = self.m.read(key, expert_id*length, length)
                return self.ggml.project(raw, t.kind, inputs)
            buf = tile(blob[cursor:cursor+length], t.kind, rows, cols)
            cursor += length
            return self.native.matmul(np.frombuffer(buf, np.uint8).reshape(rows, -1),
                                      t.kind, inputs, expert_id % 2)

        gate, up = project("gate", x), project("up", x)
        return project("down", self.activate(gate, up))

    def router(self, x):
        logits = x @ self.f32("ffn_gate_inp.weight").T
        ids, weights = route(logits, self.f32("exp_probs_b.bias"))
        return logits, ids, weights

    def expert_slots(self, x, ids):
        slots = np.empty((*ids.shape, x.shape[1]), dtype=self.dtype)
        for expert in np.unique(ids):
            rows, pos = np.where(ids == expert)
            slots[rows, pos] = self.expert(int(expert), x[rows])
        return slots

    def moe(self, x):
        logits, ids, weights = self.router(x)
        slots = self.expert_slots(x, ids)
        routed = sum(slots[:, i]*weights[:, i, None] for i in range(8))
        g = self.rows("ffn_gate_shexp", x)
        u = self.rows("ffn_up_shexp", x)
        shared = self.reduce("ffn_down_shexp", self.activate(g, u))
        return dict(logits=logits, weights=weights, slots=slots, routed=routed, shared=shared), ids

    def forward(self, streams):
        x, post, residual = self.pre(streams.astype(self.dtype), "attn")
        attn, selection = self.attention(x)
        mid = residual + post*attn["attn_out"][:, None, :]
        z, post, residual = self.pre(mid, "ffn")
        moe, ids = self.moe(z)
        out = residual + post*(moe["routed"] + moe["shared"])[:, None, :]
        metrics = dict(attn_norm=x, **attn, attn_post=mid, ffn_norm=z, **moe, out=out)
        return metrics, ids, selection


def read_dump(path, name, dtype="<f4"):
    return np.fromfile(path / (name+".bin"), dtype=dtype)


def external(path, stage, got, ids):
    report = {}
    for key, name in (("attn_norm","attn_norm"), ("q_resid","q_resid"), ("kv_cmpr","kv_cmpr"),
                      ("attn_out","attn_out"), ("attn_post","hc_attn_post"), ("ffn_norm","ffn_norm"),
                      ("logits","ffn_moe_logits"), ("routed","ffn_moe_out"), ("shared","ffn_shexp"),
                      ("out","l_out")):
        ref = read_dump(path, name+"-3").reshape(got[key].shape)
        report[key] = float(np.linalg.norm(got[key]-ref)/np.linalg.norm(ref))
    pool = read_dump(path, "indexer_pool_k_new-3").reshape(-1, 128)[:len(got["pool"])]
    score = read_dump(path, "indexer_score-3").reshape(len(IDS), -1)
    expected_mask = np.arange(score.shape[1])[None, :] < (np.arange(1, len(IDS)+1)//4)[:, None]
    np.testing.assert_array_equal(np.isfinite(score), expected_mask)
    ref = score[expected_mask]
    active = got["scores"][expected_mask[:, :len(pool)]]
    report["indexer_pool"] = float(np.linalg.norm(got["pool"]-pool)/np.linalg.norm(pool))
    report["indexer_score"] = float(np.linalg.norm(active-ref)/np.linalg.norm(ref))
    if not np.isfinite(list(report.values())).all():
        raise ValueError("invalid external comparison")
    for key, rel in report.items():
        # Same relative-L2 bound as parity.compare.
        if rel > 1e-4:
            raise ValueError(f"{key}: relative L2 {rel}")
    ext_ids = read_dump(path, "ffn_moe_topk-3", "<i4").reshape(ids.shape)
    # Isolate routing from GGML activation quantization in previous projections.
    normalized = read_dump(path, "ffn_norm-3").reshape(len(ids), -1)
    replay, weights = route(normalized @ stage.f32("ffn_gate_inp.weight").T, stage.f32("exp_probs_b.bias"))
    np.testing.assert_array_equal(replay, ext_ids)
    recorded = read_dump(path, "ffn_moe_weights_scaled-3").reshape(weights.shape)
    np.testing.assert_allclose(weights, recorded, atol=1e-6, rtol=1e-5)
    return dict(relative_l2=report, top8=ext_ids.tolist(), same_slots=int((ext_ids==ids).sum()),
                same_set_count=sum(len(set(a)&set(b)) for a,b in zip(ext_ids, ids)),
                router_replay=int(replay.size), replay_max_abs=float(np.abs(weights-recorded).max()))


def prefix(model, native):
    block = Block(model, native)
    streams = block.embedding(IDS)[:, None, :].repeat(4, axis=1)
    outputs = {}
    for i in range(3):
        streams = Block(model, native, i).forward(streams)["out"]
        outputs[f"block{i}"] = streams
    return outputs


def boundary(native):
    # Synthetic 513th group. Force one group out, retain a three-token tail.
    rng = np.random.default_rng(82)
    n = 2055
    q = rng.standard_normal((64, 512), dtype=np.float32)
    cache = rng.standard_normal((n, 512), dtype=np.float32)
    scores = rng.permutation(n//4)
    dropped = int(scores.argmin())
    idx = select(scores, n)
    keep = np.arange(n)//4 != dropped
    np.testing.assert_array_equal(idx, np.flatnonzero(keep))
    score = q.astype(np.float64) @ cache.T / 16
    score[:, ~keep] = -np.inf
    ref = softmax(score) @ cache
    got = np.concatenate([latent_mla(group[None], cache, [idx], native, r)[0]
                          for r, group in enumerate(np.split(q, 2))])
    return dict(n=n, removed=dropped, retained=len(idx), **compare({"latent":ref}, {"latent":got}))


def run(model, args):
    data = read_dump(args.dump, "l_out-2").reshape(len(IDS),4,4096)
    fingerprint = hashlib.sha256(data.tobytes()).hexdigest()
    if args.prepare:
        ref, ids, selected = DSA(model, ggml=GGML(args.ggml)).forward(data)
        prev = prefix(model, None)
        full, routes, _ = DSA(model, ggml=GGML(args.ggml)).forward(prev["block2"])
        with args.prepare.open("xb") as f:
            np.savez(f, **ref, ids=ids, selection=np.concatenate(selected), fingerprint=fingerprint,
                     **prev, block3=full["out"], prefix_ids=routes)
        return dict(prepared=fingerprint, ids=ids.tolist())

    native = Native(args.cuda)
    stage = DSA(model, native)
    with np.load(args.ref, allow_pickle=False) as archive:
        if archive["fingerprint"].item()!=fingerprint:
            raise ValueError("dump mismatch")
        got, ids, selected = stage.forward(data)
        np.testing.assert_array_equal(ids, archive["ids"])
        np.testing.assert_array_equal(np.concatenate(selected), archive["selection"])
        metrics = compare({k:archive[k] for k in got}, got)
        prev = prefix(model, native)
        full, routes, _ = stage.forward(prev["block2"])
        np.testing.assert_array_equal(routes, archive["prefix_ids"])
        prev["block3"] = full["out"]
        prefix_metrics = compare({k: archive[k] for k in prev}, prev)
    from ggml_activations import Rounded
    rounded = DSA(model, Rounded(args.cuda, args.ggml.parent))
    replay, rounded_ids, _ = rounded.forward(data)
    matched = external(args.dump, rounded, replay, rounded_ids)
    np.testing.assert_array_equal(rounded_ids, matched["top8"])
    return dict(tokens=IDS, backend="cuda" if args.cuda else "cpu", ranks=2, input_sha256=fingerprint,
                top8=ids.tolist(), unique_experts=len(np.unique(ids)), slots_by_rank=np.bincount(
                    ids.ravel()%2, minlength=2).tolist(), selected=[s.tolist() for s in selected],
                metrics=metrics, llama_cpp=external(args.dump, stage, got, ids),
                rounded_vs_llama=matched, prefix_metrics=prefix_metrics,
                prefix_top8=routes.tolist(), sparse_boundary=boundary(native))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--dump", type=Path, default=Path("probe"))
    parser.add_argument("--ggml", type=Path, default=Path("libggml-base.so"))
    parser.add_argument("--ref", type=Path, default=Path("block3.npz"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--cuda", action="store_true")
    with_args = parser.parse_args()
    with Model(with_args.paths) as model:
        print(json.dumps(run(model, with_args), indent=2, allow_nan=False))
