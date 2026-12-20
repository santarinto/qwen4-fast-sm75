"""Block 0. FP64 NumPy reference vs two FP32 ranks using packed GGUF projections."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np

from s24 import Model, GGML_INFO
from pack_gguf_iq import dequant_ggml_blocks_f32

D = 128


def check(rc):
    if rc:
        raise RuntimeError(f"native rc={rc} (-2: need two devices, -3: need sm_75)")


class Native:
    dense_model = None

    def __init__(self, cuda=False):
        self.lib = ct.CDLL(str(Path(__file__).with_name("native.so")))
        i = ct.c_int
        f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        self.lib.matvec.argtypes = [i, i, u, f, f, i, i, i]
        self.lib.kda.argtypes = [i, f, f, f, i]
        self.lib.latent.argtypes = [i, f, f, f, i, i]
        self.cuda = cuda
        if cuda:
            check(self.lib.check_pair())

    def matmul(self, raw, kind, x, rank):
        _, bs, nb = GGML_INFO[kind]
        rows, pitch = raw.shape
        if kind not in (8, 12, 14, 16, 18, 22) or x.shape[1]*nb != pitch*bs or pitch % nb:
            raise ValueError("bad projection")
        raw = np.ascontiguousarray(raw)
        y = np.empty((len(x), rows), np.float32)
        for row, dst in zip(x, y):
            check(self.lib.matvec(rank if self.cuda else -1, kind, raw, np.ascontiguousarray(row),
                                  dst, rows, x.shape[1], pitch))
        return y

    def latent(self, q, kv, rank):
        if not self.cuda or q.ndim != 2 or kv.ndim != 2 or q.shape[1] != 512 or kv.shape[1] != 512:
            raise ValueError("invalid CUDA latent attention")
        y = np.empty(q.shape, np.float32)
        check(self.lib.latent(rank, np.ascontiguousarray(q), np.ascontiguousarray(kv),
                              y, len(q), len(kv)))
        return y

    def scan(self, q, k, v, decay, beta, rank):
        steps, heads, dim = q.shape
        if dim != D or any(a.shape != q.shape for a in (k, v, decay)) or beta.shape != (steps, heads):
            raise ValueError("bad KDA shape")
        state = np.zeros((heads, D, D), np.float32)
        out = np.empty((steps, heads, D), np.float32)
        for t in range(steps):
            inputs = np.concatenate([a[t].ravel() for a in (q, k, v, decay, beta)])
            check(self.lib.kda(rank if self.cuda else -1, state, inputs, out[t], heads))
        return out, state.transpose(0, 2, 1)


def reference_scan(q, k, v, decay, beta):
    # State indexed by head, key, value.
    state = np.zeros((q.shape[1], D, D), np.float64)
    out = []
    for qt, kt, vt, dt, bt in zip(q, k, v, decay, beta):
        state *= dt[:, :, None]
        error = vt - np.einsum("hk,hkv->hv", kt, state)
        state += np.einsum("hk,hv,h->hkv", kt, error, bt)
        out.append(np.einsum("hk,hkv->hv", qt, state) / np.sqrt(D))
    return np.stack(out), state


def rms(x):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def silu(x):
    return x * sigmoid(x)


def hc(streams, fn, base, scale):
    """mHC. Mixing matrix is [source,destination], normalize destinations first."""
    eps = 1e-6
    mix = rms(streams.reshape(len(streams), -1)) @ fn.T
    mix = mix * np.repeat(scale, (4, 4, 16)) + base
    pre = sigmoid(mix[:, :4]) + eps
    post = 2 * sigmoid(mix[:, 4:8])
    comb = mix[:, 8:].reshape(-1, 4, 4)
    comb = np.exp(comb - comb.max(axis=2, keepdims=True))
    comb = comb / comb.sum(axis=2, keepdims=True) + eps
    for step in range(20):
        if step:
            comb /= comb.sum(axis=2, keepdims=True) + eps
        comb /= comb.sum(axis=1, keepdims=True) + eps
    x = np.einsum("ts,tsh->th", pre, streams)
    residual = np.einsum("tsd,tsh->tdh", comb, streams)
    return x, post[:, :, None], residual


class Block:
    def __init__(self, model, native=None, layer=0):
        self.m = model
        self.layer = layer
        self.native = native
        self.dtype = np.float32 if native else np.float64

    def f32(self, name):
        key = f"blk.{self.layer}." + name
        t = self.m.tensors[key]
        if t.kind != 0:
            raise ValueError(key)
        return np.frombuffer(self.m.read(key), "<f4").reshape(t.ne[::-1]).astype(self.dtype)

    def embedding(self, ids):
        key = "token_embd.weight"
        t = self.m.tensors[key]
        rows = []
        for token in ids:
            data = self.m.read(key, token*t.row_bytes, t.row_bytes)
            raw = np.frombuffer(data, np.uint8)
            row = dequant_ggml_blocks_f32(raw, t.kind)
            rows.append(row)
        return np.stack(rows).astype(self.dtype)

    def project(self, name, x, rank=0, split=None):
        key = f"blk.{self.layer}.{name}.weight"
        t = self.m.tensors[key]
        rows = t.ne[1]
        start = 0
        if split == "rows":
            rows //= 2
            start = rank * rows
            if self.native and self.native.dense_model is not None:
                return self.native.dense_matmul(self.m, key, start, rows, x, rank)
        raw = np.frombuffer(self.m.read(key, start*t.row_bytes, rows*t.row_bytes), np.uint8)
        raw = raw.reshape(rows, t.row_bytes)
        if split == "cols":
            raw = np.split(raw, 2, axis=1)[rank]
        if self.native:
            return self.native.matmul(raw, t.kind, x, rank)
        # Bound dequant scratch independently of the full weight size.
        chunks = []
        for i in range(0, rows, 256):
            w = dequant_ggml_blocks_f32(raw[i:i+256].ravel(), t.kind)
            chunks.append(x @ w.reshape(-1, t.ne[0]).astype(np.float64).T)
        return np.concatenate(chunks, axis=1)

    def pre(self, streams, part):
        args = [self.f32(f"hc_{part}_{p}.weight") for p in ("fn", "base", "scale")]
        x, post, residual = hc(streams, *args)
        return rms(x) * self.f32(part + "_norm.weight"), post, residual

    def attention(self, x, rank):
        heads = self.f32("ssm_a").size
        count = heads // 2 if self.native else heads
        hs = slice(rank*count, (rank+1)*count)
        cs = slice(rank*count*D, (rank+1)*count*D)
        split = "rows" if self.native else None
        qkv, tails = [], []
        for p in "qkv":
            z = self.project("attn_" + p, x, rank, split)
            conv = self.f32(f"ssm_conv1d_{p}.weight").reshape(-1, 4)[cs]
            padded = np.pad(z, ((3, 0), (0, 0)))
            tails.append(padded[-3:])
            if self.native:
                y = sum(padded[i:i+len(x)] * conv[:, i] for i in range(4))
            else:
                windows = np.lib.stride_tricks.sliding_window_view(padded, 4, axis=0)
                y = np.einsum("tck,ck->tc", windows, conv)
            qkv.append(silu(y).reshape(len(x), count, D))
        q, k, v = qkv
        for a in (q, k):
            a /= np.sqrt(np.sum(a*a, axis=-1, keepdims=True) + 1e-6)

        def low_rank(p):
            a = self.project(f"ssm_{p}_a", x, rank)
            return self.project(f"ssm_{p}_b", a, rank, split).reshape(q.shape)

        f = low_rank("f") + self.f32("ssm_dt.bias")[cs].reshape(count, D)
        # GGUF already stores -exp(A_log).
        decay = np.exp(-5 * sigmoid(-self.f32("ssm_a")[hs, None] * f))
        beta = sigmoid(self.project("ssm_beta", x, rank, split))
        if self.native:
            scan, state = self.native.scan(q, k, v, decay, beta, rank)
        else:
            scan, state = reference_scan(q, k, v, decay, beta)
        gated = rms(scan) * self.f32("ssm_norm.weight") * sigmoid(low_rank("g"))
        y = self.project("attn_output", gated.reshape(len(x), -1), rank,
                         "cols" if self.native else None)
        return y, state, np.stack(tails), scan

    def ffn(self, x, rank):
        split = "rows" if self.native else None
        gate = self.project("ffn_gate", x, rank, split)
        up = self.project("ffn_up", x, rank, split)
        z = silu(np.minimum(gate, 10)) * np.clip(up, -10, 10)
        return self.project("ffn_down", z, rank, "cols" if self.native else None)

    def run(self, ids):
        return self.forward(self.embedding(ids)[:, None, :].repeat(4, axis=1))

    def forward(self, streams):
        ranks = range(2 if self.native else 1)
        x, post, residual = self.pre(streams, "attn")
        attn, states, tails, scans = zip(*(self.attention(x, r) for r in ranks))
        # Ordered FP32 host reduction, no peer reads or NVLink dependency.
        mid = residual + post * sum(attn)[:, None, :]
        x, post, residual = self.pre(mid, "ffn")
        y = sum(self.ffn(x, r) for r in ranks)
        return dict(tail=np.concatenate(tails, axis=-1), state=np.concatenate(states),
                    scan=np.concatenate(scans, axis=1), attn_post=mid, ffn=y,
                    out=residual + post*y[:, None, :])


def compare(ref, got):
    metrics = {}
    for key, expected in ref.items():
        actual = got[key]
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"non-finite {key}")
        err = np.abs(actual - expected)
        rel = float(np.linalg.norm(err) / max(np.linalg.norm(expected), 1e-30))
        metrics[key] = {"max_abs": float(err.max()), "relative_l2": rel}
        np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5, err_msg=key)
        if rel > 1e-4:
            raise ValueError(f"{key}: relative L2 {rel}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--ids", type=int, nargs="+", default=[154822, 154824])
    parser.add_argument("--cuda", action="store_true", help="two idle sm_75 devices required")
    args = parser.parse_args()
    native = Native(args.cuda)
    with Model(args.paths) as model:
        ref = Block(model).run(args.ids)
        got = Block(model, native).run(args.ids)
        print(json.dumps(dict(ids=args.ids, backend="cuda" if args.cuda else "cpu",
                              ranks=2, metrics=compare(ref, got)), indent=2))
