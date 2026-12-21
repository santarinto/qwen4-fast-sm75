"""Offline tests. No weight files, network or GPU needed."""
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from s24 import ARCH, CONFIG, GGML_INFO, MAX_CONTEXT, Model, Tensor, schema
from parity import Block, Native, compare, hc
from repack import ExpertCache, tile, untile
from test_pack_gguf_iq_multishard import enc_kv, gguf_str, write_gguf
from pack_gguf_iq import GGUFReaderFast


FIXTURE = json.loads(Path(__file__).with_name("s24_fixture.json").read_text())


def sparse_shards(root, *, arch="glm5next", bad="", overlap=False):
    # Real dimensions, sparse holes in place of 94.7 GB of data. Interleave
    # projections across shards deliberately, unlike the file order on disk.
    paths = []
    entries = sorted(schema())
    # Digest of the sorted (name, GGML type, dimensions) list from the three
    # original shard headers, independent of the implementation of schema().
    encoded = json.dumps(entries, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != FIXTURE["schema_sha256"]:
        raise AssertionError("S24 tensor schema changed")
    for i in range(3):
        path = root / f"S24-{i+1:05}-of-00003.gguf"
        paths.append(path)
        kv = [("general.architecture", 8, ARCH if i == 0 else arch),
              ("split.no", 2, i), ("split.count", 2, 3), ("split.tensors.count", 5, 1412)]
        if i == 0:
            types = {int: 4, float: 6, bool: 7, list: 9}
            for k, v in CONFIG.items():
                vt = types[type(v)]
                kv.append((ARCH+"."+k, vt, (types[type(v[0])], v) if vt == 9 else v))
        items = entries[i::3]
        header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(items), len(kv)))
        for entry in kv:
            header += enc_kv(*entry)
        size = 0
        for j, (key, kind, dims) in enumerate(items):
            if key == bad:
                dims = (dims[0]*2, *dims[1:])
            _, bs, nb = GGML_INFO[kind]
            header += gguf_str(key) + struct.pack("<I", len(dims))
            header += struct.pack(f"<{len(dims)}QIQ", *dims, kind, 0 if j == 1 and overlap else size)
            size = (size + math.prod(dims)//bs*nb + 31) & ~31
        with path.open("wb") as f:
            f.write(header)
            f.truncate(((len(header)+31) & ~31) + size)
    return paths


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_stile_lru(self):
        paths = sparse_shards(self.root)
        with Model(paths) as model:
            small, large = 7012352, 7536640
            cache = ExpertCache(model, small + large)
            for layer in (3, 40):
                for p in ("gate", "up", "down"):
                    t = model.tensors[f"blk.{layer}.ffn_{p}_exps.weight"]
                    with paths[t.shard].open("r+b") as f:
                        f.seek(t.offset + 287 * (t.nbytes // 288))
                        f.write(bytes([layer, len(p)]))
                slot = cache.get(model, layer, 287)
                for p, packed in slot.items():
                    t = model.tensors[f"blk.{layer}.ffn_{p}_exps.weight"]
                    raw = model.read(f"blk.{layer}.ffn_{p}_exps.weight", 287*packed.size, packed.size)
                    self.assertEqual(packed.tobytes(), tile(raw, t.kind, t.ne[1], t.ne[0]))
                    self.assertFalse(packed.flags.writeable)
            self.assertEqual(cache.used, cache.capacity)
            cache.get(model, 3, 287)  # refresh the larger slot
            cache.get(model, 40, 0)
            self.assertEqual((cache.hits, cache.misses, cache.evictions), (1, 3, 1))
            self.assertIsNot(cache.get(model, 40, 287), slot)
            self.assertEqual(cache.used, 2*small)
            cache.get(model, 3, 0)
            self.assertEqual(cache.used, small + large)
            with self.assertRaises(ValueError):
                cache.get(object(), 3, 0)
            with self.assertRaises(ValueError):
                cache.get(model, 3, 288)
            tiny = ExpertCache(model, small - 1)
            self.assertTrue(tiny.get(model, 40, 0))
            self.assertEqual(tiny.used, 0)
        self.assertEqual(cache.used, 0)

    def test_index_and_slot(self):
        paths = sparse_shards(self.root)
        with Model(paths[::-1]) as m:
            self.assertEqual(m.summary()["pp2"], FIXTURE["pp2"])
            self.assertEqual(m.summary(MAX_CONTEXT)["pp2"], FIXTURE["pp2_1M"])
            self.assertEqual(m.tensors["blk.40.ssm_conv1d_k.weight"].ne, (4, 1, 8192))
            self.assertEqual(m.tensors["blk.45.ffn_down_exps.weight"].kind, 11)
            self.assertEqual(m.tensors["blk.3.attn_k_b.weight"].ne, (256, 512, 64))
            expected = bytearray()
            for val, part in enumerate(("gate", "up", "down"), start=1):
                t = m.tensors[f"blk.40.ffn_{part}_exps.weight"]
                stride = t.nbytes//288
                with paths[t.shard].open("r+b") as f:
                    f.seek(t.offset + stride*287)
                    f.write(bytes([val]))
                expected += bytes([val]) + bytes(stride-1)
            self.assertEqual(m.expert(40, 287), expected)
            for args in ((45, 0), (2, 0), (5, 288), (5, -1)):
                with self.assertRaises(ValueError):
                    m.expert(*args)
            with self.assertRaises(ValueError):
                m.summary(MAX_CONTEXT+1)
            with self.assertRaises(ValueError):
                m.read("token_embd.weight", -1, 1)

    def test_bad_headers(self):
        for case in (dict(arch="qwen4exp"), dict(bad="blk.3.attn_k_b.weight"), dict(overlap=True)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                Model(sparse_shards(self.root, **case)[0])
        paths = sparse_shards(self.root)
        with self.assertRaises(ValueError):
            Model([paths[0], paths[1], paths[1]])
        with paths[1].open("r+b") as f:
            f.truncate(paths[1].stat().st_size - 4096)
        with self.assertRaises(ValueError):
            Model(paths)
        paths[2].unlink()
        with self.assertRaises(ValueError):
            Model(paths[0])


def tiny_layer(path):
    # Keep 128-wide heads, all quant formats and complete blocks on both ranks.
    rng = np.random.default_rng(82)
    data = []
    for name, kind, dims in schema():
        if not (name.startswith("blk.0.") or name == "token_embd.weight"):
            continue
        sizes = {4096: 256, 8192: 512, 64: 4, 16384: 1024, 12288: 512, 154880: 8}
        dims = tuple(sizes.get(x, x) for x in dims)
        _, bs, nb = GGML_INFO[kind]
        if kind == 0:
            raw = rng.normal(0, .03, math.prod(dims)).astype("f")
            if "norm" in name:
                raw += 1
            if name.endswith("ssm_a"):
                raw -= 1
        else:
            raw = rng.integers(256, size=(math.prod(dims)//bs, nb), dtype=np.uint8)
            for off in {8: [0], 12: [0, 2], 14: [208]}[kind]:
                scale = {8: .0005, 12: .0001, 14: .00002}[kind]
                raw[:, off:off+2] = np.array([scale], dtype="<f2").view(np.uint8)
        data.append((name, dims, kind, raw.tobytes()))
    write_gguf(path, data, [])


class NumericTests(unittest.TestCase):
    def test_full_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            tiny_layer(path)
            reader = GGUFReaderFast(path)
            try:
                # Only this reduced fixture bypasses the strict S24 schema.
                ids = [2, 1, 4, 0, 2]
                ref = Block(reader_adapter(reader)).run(ids)
                candidate = Block(reader_adapter(reader), Native())
                got = candidate.run(ids)
                compare(ref, got)
                prefix = candidate.run(ids[:2])
                # NumPy/OpenBLAS GEMM may accumulate differently for 2 vs 5 rows.
                np.testing.assert_allclose(got["out"][:2], prefix["out"], rtol=1e-5, atol=1e-6)
                self.assertGreater(np.linalg.norm(got["state"]), 0)
                self.assertFalse(np.allclose(got["out"][0], got["out"][-1]))
                for name, array in candidate.run(ids).items():
                    np.testing.assert_array_equal(got[name], array)
                got["out"][0, 0, 0] += .01
                with self.assertRaises(AssertionError):
                    compare(ref, got)
            finally:
                reader.close()

    def test_hc_orientation(self):
        streams = np.eye(4)[None, :, :]
        mix = np.roll(np.eye(4), 1, axis=1)*30
        base = np.r_[np.zeros(8), mix.ravel()]
        x, post, residual = hc(streams, np.zeros((24, 16)), base, np.ones(3))
        np.testing.assert_allclose(x, .500001)
        np.testing.assert_allclose(post, 1.)
        np.testing.assert_allclose(residual[0], mix.T/30, atol=1e-5)

    def test_repack(self):
        rng = np.random.default_rng(36)
        for kind in (16, 18, 22):
            for cols in (2048, 4096):
                raw = rng.bytes(32*cols//256*GGML_INFO[kind][2])
                packed = tile(raw, kind, 32, cols)
                self.assertEqual(untile(packed, kind, 32, cols), raw)


def reader_adapter(reader):
    class Fixture:
        read = Model.read
        shards = [reader]
        tensors = {key: Tensor(0, off, size, size//math.prod(ne[1:]), kind, ne)
                   for key, (ne, kind, off, size) in reader.tensors.items()}
    return Fixture()


class GuardTests(unittest.TestCase):
    def test_mock_preflight(self):
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "bin"
            tools.mkdir()
            for command, script in {
                "ps": 'echo "$JOBS"',
                "nvidia-smi": 'if [[ "$*" == *compute-apps* ]]; then echo "$APPS"; '
                              'else printf "0, 0, 0\\n1, %s, 0\\n" "$USED"; fi',
                "gpu-lock": '''if [[ "$1" == status ]]; then
                    echo "Status: $STATUS"
                    echo "  child_pid: $OWNER"
                else
                    while [[ "$1" != -- ]]; do shift; done
                    shift
                    export OWNER=$$ STATUS=BUSY JOBS="$DURING"
                    exec "$@"
                fi''',
                "fake-python": 'echo "$*"',
            }.items():
                path = tools / command
                path.write_text("#!/bin/bash\n" + script + "\n")
                path.chmod(0o700)
            env = dict(HOME=tmp, PATH=f"{tools}:/usr/bin:/bin", JOBS="", APPS="", USED="0",
                       STATUS="FREE", DURING="", PYTHON="fake-python", GLM_MODEL_DIR=tmp)
            build = "bash ./ci-bench/job1/run_build.sh"
            env.update(JOBS=build, DURING=build)
            for change in [dict(JOBS=build+" && run_bench"), dict(DURING=build+" deepseek"),
                           dict(JOBS="./ci-bench/job1/run_bench.sh"),
                           dict(STATUS="BUSY"), dict(JOBS="deepseek run"), dict(APPS="42"),
                           dict(USED="128"), dict(DURING="maya-ds4"), {}]:
                with self.subTest(change=change):
                    p = subprocess.run(["bash", Path(__file__).with_name("sanity.sh")],
                                       capture_output=True, text=True, env=env | change)
                    self.assertEqual(p.returncode, 75 if change else 0, p.stderr)
                    self.assertEqual("--cuda" in p.stdout, not change)
