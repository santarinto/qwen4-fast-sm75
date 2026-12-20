import ctypes as ct
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from q8 import DeviceExperts, Q8, dense_slices, s24
from repack import tile


class DenseTests(unittest.TestCase):
    def test_device_expert_lru(self):
        # Two slots per rank. Use host buffers to inspect uploads and slot reuse.
        model = Mock()
        model.shards = [Mock(mm=bytes(range(256))*16)]
        model.tensors = {
            f"blk.{i}.ffn_{part}_exps.weight": s24.Tensor(0, j*512, 288, 1, 16, (1,1,288))
            for i in range(3,45) for j,part in enumerate(("gate","up","down"))}
        buffers = [ct.create_string_buffer(6) for _ in range(2)]
        gpu = Mock()
        def alloc(rank, size, out):
            self.assertEqual(size,6)
            out._obj.value = ct.addressof(buffers[rank])
            return 0
        def upload(rank, dst, src, size):
            ct.memmove(dst,src,size)
            return 0
        gpu.dense_alloc.side_effect = alloc
        gpu.dense_upload.side_effect = upload
        gpu.dense_free.return_value = 0
        with ExitStack() as stack:
            with self.assertRaises(ValueError):
                DeviceExperts(model,gpu,2,stack)
            cache = DeviceExperts(model,gpu,7,stack)
            first = cache.get(model,3,2)
            other = cache.get(model,3,3)
            second = cache.get(model,3,4)
            self.assertIs(cache.get(model,3,2),first)
            replacement = cache.get(model,4,6)
            self.assertEqual(replacement["gate"],second["gate"])
            self.assertEqual(buffers[0].raw,bytes([2]*3+[6]*3))
            self.assertEqual((cache.hits,cache.misses,cache.evictions,cache.uploaded),(1,4,1,12))
            gpu.dense_upload.side_effect = [0,1]
            with self.assertRaises(RuntimeError):
                cache.get(model,4,8)
            self.assertIs(cache.get(model,3,3),other)
            gpu.dense_upload.side_effect = upload
            cache.get(model,3,10)
            cache.get(model,3,12)
            self.assertEqual(buffers[0].raw,bytes([10]*3+[12]*3))
            with self.assertRaises(ValueError):
                cache.get(object(),3,12)
        self.assertEqual(gpu.dense_free.call_count,2)
        with self.assertRaises(ValueError):
            cache.get(model,3,12)

    def test_s24_placement(self):
        model = ExitStack()
        model.tensors = {}
        for key, kind, ne in s24.schema():
            _, block, size = s24.GGML_INFO[kind]
            pitch = ne[0]//block*size
            model.tensors[key] = s24.Tensor(0, 0, 0, pitch, kind, ne)
        plan = list(dense_slices(model))
        self.assertEqual(len(set(plan)), 2485)
        self.assertEqual([sum(n*model.tensors[k].row_bytes for k, _, n, r in plan if r == rank)
                          for rank in (0, 1)], [2531528704, 2506584064])
        self.assertIn(("output.weight", 147456, 7424, 0), plan)
        self.assertIn(("blk.3.attn_k_b.weight", 31*512, 512, 0), plan)
        self.assertIn(("blk.3.attn_v_b.weight", 32*256, 256, 1), plan)
        self.assertFalse(any("exps." in k or k.startswith("blk.45.") for k, *_ in plan))

    def test_model_lifetime_and_upload_failure(self):
        backend = Q8.__new__(Q8)
        backend.cuda = True
        backend.gpu = Mock()
        def alloc(rank, size, out):
            out._obj.value = (rank+1) << 34
            return 0
        backend.gpu.dense_alloc.side_effect = alloc
        backend.gpu.dense_free.return_value = 0
        backend.gpu.dense_upload.side_effect = [0, 1, 0, 0]
        key = "blk.0.attn_q.weight"
        with ExitStack() as model:
            model.tensors = {key: s24.Tensor(0,0,288,144,12,(256,2))}
            model.read = lambda key, start, size: bytes(size)
            with self.assertRaises(RuntimeError):
                backend.load_dense(model)
            self.assertIsNone(backend.dense_model)
            self.assertEqual(backend.gpu.dense_free.call_count, 2)
            self.assertEqual(backend.load_dense(model), [144,144])
            with self.assertRaises(ValueError):
                backend.load_dense(model)
            with self.assertRaises(ValueError):
                backend.dense_matmul(object(), key, 0, 1, None, 0)
            with self.assertRaises(KeyError):
                backend.dense_matmul(model, key, 0, 1, None, 1)
        self.assertIsNone(backend.dense_model)
        self.assertEqual(backend.gpu.dense_free.call_count, 4)


@unittest.skipUnless(all(Path(p).exists() for p in ("q8_dot.so","q8_ops.so")), "make q8 first")
class DotTests(unittest.TestCase):
    def test_native_gguf_expert(self):
        backend = Q8(emulate=True)
        rng = np.random.default_rng(88)
        for kind, cols in ((16,4096), (18,2048), (22,2048)):
            pitch = cols//256*s24.GGML_INFO[kind][2]
            raw = rng.integers(0,256,(32,pitch),np.uint8)
            blocks = raw.reshape(32,cols//256,-1)
            blocks[:,:,:2] = rng.uniform(0,0.01,blocks.shape[:2]).astype("<f2").view(np.uint8).reshape(32,-1,2)
            w = np.frombuffer(tile(raw,kind,32,cols),np.uint8).reshape(raw.shape)
            for n in (1,5):
                x = rng.standard_normal((n,cols),dtype=np.float32)
                want = backend.matmul(w,kind,x,0)
                encoded = np.empty((n,cols//256*292),np.uint8)
                backend.codecs["K"][0](x,encoded,x.size)
                actual = np.empty_like(want)
                rc = backend.gpu.q8dot_gguf(-1,kind,cols,32,n,pitch,raw.ctypes.data,encoded,actual)
                self.assertEqual(rc,0)
                self.assertEqual(actual.tobytes(),want.tobytes())

    def test_parity(self):
        ref, ours = Q8(), Q8(emulate=True)
        rng = np.random.default_rng(82)
        x = rng.standard_normal((5,4096), dtype=np.float32)
        x[0] = 0
        for kind in (8,12,14,16,18,22):
            with self.subTest(kind=kind):
                _, block, size = s24.GGML_INFO[kind]
                w = rng.integers(0,256,(32,4096//block,size),np.uint8)
                offset = 208 if kind==14 else 0
                scales = rng.uniform(0.001,0.05,w.shape[:2]+(2 if kind==12 else 1,)).astype("<f2")
                w[...,offset:offset+scales.shape[-1]*2] = scales.view(np.uint8)
                if kind==8:
                    w[...,2:][w[...,2:]==128] = 129
                if kind>=16:
                    w = np.frombuffer(tile(w,kind,32,4096),np.uint8)
                w = w.reshape(32,-1)
                expected = ref.matmul(w,kind,x,0)
                self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                np.testing.assert_array_equal(expected,ours.matmul(w,kind,x,1))

    def test_pitch(self):
        with self.assertRaises(ValueError):
            Q8().matmul(np.empty((8,145),np.uint8),12,np.zeros((1,256),np.float32),0)


class VerificationTests(unittest.TestCase):
    def test_reject_invalid_outputs(self):
        from q8 import difference, validate
        x = np.array([1],np.float32)
        with self.assertRaises(ValueError):
            difference(x,x*np.nan)
        with self.assertRaises(ValueError):
            difference(x,x[:,None])
        same = difference(x,x)
        bad = difference(x,np.nextafter(x,x+1))
        valid = dict(blocks={"3":same},same_slots=40,total_slots=40,
                     max_weight_error=0,head=same,logits=same)
        validate(valid)
        for change in (dict(blocks={"3":bad}), dict(same_slots=39),
                       dict(max_weight_error=1e-9), dict(head=bad), dict(logits=bad)):
            with self.assertRaises(ValueError):
                validate(valid | change)


class TrafficTests(unittest.TestCase):
    def test_only_repeat_inside_layer_counts_as_hit(self):
        import tempfile
        from traffic import account
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ids = np.tile(np.arange(8,dtype="<i4"), (5,1))
            for layer in range(3,45):
                ids.tofile(path/f"ffn_moe_topk-{layer}.bin")
            stats = account(path)
            self.assertEqual(stats["unique"],336)
            self.assertEqual(stats["total"],1680)
            self.assertEqual(stats["new_slots_per_token"],[[168,168]]+[[0,0]]*4)
            self.assertEqual(stats["repeated_bytes"],4*sum(stats["routed_by_parity"]))
            self.assertEqual(sum(stats["routed_by_parity"]),sum(stats["routed_by_stage"]))
            ids[0,0] = 1
            ids.tofile(path/"ffn_moe_topk-3.bin")
            with self.assertRaises(ValueError):
                account(path)


@unittest.skipUnless(all(Path(p).exists() for p in ("q8_dot.so","q8_ops.so")), "make q8 first")
class ReductionTests(unittest.TestCase):
    """The last row must survive GGML's prefill/single-token dispatch exactly."""
    def setUp(self):
        self.ops = Q8().ops
        self.rng = np.random.default_rng(82)

    def rand(self, *shape):
        return self.rng.standard_normal(shape, dtype=np.float32)

    def exact(self, full, one):
        self.assertTrue(np.isfinite(full).all() and np.isfinite(one).all())
        np.testing.assert_array_equal(full[-1:], one)

    def test_mhc(self):
        s = self.rand(6,4,4096)
        fn = self.rand(24,16384)/np.float32(128)
        base, scale, weight = self.rand(24), self.rand(3), self.rand(4096)

        def run(x):
            n = len(x)
            result = [np.empty((n,d),np.float32) for d in (4096,4,16)]
            self.assertEqual(self.ops.mix(n,x,fn,base,scale,weight,*result),0)
            return result

        for full, one in zip(run(s),run(s[-1:])):
            self.exact(full,one)

    def test_routing(self):
        x, w, bias = self.rand(6,4096), self.rand(288,4096)/np.float32(64), self.rand(288)

        def run(x):
            n = len(x)
            result = (np.empty((n,288),np.float32), np.empty((n,8),np.int32),
                      np.empty((n,8),np.float32))
            self.assertEqual(self.ops.routing(n,x,w,bias,*result),0)
            return result

        for full, one in zip(run(x),run(x[-1:])):
            self.exact(full,one)

    def test_mla_heads(self):
        q, kv = self.rand(32,6,512), self.rand(256,512)
        mask = np.full((6,256),-np.inf,np.float32)
        for i in range(6):
            mask[i,:i+1] = 0
        full = np.empty_like(q)
        one = np.empty((32,1,512),np.float32)
        self.assertEqual(self.ops.absorb(6,q,kv,mask,full),0)
        self.assertEqual(self.ops.absorb(1,np.ascontiguousarray(q[:,-1:]),kv,mask[-1:],one),0)
        self.exact(full.transpose(1,0,2), one.transpose(1,0,2))
