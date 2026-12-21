"""S24 Q8 parity runner. All block inputs originate in the embedding table."""
import argparse
import ctypes as ct
import json
import sys
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from threading import RLock
from typing import NamedTuple

import numpy as np

import s24
from block3 import DSA, IDS, external, read_dump, select, softmax
from ggml_activations import Rounded
from parity import check
from repack import ExpertCache, untile

HERE = Path(__file__).resolve().parent
HEAD_CHUNK = 8192


def dense_slices(model):
    """Exactly the q8dot row ranges, including individual DSA heads."""
    for key, t in model.tensors.items():
        if key == "output.weight":
            for start in range(0, t.ne[1], HEAD_CHUNK):
                yield key, start, min(HEAD_CHUNK, t.ne[1]-start), (start//HEAD_CHUNK) % 2
        elif key.startswith("blk.") and not key.startswith("blk.45.") and t.kind in (8,12,14):
            if len(t.ne) == 3:
                _, rows, heads = t.ne
                for h in range(heads):
                    yield key, h*rows, rows, h//(heads//2)
            else:
                rows = t.ne[1]//2
                for rank in (0,1):
                    yield key, rank*rows, rows, rank


class DeviceRows(NamedTuple):
    address: int
    rows: int
    pitch: int


class ExpertJob(ct.Structure):
    _fields_ = [("gate", ct.c_void_p), ("up", ct.c_void_p), ("down", ct.c_void_p),
                ("rows", ct.c_int)]


class DeviceExperts:
    """Native GGUF triples in a fixed-size LRU arena per rank, owned by load_dense."""

    def __init__(self, model, gpu, capacity, cleanup):
        self.model = model
        self.gpu = gpu
        self.lock = RLock()
        self.tables = [OrderedDict(), OrderedDict()]
        self.layers = {}
        for layer in range(3, 45):
            self.layers[layer] = {p: model.tensors[f"blk.{layer}.ffn_{p}_exps.weight"]
                                  for p in ("gate", "up", "down")}
        self.stride = max(sum(t.row_bytes*t.ne[1] for t in parts.values())
                          for parts in self.layers.values())
        self.limit = capacity // self.stride
        if not self.limit:
            raise ValueError("VRAM budget cannot hold one expert per rank")
        self.bases = []
        for rank in range(2):
            base = ct.c_void_p()
            check(gpu.dense_alloc(rank, self.limit*self.stride, ct.byref(base)))
            cleanup.callback(self._release, rank, base)
            self.bases.append(base.value)
        self.clear()

    def _release(self, rank, base):
        with self.lock:
            self.model = None
            self.tables[rank].clear()
            check(self.gpu.dense_free(rank, base))

    def clear(self):
        with self.lock:
            for table in self.tables:
                table.clear()
            self.hits = self.misses = self.evictions = self.uploaded = 0

    def get(self, model, layer, expert):
        with self.lock:
            return self._get(model,layer,expert)

    def _get(self, model, layer, expert):
        if self.model is None or model is not self.model or layer not in self.layers or not 0 <= expert < 288:
            raise ValueError("invalid model or trunk expert")
        rank = expert % 2
        table = self.tables[rank]
        key = layer, expert
        if key in table:
            self.hits += 1
            table.move_to_end(key)
            return table[key]

        # A group holds the lock until both ranks have completed collection.
        self.misses += 1
        if len(table) == self.limit:
            _, victim = table.popitem(last=False)
            ptr = victim["gate"].address
            self.evictions += 1
        else:
            ptr = self.bases[rank] + len(table)*self.stride
        slot = {}
        try:
            for part, t in self.layers[layer].items():
                rows = t.ne[1]
                size = rows*t.row_bytes
                src = np.frombuffer(model.shards[t.shard].mm, np.uint8, size, t.offset + expert*size)
                try:
                    check(self.gpu.dense_upload(rank, ptr, ct.c_char_p(src.ctypes.data), size))
                finally:
                    del src
                slot[part] = DeviceRows(ptr, rows, t.row_bytes)
                self.uploaded += size
                ptr += size
        except BaseException:
            # A failed replacement leaves a hole. Start filling this rank from its base.
            table.clear()
            raise
        table[key] = slot
        return slot


class Q8(Rounded):
    expert_cache = None
    device_expert = False
    group_experts = False

    def __init__(self, cuda=False, emulate=False):
        super().__init__(cuda, HERE if (HERE/"libggml-base.so").exists() else HERE/".ref/bin")
        self.ops = ct.CDLL(str(HERE/"q8_ops.so"))
        self.ops.ggml_cpu_init.restype = None
        self.ops.ggml_cpu_init()
        f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        for name, ints, arrays in [("mix",1,8), ("merge_hc",1,5), ("recurrence",1,10),
                                   ("norm",2,3), ("swiglu",2,3)]:
            getattr(self.ops, name).argtypes = [ct.c_int]*ints + [f]*arrays
        self.ops.absorb.argtypes = [ct.c_int]+[f]*4
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        self.ops.routing.argtypes = [ct.c_int]+[f]*4+[i32,f]
        self.ops.dots.argtypes = [ct.c_int]*4 + [u,u,f]
        self.gpu = ct.CDLL(str(HERE/"q8_dot.so"))
        self.dot = self.gpu.q8dot
        self.dot.argtypes = [ct.c_int]*6 + [u,u,f]
        self.gpu.q8dot_dense.argtypes = [ct.c_int]*6 + [ct.c_void_p,u,f]
        self.gpu.q8dot_gguf.argtypes = self.gpu.q8dot_dense.argtypes
        self.gpu.q8_expert.argtypes = [ct.c_int]*3 + [ct.c_void_p]*3 + [u,f,ct.c_void_p]
        self.gpu.q8_expert_groups.argtypes = [ct.c_int]*4 + [ct.POINTER(ExpertJob),u,f]
        self.gpu.dense_alloc.argtypes = [ct.c_int, ct.c_size_t, ct.POINTER(ct.c_void_p)]
        self.gpu.dense_upload.argtypes = [ct.c_int, ct.c_void_p, ct.c_char_p, ct.c_size_t]
        self.gpu.dense_free.argtypes = [ct.c_int, ct.c_void_p]
        self.emulate = emulate
        self.count = [0, 0]
        self.native_mla = False

    def load_dense(self, model, expert_cache_bytes=0, *, expert_vram_bytes=0, device_expert=False,
                   group_experts=False):
        if not self.cuda or self.dense_model is not None:
            raise ValueError("dense residency needs an unbound CUDA backend")
        if min(expert_cache_bytes, expert_vram_bytes) < 0 or (expert_cache_bytes and expert_vram_bytes):
            raise ValueError("select one nonnegative expert cache budget")
        if (device_expert or group_experts) and not expert_vram_bytes:
            raise ValueError("device expert requires a native GGUF VRAM cache")
        plan = list(dense_slices(model))
        sizes = [0, 0]
        for key, _, rows, rank in plan:
            sizes[rank] += rows*model.tensors[key].row_bytes
        pointers = {}
        bases = [ct.c_void_p(), ct.c_void_p()]
        offsets = [0, 0]
        with ExitStack() as cleanup:
            for rank, base in enumerate(bases):
                check(self.gpu.dense_alloc(rank, sizes[rank], ct.byref(base)))
                cleanup.callback(self._free_dense, rank, base)
            for key, start, rows, rank in plan:
                pitch = model.tensors[key].row_bytes
                data = model.read(key, start*pitch, rows*pitch)
                if len(data) != rows*pitch or offsets[rank]+len(data) > sizes[rank]:
                    raise ValueError(f"invalid dense slice for {key}")
                ptr = bases[rank].value + offsets[rank]
                check(self.gpu.dense_upload(rank, ptr, data, len(data)))
                pointers[key, start, rows, rank] = ptr
                offsets[rank] += len(data)
            if expert_vram_bytes:
                self.expert_cache = DeviceExperts(model, self.gpu, expert_vram_bytes, cleanup)
            model.callback(cleanup.pop_all().close)
        if expert_cache_bytes:
            self.expert_cache = ExpertCache(model, expert_cache_bytes)
        self._dense = pointers
        self.dense_model = model
        self.device_expert = device_expert or group_experts
        self.group_experts = group_experts
        return sizes

    def _free_dense(self, rank, base):
        self.group_experts = False
        self.device_expert = False
        self.expert_cache = None
        self.dense_model = None
        self._dense = {}
        check(self.gpu.dense_free(rank, base))

    def run_expert(self, model, layer, expert, x, *, capture=False):
        """One routed expert. Only the regression requests device intermediates."""
        if not self.device_expert or model is not self.dense_model:
            raise ValueError("device expert is not enabled for this model")
        if x.shape != (len(x),4096) or not 1 <= len(x) <= 8:
            raise ValueError("expected 1..8 S24 rows")
        cache = self.expert_cache
        slot = cache.get(model, layer, expert)
        rank = expert % 2
        kind = cache.layers[layer]["down"].kind
        buf = np.empty((len(x),16*292),np.uint8)
        self.codecs["K"][0](np.ascontiguousarray(x),buf,x.size)
        out = np.empty(x.shape,np.float32)
        if capture:
            mid = len(x)*2048*4
            debug = np.empty(3*mid + len(x)*8*292,np.uint8)
        check(self.gpu.q8_expert(rank,kind,len(x),slot["gate"].address,slot["up"].address,
                                 slot["down"].address,buf,out,debug.ctypes.data if capture else None))
        self.count[rank] += 3  # logical projections, as in the control
        if capture:
            gate, up, act = debug[:3*mid].view(np.float32).reshape(3,len(x),2048)
            return gate, up, act, debug[3*mid:].reshape(len(x),8*292), out
        return out

    def grouped_slots(self, model, layer, x, ids):
        """Return expert rows in original token/top-k order, or None for the E fallback."""
        if x.shape != (len(x),4096) or not 1 <= len(x) <= 8 or ids.shape != (len(x),8):
            raise ValueError("invalid S24 top-8 batch")
        cache = self.expert_cache
        # Keep the same ascending expert order as np.unique within each rank.
        positions = {}
        for i, expert in enumerate(ids.ravel().tolist()):
            positions.setdefault(expert, []).append(i)
        experts = sorted(positions, key=lambda e: (e % 2,e))
        n0 = sum(e % 2 == 0 for e in experts)
        n1 = len(experts) - n0
        # All distinct keys touched by this group stay MRU until the native call
        # returns. Decide fallback before touching the LRU or doing any uploads.
        if max(n0,n1) > cache.limit:
            return None
        order = np.array([i for e in experts for i in positions[e]], dtype=np.intp)
        encoded = np.empty((len(x),16*292),np.uint8)
        self.codecs["K"][0](np.ascontiguousarray(x),encoded,x.size)
        packed = encoded[order//8]
        out = np.empty((ids.size,4096),np.float32)
        jobs = (ExpertJob*len(experts))()
        with cache.lock:
            for i,e in enumerate(experts):
                slot = cache.get(model,layer,e)
                jobs[i] = ExpertJob(slot["gate"].address,slot["up"].address,
                                    slot["down"].address,len(positions[e]))
            kind = cache.layers[layer]["down"].kind
            check(self.gpu.q8_expert_groups(kind,n0,n1,len(x),jobs,packed,out))
        self.count[0] += 3*n0
        self.count[1] += 3*n1
        slots = np.empty_like(out)
        slots[order] = out
        return slots.reshape(len(x),8,4096)

    def dense_matmul(self, model, key, start, rows, x, rank):
        if self.dense_model is not model:
            raise ValueError("dense weights belong to a different model")
        t = model.tensors[key]
        ptr = self._dense[key, start, rows, rank]
        return self._matmul(ptr, t.kind, x, rank, rows, t.row_bytes, True)

    def matmul(self, raw, kind, x, rank):
        if isinstance(raw, DeviceRows):
            return self._matmul(raw.address, kind, x, rank, raw.rows, raw.pitch, True)
        return self._matmul(raw, kind, x, rank, *raw.shape, False)

    def _matmul(self, raw, kind, x, rank, rows, pitch, resident):
        if kind not in (8,12,14,16,18,22) or rank not in (0,1):
            raise ValueError("unsupported projection")
        n = x.shape[1]
        encode, _, group, size = self.codecs["0" if kind == 8 else "K"]
        if n % group or pitch != n//group*s24.GGML_INFO[kind][2]:
            raise ValueError("incorrect pitch")
        buf = np.empty((len(x), n//group*size), np.uint8)
        encode(np.ascontiguousarray(x), buf, x.size)
        y = np.empty((len(x), rows), np.float32)
        self.count[rank] += 1
        if resident:
            fn = self.gpu.q8dot_gguf if kind >= 16 else self.gpu.q8dot_dense
            check(fn(rank,kind,n,rows,len(x),pitch,raw,buf,y))
            return y
        if self.cuda or self.emulate:
            check(self.dot(rank if self.cuda else -1,kind,n,rows,len(x),pitch,
                           np.ascontiguousarray(raw),buf,y))
            return y
        if kind in (16,18,22):
            raw = np.frombuffer(untile(raw, kind, rows, n), np.uint8)
        check(self.ops.dots(kind,n,rows,len(x),np.ascontiguousarray(raw),buf,y))
        return y


class History:
    """Single sequence, bounded by the short GGML attention probe."""
    capacity = 256

    def __init__(self, layer):
        self.length = 0
        if layer in s24.DSA:
            self.kv = np.empty((self.capacity,512),np.float32)
            self.pool = np.empty((self.capacity//4,128),np.float32)
            self.keys = np.empty((0,128),np.float32)
            self.gates = np.empty((0,128),np.float32)
        else:
            self.tail = np.zeros((3,8192,3),np.float32)
            self.scan = np.zeros((64,128,128),np.float32)

    def append(self, kv, iq, keys, gates, ape, weights):
        start, end = self.length, self.length+len(kv)
        if end > self.capacity:
            raise ValueError("latent capacity exceeded")
        self.kv[start:end] = kv
        combined = np.concatenate((self.keys,keys))
        logits = np.concatenate((self.gates,gates))
        n = end//4 - start//4
        if n:
            a = softmax(logits[:4*n].reshape(n,4,128) + ape, 1)
            self.pool[start//4:end//4] = (combined[:4*n].reshape(n,4,128)*a).sum(1)
        self.keys = combined[4*n:].copy()
        self.gates = logits[4*n:].copy()
        self.length = end
        pool = self.pool[:end//4]
        scores = np.einsum("thg,th->tg",np.maximum(iq @ pool.T,0),weights/64)
        selected = [select(scores[t,:pos//4],pos) for t,pos in enumerate(range(start+1,end+1))]
        return self.kv[:end],pool,scores,selected


class Stage(DSA):
    def __init__(self, model, native, layer=3, history=None):
        super().__init__(model,native,layer=layer)
        self.history = history

    def expert(self, expert_id, x):
        if self.native.device_expert:
            return self.native.run_expert(self.m, self.layer, expert_id, x)
        return super().expert(expert_id, x)

    def expert_slots(self, x, ids):
        if self.native.group_experts:
            slots = self.native.grouped_slots(self.m,self.layer,x,ids)
            if slots is not None:
                return slots
        return super().expert_slots(x,ids)

    def index(self, kv, iq, k, gate, weights):
        if self.history is None:
            return super().index(kv,iq,k,gate,weights)
        return self.history.append(kv,iq,k,gate,self.f32("indexer_compressor_ape.weight"),weights)


    # Keep all columns in a dot product on one rank. This preserves the AVX2
    # accumulation order, even at the down and output projections.
    reduce = DSA.rows

    def normalize(self, x, name):
        y = np.empty_like(x)
        check(self.native.ops.norm(*x.shape, x, self.f32(name+"_norm.weight"), y))
        return y

    def activate(self, gate, up):
        y = np.empty_like(gate)
        check(self.native.ops.swiglu(*gate.shape, gate, up, y))
        return y

    def prepare(self, s, part):
        n = len(s)
        mix = [self.f32(f"hc_{part}_{p}.weight") for p in ("fn","base","scale")]
        x = np.empty((n,4096), np.float32)
        post = np.empty((n,4), np.float32)
        comb = np.empty((n,4,4), np.float32)
        check(self.native.ops.mix(n,s,*mix,self.f32(part+"_norm.weight"),x,post,comb))

        def merge(v):
            out = np.empty_like(s)
            check(self.native.ops.merge_hc(n,v,s,post,comb,out))
            return out
        return x, merge

    def recurrent(self, x):
        qkv = np.stack([self.rows("attn_"+p,x).T for p in "qkv"])
        h = self.history if self.history is not None else History(self.layer)
        padded = np.ascontiguousarray(np.concatenate((h.tail,qkv),axis=2))
        conv = np.stack([self.f32(f"ssm_conv1d_{p}.weight") for p in "qkv"])

        def lowrank(p):
            return self.rows(f"ssm_{p}_b", self.rows(f"ssm_{p}_a",x))

        out = np.empty((len(x),8192), np.float32)
        check(self.native.ops.recurrence(len(x),padded,conv,lowrank("f"),self.f32("ssm_dt.bias"),
                                         self.f32("ssm_a"),self.rows("ssm_beta",x),lowrank("g"),
                                         self.f32("ssm_norm.weight"),out,h.scan))
        h.tail[:] = padded[:,:,-3:]
        h.length += len(x)
        return self.rows("attn_output",out)

    def router(self, x):
        logits = np.empty((len(x),288), np.float32)
        ids = np.empty((len(x),8), np.int32)
        weights = np.empty(ids.shape, np.float32)
        check(self.native.ops.routing(len(x),x,self.f32("ffn_gate_inp.weight"),
                                      self.f32("exp_probs_b.bias"),logits,ids,weights))
        return logits, ids, weights

    def combine(self, absorbed, kv, selected, rank):
        if self.native.native_mla:
            return super().combine(absorbed, kv, selected, rank)
        q = np.ascontiguousarray(absorbed.transpose(1,0,2))
        cache = np.pad(kv, ((0,256-len(kv)),(0,0)))
        mask = np.full((len(absorbed),256), -np.inf, np.float32)
        for t, indices in enumerate(selected):
            mask[t,indices] = 0
        y = np.empty_like(q)
        check(self.native.ops.absorb(len(absorbed),q,cache,mask,y))
        return y.transpose(1,0,2)

    def step(self, s):
        if s.shape != (len(s),4,4096) or not 1 <= len(s) <= 8:
            raise ValueError("expected 1..8 S24 tokens")
        if self.history is not None and self.history.length+len(s) > History.capacity:
            raise ValueError("short probe context exceeded")
        x, merge = self.prepare(s, "attn")
        if self.layer in s24.DSA:
            attn, _ = self.attention(x)
        else:
            attn = dict(attn_out=self.recurrent(x))
        mid = merge(attn["attn_out"])
        z, merge = self.prepare(mid, "ffn")
        if self.layer < 3:
            u = self.activate(self.rows("ffn_gate",z), self.rows("ffn_up",z))
            return dict(out=merge(self.rows("ffn_down",u))), None
        moe, ids = self.moe(z)
        out = merge(moe["routed"] + moe["shared"])
        return dict(attn_norm=x,**attn,attn_post=mid,ffn_norm=z,**moe,out=out), ids


def output_head(model, native, s):
    x = sum(s[-1:,i] for i in range(4)) * np.float32(.25)
    normalized = np.empty_like(x)
    weight = np.frombuffer(model.read("output_norm.weight"),"<f4")
    check(native.ops.norm(*x.shape,x,weight,normalized))
    key = "output.weight"
    t = model.tensors[key]
    logits = np.empty(t.ne[1],np.float32)
    for start in range(0,len(logits),HEAD_CHUNK):
        part = logits[start:start+HEAD_CHUNK]
        rank = (start//HEAD_CHUNK)%2
        if native.dense_model is not None:
            part[:] = native.dense_matmul(model,key,start,len(part),normalized,rank)[0]
            continue
        raw = model.read(key,start*t.row_bytes,len(part)*t.row_bytes)
        w = np.frombuffer(raw,np.uint8).reshape(len(part),-1)
        part[:] = native.matmul(w,t.kind,normalized,rank)[0]
    return normalized,logits


def difference(x, ref):
    if x.shape != ref.shape or not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("invalid comparison")
    return dict(l2=float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-30)),
                mismatches=int(np.count_nonzero(x != ref)), elements=int(x.size))


def compare(model, native, probe, trunk=False):
    s = Stage(model,native).embedding(IDS)[:,None,:].repeat(4,axis=1)
    report = dict(backend="cuda" if native.cuda else "ggml-cpu", input_ids=IDS,
                  blocks={}, same_slots=0, total_slots=0)
    for i in range(45 if trunk else 4):
        stage = Stage(model,native,layer=i)
        got, ids = stage.step(s)
        before, s = s, got["out"]
        ref = read_dump(probe, f"l_out-{i}").reshape(s.shape)
        block = difference(s,ref)
        report["blocks"][str(i)] = block
        if ids is not None:
            target = read_dump(probe,f"ffn_moe_topk-{i}","<i4").reshape(ids.shape)
            block["same_slots"] = int((ids==target).sum())
            report["same_slots"] += block["same_slots"]
            report["total_slots"] += ids.size
        if i==3:
            report["external"] = external(probe,stage,got,ids)
            weights = read_dump(probe,"ffn_moe_weights_scaled-3").reshape(ids.shape)
            report["max_weight_error"] = float(np.abs(weights-got["weights"]).max())
            if native.cuda:
                # Paired A/B from the computed block-2 output. Keep the
                # unmodified CPU attention branch for the exact trunk test.
                native.native_mla = True
                try:
                    alt, alt_ids = stage.step(before)
                finally:
                    native.native_mla = False
                report["cuda_mla"] = external(probe,stage,alt,alt_ids)
        if block["mismatches"]:
            print(f"block {i} {block}",file=sys.stderr)
    if trunk:
        x, logits = output_head(model,native,s)
        ref = read_dump(probe,"result_output")
        report["head"] = difference(x.ravel(),read_dump(probe,"result_norm"))
        report["logits"] = difference(logits,ref)
        report["greedy"] = int(logits.argmax())
        report["reference"] = int(ref.argmax())
        report["top5"] = np.argsort(-logits)[:5].tolist()
        report["scores"] = logits[report["top5"]].tolist()
    report["calls"] = native.count
    return report


def validate(result):
    if any(b["mismatches"] for b in result["blocks"].values()):
        raise ValueError("block output differs from llama.cpp")
    if result["same_slots"] != result["total_slots"] or result["max_weight_error"] != 0:
        raise ValueError("router differs from llama.cpp")
    if "logits" in result and (result["logits"]["mismatches"] or result["head"]["mismatches"]):
        raise ValueError("output head differs from llama.cpp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--trunk",action="store_true")
    parser.add_argument("--probe",type=Path,default=Path("probe"))
    parser.add_argument("files",nargs="+")
    args = parser.parse_args()
    with s24.Model(args.files) as model:
        result = compare(model,Q8(args.cuda),args.probe,args.trunk)
        print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        validate(result)
