"""Q4SM-82. Exact step-2 gate for the five-token S24 sample, batch one."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from q8 import History, IDS, Q8, Stage, output_head, read_dump, s24


class Divergence(RuntimeError):
    pass


def verify(label, actual, expected):
    if actual.shape != expected.shape:
        raise Divergence(f"{label} shape {actual.shape} vs {expected.shape}")
    bad = (actual != expected) | ~np.isfinite(actual)
    if bad.any():
        i = tuple(map(int, np.argwhere(bad)[0]))
        raise Divergence(f"{label} first index {i}, got {actual[i]}, expected {expected[i]}, "
                         f"{int(bad.sum())}/{actual.size} differ")


class Sequence:
    def __init__(self, model, backend, persistent=True):
        self.model, self.backend = model, backend
        self.stages = [Stage(model,backend,i,History(i) if persistent else None)
                       for i in range(45)]
        self.pos = 0

    def forward(self, tokens, observe=None):
        if not tokens or self.pos + len(tokens) > History.capacity:
            raise ValueError("short probe context exceeded")
        s = self.stages[0].embedding(tokens)[:,None,:].repeat(4,axis=1)
        for i, stage in enumerate(self.stages):
            got, route = stage.step(s)
            s = got["out"]
            if stage.history is not None and stage.history.length != self.pos+len(tokens):
                raise RuntimeError(f"history length mismatch at {i}")
            if observe is not None:
                observe(i, s, route)
        self.pos += len(tokens)
        return output_head(self.model,self.backend,s)[1]


def parity(model, backend, probe):
    reference = {}
    def full(i,s,ids):
        if ids is not None:
            expected = read_dump(probe,f"ffn_moe_topk-{i}","<i4").reshape(ids.shape)
            verify(f"full vs llama.cpp layer {i} route",ids,expected)
        expected = read_dump(probe,f"l_out-{i}").reshape(s.shape)
        verify(f"full vs llama.cpp layer {i} output",s,expected)
        reference[i] = (s,ids)

    six = Sequence(model,backend,persistent=False).forward(IDS+[25],full)
    llama = read_dump(probe,"result_output")
    verify("full vs llama.cpp logits",six,llama)

    def check(start):
        def observe(i,s,ids):
            ref, routes = reference[i]
            sl = slice(start,start+len(s))
            if ids is not None:
                verify(f"position {start} layer {i} route",ids,routes[sl])
            verify(f"position {start} layer {i} output",s,ref[sl])
        return observe

    seq = Sequence(model,backend)
    token = int(seq.forward(IDS,check(0)).argmax())
    if token != 25:
        raise Divergence(f"step 1 expected token 25, got {token}")
    logits = seq.forward([token],check(len(IDS)))
    verify("step 2 vs full logits",logits,six)
    verify("step 2 vs llama.cpp logits",logits,llama)
    routes = np.stack([ids[-1] for s,ids in reference.values() if ids is not None])
    return dict(input_ids=IDS, first=token, step2=int(logits.argmax()), full=int(six.argmax()),
                llama=int(llama.argmax()), logit_count=int(logits.size), max_abs=0,
                routes=int(routes.size), route_mismatches=0, blocks=len(reference),
                backend="cuda+ggml" if backend.cuda else "ggml-cpu",
                logit_sha256=hashlib.sha256(logits).hexdigest(),
                routes_sha256=hashlib.sha256(routes).hexdigest(), calls=backend.count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cuda",action="store_true")
    p.add_argument("--resident-dense", action="store_true", help="preload dense projections on both CUDA ranks")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--expert-cache-mib", type=int, default=0, help="RAM for packed experts with --resident-dense")
    cache.add_argument("--expert-vram-mib", type=int, default=0, help="native GGUF expert cache per GPU in MiB")
    p.add_argument("--device-expert", action="store_true", help="keep routed SwiGLU and Q8_K on the expert GPU")
    p.add_argument("--group-experts", action="store_true", help="collect device expert results once per active rank")
    p.add_argument("--probe",type=Path,default=Path("six"))
    p.add_argument("files",nargs="+")
    args = p.parse_args()
    budget = args.expert_cache_mib or args.expert_vram_mib
    if (args.device_expert or args.group_experts) and not args.expert_vram_mib:
        p.error("device experts require --expert-vram-mib")
    if budget < 0 or (budget and not args.resident_dense):
        p.error("expert cache requires --resident-dense and a nonnegative size")
    with s24.Model(args.files) as model:
        backend = Q8(args.cuda)
        if args.resident_dense:
            backend.load_dense(model, args.expert_cache_mib << 20, expert_vram_bytes=args.expert_vram_mib << 20,
                               device_expert=args.device_expert, group_experts=args.group_experts)
        print(json.dumps(parity(model,backend,args.probe),indent=2))
