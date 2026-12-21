"""GPU regression on real S24 slots. Run explicitly under gpu-lock with the three shards."""
import sys

import numpy as np

from q8 import Q8, Stage, s24


def compare(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: incompatible buffers")
    if actual.dtype == np.float32:
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            bad = ~(np.isfinite(actual) & np.isfinite(expected))
            at = tuple(int(i) for i in np.argwhere(bad)[0])
            raise AssertionError(f"non-finite {name}{at}: E={expected[at]!r} D={actual[at]!r}")
        dtype = np.uint32
    else:
        dtype = np.uint8
    diff = actual.view(dtype) != expected.view(dtype)
    if diff.any():
        at = tuple(int(i) for i in np.argwhere(diff)[0])
        raise AssertionError(f"first divergence {name}{at}: E={expected[at]!r} D={actual[at]!r}, "
                             f"{diff.sum()} mismatches")


def regression(model):
    b = Q8(True)
    b.load_dense(model, expert_vram_bytes=8<<20, device_expert=True)
    rng = np.random.default_rng(88)
    for layer, expert in ((3,0), (7,1)):
        stage = Stage(model,b,layer)
        parts = b.expert_cache.layers[layer]
        slot = b.expert_cache.get(model,layer,expert)

        def project(part, x):
            return b.matmul(slot[part],parts[part].kind,x,expert % 2)

        for n in (1,8):
            x = rng.standard_normal((n,4096), dtype=np.float32)
            if n > 1:
                x[0] = 0
                x[-1] *= 100
            gate, up = project("gate",x), project("up",x)
            act = stage.activate(gate,up)
            # GGML skips bsums on a zero block. Start with the mathematical sums.
            q = np.zeros((n,8*292),np.uint8)
            b.codecs["K"][0](act,q,act.size)
            out = project("down",act)
            label = f"layer={layer} expert={expert} rows={n}"
            actual = b.run_expert(model,layer,expert,x,capture=True)
            for name, got, want in zip(("gate","up","SwiGLU","Q8_K","down"),actual,(gate,up,act,q,out)):
                compare(f"{label} {name}",got,want)
            compare(f"{label} final",stage.expert(expert,x),out)
            print(label,"gate up SwiGLU Q8_K down exact",flush=True)


if __name__ == "__main__":
    with s24.Model(sys.argv[1:]) as weights:
        regression(weights)
