"""Integration regression for incremental decode.Sequence against fresh full prefills."""
import argparse
import hashlib
import json

import numpy as np

from decode import Divergence, Sequence, verify
from q8 import Q8, s24

# llama_tokenize on the S24 vocabulary, add_special=false, parse_special=false.
# Finishing a group on either the first or last incremental step exercises both tails.
PROMPTS = {"code": ("def fib(", [750, 15789, 7]),
           "text": ("The capital of France is", [785, 6722, 315, 9621, 374])}


def check_prompt(model, backend, name):
    text, prompt = PROMPTS[name]
    tokens = list(prompt)
    live = Sequence(model, backend)
    for step in range(4):
        label = f"{name} step {step} position {len(tokens)-1}"
        expected = {}

        def record(i, s, ids):
            expected[i] = (s, ids)

        # This reference has neither a History nor access to the live state.
        ref = Sequence(model, backend, persistent=False).forward(tokens, record)
        start = live.pos
        blocks, routes = [], []

        def compare(i, s, ids):
            streams, order = expected[i]
            if i >= 3:
                if ids is None or order is None:
                    raise Divergence(f"{label} missing routes at {i}")
                verify(f"{label} layer {i} ordered top-8", ids, order[start:])
                routes.append(ids[-1].copy())
            verify(f"{label} layer {i} output", s, streams[start:])
            blocks.append(i)

        logits = live.forward(tokens[start:], compare)
        if (blocks != list(range(45)) or len(routes) != 42 or
                logits.shape != (154880,) or live.pos != len(tokens)):
            raise Divergence(f"{label} incomplete forward")
        verify(f"{label} logits", logits, ref)
        greedy, expected_id = int(logits.argmax()), int(ref.argmax())
        if greedy != expected_id:
            raise Divergence(f"{label} greedy {greedy} vs {expected_id}")
        ordered = np.stack(routes)
        yield dict(prompt=text, step=step, tokens=tokens.copy(), blocks=len(blocks),
                   logit_count=logits.size, max_abs=float(np.abs(logits-ref).max()),
                   greedy=greedy, full=expected_id, ordered_routes=ordered.size,
                   logit_sha256=hashlib.sha256(logits).hexdigest(),
                   routes_sha256=hashlib.sha256(ordered).hexdigest())
        tokens.append(greedy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resident-dense", action="store_true", help="preload dense projections on both CUDA ranks")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--expert-cache-mib", type=int, default=0, help="RAM for packed experts with --resident-dense")
    cache.add_argument("--expert-vram-mib", type=int, default=0, help="native GGUF expert cache per GPU in MiB")
    parser.add_argument("--device-expert", action="store_true", help="keep routed SwiGLU and Q8_K on the expert GPU")
    parser.add_argument("--group-experts", action="store_true", help="collect device expert results once per active rank")
    parser.add_argument("--prompt", choices=PROMPTS, required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    budget = args.expert_cache_mib or args.expert_vram_mib
    if (args.device_expert or args.group_experts) and not args.expert_vram_mib:
        parser.error("device experts require --expert-vram-mib")
    if budget < 0 or (budget and not args.resident_dense):
        parser.error("expert cache requires --resident-dense and a nonnegative size")
    with s24.Model(args.files) as model:
        backend = Q8(args.cuda)
        if args.resident_dense:
            backend.load_dense(model, args.expert_cache_mib << 20, expert_vram_bytes=args.expert_vram_mib << 20,
                               device_expert=args.device_expert, group_experts=args.group_experts)
        for row in check_prompt(model, backend, args.prompt):
            print(json.dumps(row, allow_nan=False), flush=True)
