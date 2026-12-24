"""Temporary loopback backend for the shared gateway's two-rank acceptance check."""
import argparse
import hashlib
from http.server import HTTPServer
from pathlib import Path
import subprocess
import select
from contextlib import closing
import time

from s24_api import GreedyWorker, S24Context
from serve import make_handler


class PP2Worker(GreedyWorker):
    token_limit = 17
    position_limit = 144
    command_flag = "--glm-s24-pp2"

    def __init__(self, engine, shards):
        super().__init__(engine, shards)
        self.command[-1] = "--serve"
        self.proc = None

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        with proc:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def stream_tokens(self, prompt_ids, max_tokens, stop_ids, *, temperature=0, **kwargs):
        self.last_tokens = []
        if type(max_tokens) is not int or not 1 <= max_tokens <= self.token_limit or temperature != 0:
            raise ValueError(f"expected 1 to {self.token_limit} greedy tokens")
        if not 1 <= len(prompt_ids) or len(prompt_ids) + max_tokens - 1 > self.position_limit:
            raise ValueError(f"S24 requires a nonempty prompt within {self.position_limit} positions")
        csv = ",".join(str(int(i)) for i in prompt_ids)
        if self.proc is None:
            self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, bufsize=0)
        proc = self.proc
        try:
            proc.stdin.write(f"GEN {int(max_tokens)} {csv}\n".encode())
            deadline = time.monotonic() + 420
            line = bytearray()
            # Each token is at most six digits, plus one separator/newline byte.
            max_line = max_tokens * 7
            while len(line) < max_line and not line.endswith(b"\n"):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                    raise RuntimeError("S24 worker response timeout")
                part = proc.stdout.read(max_line - len(line))
                if not part:
                    break
                line.extend(part)
            fields = line.split()
            if (not line.endswith(b"\n") or len(fields) != max_tokens or
                    any(not x.isdigit() or int(x) >= 154880 for x in fields)):
                raise RuntimeError("invalid S24 token sequence")
        except Exception:
            self.close()
            raise
        for field in fields:
            token = int(field)
            self.last_tokens.append(token)
            if token in stop_ids:
                break
        yield "tokens", self.last_tokens
        yield "done", {"completion_tokens": len(self.last_tokens)}


class PP2Context(S24Context):
    worker_type = PP2Worker
    backend = "GLM S24 SM75 PP2"
    position_limit = PP2Worker.position_limit
    paragraph_input = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("shards", type=Path, nargs=3)
    parser.add_argument("--port", type=int, default=18092)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    binary = hashlib.sha256(args.engine.read_bytes()).hexdigest()
    ctx = PP2Context(args.engine, args.shards)
    identity = dict(native_revision=revision, binary_sha256=binary, backend=ctx.backend)

    class Handler(make_handler(ctx)):
        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, dict(status="ok", loaded=True, model=ctx.model_id, **identity))
            elif self.path == "/v1/models":
                self._send_json(200, dict(object="list", data=[
                    dict(id=ctx.model_id, object="model", owned_by="qwen4_fast", **identity)]))
            else:
                self._send_json(404, {"error": "unsupported route"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.close_connection = True
                self._send_json(404, {"error": "unsupported route"})
                return
            super().do_POST()

        def _send_json(self, code, payload):
            if code == 200 and payload.get("object") == "chat.completion":
                payload.pop("timings", None)
                payload.update(identity, token_ids=ctx.worker.last_tokens)
                print("completed", payload["id"], ctx.worker.last_tokens, identity, flush=True)
            self.close_connection = True
            super()._send_json(code, payload)

    with closing(ctx.worker), HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.timeout = 1
        print("ready", ctx.model_id, identity, flush=True)
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline and not Path("stop.request").exists():
            server.handle_request()


if __name__ == "__main__":
    main()
