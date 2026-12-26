"""Two-token CPU backend for the shared OpenAI handler's local S24 smoke."""
from pathlib import Path
import subprocess
import sys

from s24_chat import S24ChatTokenizer
from serve import ServerContext


class GreedyWorker:
    sampling_enabled = False
    token_limit = 2
    command_flag = "--glm-s24-greedy"

    def __init__(self, engine, shards):
        self.command = [str(Path(engine).resolve()), self.command_flag, *shards, "--ids"]
        self.last_tokens = []

    def stream_tokens(self, prompt_ids, max_tokens, stop_ids, *, temperature=0, **kwargs):
        if max_tokens not in (1, 2) or temperature != 0:
            raise ValueError("S24 smoke requires one or two greedy tokens")
        self.last_tokens = []
        command = [*self.command, ",".join(map(str, prompt_ids))]
        if max_tokens == 2:
            command.extend(["--tokens", "2"])
        run = subprocess.run(command,
                             capture_output=True, timeout=900, check=True)
        if run.stderr:
            print(run.stderr.decode(errors="replace"), file=sys.stderr, flush=True)
        tokens = [int(x) for x in run.stdout.split()]
        if len(tokens) != max_tokens or not all(0 <= x < 154880 for x in tokens):
            raise RuntimeError("invalid S24 token sequence")
        for token in tokens:
            self.last_tokens.append(token)
            if token in stop_ids:
                break
        yield "tokens", self.last_tokens
        yield "done", {"completion_tokens": len(self.last_tokens)}


class S24Context(ServerContext):
    worker_type = GreedyWorker
    backend = "S24 CPU greedy"
    position_limit = 16
    paragraph_input = False

    def __init__(self, engine, shards):
        if len(shards) != 3:
            raise ValueError("three ordered S24 shards required")
        tokenizer = S24ChatTokenizer(shards[0])
        # The shared handler reserves 16 positions outside the prompt and response.
        super().__init__(self.worker_type(engine, shards), tokenizer, "glm-5.3-flash",
                         "low", 1, self.backend, max_seq=self.position_limit + 16 + 1,
                         thinking_loop_note="")
        self.stop_ids = [tokenizer.convert_tokens_to_ids(name)
                         for name in ("<|endoftext|>", "<|user|>", "<|observation|>")]

    def encode_chat(self, messages, tools, body):
        if len(messages) != 1 or messages[0].get("role") != "user" or tools:
            raise ValueError("S24 smoke supports one user message without tools")
        if body.get("stream") or body.get("model", self.model_id) != self.model_id:
            raise ValueError("expected nonstreaming GLM-5.3-Flash request")
        if set(body) - {"messages", "model", "temperature", "max_tokens", "reasoning_effort", "stream"}:
            raise ValueError("unsupported S24 smoke option")
        count = body.get("max_tokens", 1)
        if (type(count) is not int or not 1 <= count <= self.worker_type.token_limit
                or body.get("temperature", 0) != 0):
            raise ValueError(f"expected 1 to {self.worker_type.token_limit} greedy tokens")
        content = messages[0]["content"]
        if not self.paragraph_input and (
            not isinstance(content, str) or not content or len(content) > 32
            or not content.isascii() or not content.isalpha()
        ):
            raise ValueError("encode_user expects a single ASCII alphabetic word")
        ids = self.tokenizer.encode_user(content, body.get("reasoning_effort", "low"))
        if len(ids) + count - 1 > self.position_limit:
            raise ValueError(f"S24 prompt exceeds {self.position_limit} positions")
        return ids, True
