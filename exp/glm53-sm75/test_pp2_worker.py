"""CPU protocol fixture for the persistent two-rank PP2 worker."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from pp2_gateway import PP2Context, PP2Worker
from s24_api import S24Context
from s24_chat import validate_user_text
from unittest.mock import Mock, patch


def make_fake(root):
    log = root / "fake.log"
    engine = root / "fake-engine"
    engine.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"LOG = Path({str(log)!r})\n"
        "def record(text):\n"
        "    with LOG.open('a', encoding='utf-8') as f:\n"
        "        f.write(text + '\\n')\n"
        "record(f'START {os.getpid()} ' + ' '.join(sys.argv[1:]))\n"
        "for raw in sys.stdin:\n"
        "    line = raw.rstrip('\\n')\n"
        "    record(f'REQ {os.getpid()} {line}')\n"
        "    fields = line.split()\n"
        "    max_tokens = int(fields[1])\n"
        "    prompt = fields[2] if len(fields) > 2 else ''\n"
        "    if prompt == '9991':\n"
        "        tokens = [123]\n"
        "    elif prompt == '9992':\n"
        "        tokens = [154880] * max_tokens\n"
        "    elif prompt == '9993':\n"
        "        tokens = [123456 + i for i in range(max_tokens + 1)]\n"
        "    elif prompt == '1,2,3':\n"
        "        tokens = [154842, 9703][:max_tokens]\n"
        "    elif prompt == '4,5':\n"
        "        tokens = [777] * max_tokens\n"
        "    else:\n"
        "        base = int(prompt.split(',')[0]) if prompt else 0\n"
        "        tokens = [base + i for i in range(max_tokens)]\n"
        "    print(' '.join(map(str, tokens)), flush=True)\n"
        "record(f'EOF {os.getpid()}')\n"
        "time.sleep(0.05)\n"
        "record(f'EXIT {os.getpid()}')\n",
        encoding="utf-8",
    )
    engine.chmod(0o755)
    return engine, log


class PP2WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine, self.log = make_fake(self.root)
        self.shards = []
        for i in range(1, 4):
            shard = self.root / f"S24-{i:05}-of-00003.gguf"
            shard.write_bytes(b"")
            self.shards.append(shard)

    def lines(self):
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").splitlines()

    def test_repeated_and_alternating_requests_use_one_process(self):
        worker = PP2Worker(self.engine, self.shards)
        try:
            got = list(worker.stream_tokens([1, 2, 3], 2, [], temperature=0))
            self.assertEqual(got, [("tokens", [154842, 9703]),
                                   ("done", {"completion_tokens": 2})])
            self.assertEqual(worker.last_tokens, [154842, 9703])

            got = list(worker.stream_tokens([4, 5], max_tokens=1, stop_ids=[],
                                            temperature=0))
            self.assertEqual(got, [("tokens", [777]),
                                   ("done", {"completion_tokens": 1})])
            self.assertEqual(worker.last_tokens, [777])

            got = list(worker.stream_tokens([1, 2, 3], 2, [], temperature=0))
            self.assertEqual(got, [("tokens", [154842, 9703]),
                                   ("done", {"completion_tokens": 2})])
            self.assertEqual(worker.last_tokens, [154842, 9703])
        finally:
            worker.close()
        worker.close()

        lines = self.lines()
        starts = [line for line in lines if line.startswith("START ")]
        self.assertEqual(len(starts), 1)
        _, pid_text, *argv = starts[0].split()
        pid = int(pid_text)
        self.assertEqual(argv, ["--glm-s24-pp2", *map(str, self.shards), "--serve"])
        requests = [line.split(" ", 2) for line in lines if line.startswith("REQ ")]
        self.assertEqual([int(fields[1]) for fields in requests], [pid, pid, pid])
        self.assertEqual([fields[2] for fields in requests],
                         ["GEN 2 1,2,3", "GEN 1 4,5", "GEN 2 1,2,3"])
        self.assertIn(f"EOF {pid}", lines)
        self.assertIn(f"EXIT {pid}", lines)
        if os.name == "posix":
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)

    def test_stop_ids_are_honored(self):
        worker = PP2Worker(self.engine, self.shards)
        try:
            got = list(worker.stream_tokens([1, 2, 3], 2, [154842]))
            self.assertEqual(got, [("tokens", [154842]),
                                   ("done", {"completion_tokens": 1})])
            self.assertEqual(worker.last_tokens, [154842])
        finally:
            worker.close()

    def test_invalid_responses_raise_runtime_error(self):
        for prompt, max_tokens in (([9991], 2), ([9992], 2), ([9992], 1),
                                   ([9993], 17)):
            with self.subTest(prompt=prompt, max_tokens=max_tokens):
                worker = PP2Worker(self.engine, self.shards)
                try:
                    with self.assertRaises(RuntimeError):
                        list(worker.stream_tokens(prompt, max_tokens, []))
                finally:
                    worker.close()

    def test_six_tokens_at_context_limit(self):
        worker = PP2Worker(self.engine, self.shards)
        try:
            list(worker.stream_tokens([154874] * 11, 6, []))
            self.assertEqual(worker.last_tokens, list(range(154874, 154880)))
        finally:
            worker.close()

    def test_pp2_144_position_boundaries_and_17_six_digit_ids(self):
        worker = PP2Worker(self.engine, self.shards)
        try:
            got = list(worker.stream_tokens([123456] * 128, 17, []))
            expected = list(range(123456, 123473))
            self.assertEqual(got, [("tokens", expected),
                                   ("done", {"completion_tokens": 17})])
            self.assertEqual(worker.last_tokens, expected)

            got = list(worker.stream_tokens([123456] * 144, 1, []))
            self.assertEqual(got, [("tokens", [123456]),
                                   ("done", {"completion_tokens": 1})])
            self.assertEqual(worker.last_tokens, [123456])
        finally:
            worker.close()
        requests = [line for line in self.lines() if line.startswith("REQ ")]
        self.assertEqual(len(requests), 2)
        self.assertIn(" GEN 17 ", requests[0])
        self.assertIn(" GEN 1 ", requests[1])

    def test_chat_window_and_cpu_limit(self):
        messages = [dict(role="user", content="Hi")]
        for cls, limit in ((PP2Context, 17), (S24Context, 2)):
            ctx = cls.__new__(cls)
            ctx.model_id = "glm-5.3-flash"
            ctx.tokenizer = Mock()
            ctx.tokenizer.encode_user.return_value = [25] * 13
            self.assertEqual(ctx.encode_chat(messages, [], dict(max_tokens=limit)), ([25] * 13, True))
            with self.assertRaises(ValueError):
                ctx.encode_chat(messages, [], dict(max_tokens=limit+1))

    def test_context_position_boundaries(self):
        messages = [dict(role="user", content="Hi")]
        pp2 = PP2Context.__new__(PP2Context)
        pp2.model_id = "glm-5.3-flash"
        pp2.tokenizer = Mock()
        for tokens, count, accepted in ((128, 17, True), (129, 16, True),
                                        (129, 17, False), (144, 1, True),
                                        (145, 1, False)):
            pp2.tokenizer.encode_user.return_value = [25] * tokens
            if accepted:
                self.assertEqual(pp2.encode_chat(messages, [], dict(max_tokens=count)),
                                 ([25] * tokens, True))
            else:
                with self.subTest(tokens=tokens, count=count), self.assertRaises(ValueError):
                    pp2.encode_chat(messages, [], dict(max_tokens=count))

        cpu = S24Context.__new__(S24Context)
        cpu.model_id = "glm-5.3-flash"
        cpu.tokenizer = Mock()
        for tokens, count, accepted in ((15, 2, True), (16, 2, False),
                                        (16, 1, True), (17, 1, False)):
            cpu.tokenizer.encode_user.return_value = [25] * tokens
            if accepted:
                self.assertEqual(cpu.encode_chat(messages, [], dict(max_tokens=count)),
                                 ([25] * tokens, True))
            else:
                with self.subTest(tokens=tokens, count=count), self.assertRaises(ValueError):
                    cpu.encode_chat(messages, [], dict(max_tokens=count))

    def test_paragraph_text_validation(self):
        for text in ("Hi", "Hello world",
                     "The capital of France is Paris. It is a large city!",
                     "It's well-known, isn't it?", '"Wait... what?" she asked.',
                     "(A short paragraph.)"):
            self.assertEqual(validate_user_text(text), text)
        for text in ("", "   ", "Hello\nworld", "Hello\tworld", "Hello 123",
                     "Hello @ world", "Hello <|endoftext|> world",
                     "<|user|>", "<think>Hello</think>", "[MASK]", "/nothink",
                     "Hello 😀", " Hello", "Hello "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_user_text(text)

    def test_paragraph_routing_and_cpu_smoke_unchanged(self):
        text = "Hello, world! This is a one paragraph request."
        message = [dict(role="user", content=text)]
        pp2 = PP2Context.__new__(PP2Context)
        pp2.model_id = "glm-5.3-flash"
        pp2.tokenizer = Mock()
        pp2.tokenizer.encode_user.return_value = [25] * 13
        self.assertEqual(pp2.encode_chat(message, [], dict(max_tokens=2)),
                         ([25] * 13, True))
        pp2.tokenizer.encode_user.assert_called_once_with(text, "low")

        cpu = S24Context.__new__(S24Context)
        cpu.model_id = "glm-5.3-flash"
        cpu.tokenizer = Mock()
        cpu.tokenizer.encode_user.return_value = [25] * 13
        with self.assertRaises(ValueError):
            cpu.encode_chat(message, [], dict(max_tokens=1))
        cpu.tokenizer.encode_user.assert_not_called()
        self.assertEqual(cpu.encode_chat([dict(role="user", content="Hi")], [],
                                         dict(max_tokens=2)), ([25] * 13, True))

    def test_shared_handler_budget(self):
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.side_effect = lambda _name: None
        with patch("s24_api.S24ChatTokenizer", return_value=tokenizer):
            cpu = S24Context(self.engine, self.shards)
            pp2 = PP2Context(self.engine, self.shards)
        self.assertEqual(cpu.max_seq, 33)
        self.assertEqual(pp2.max_seq, 161)
        self.assertEqual(cpu.position_limit, 16)
        self.assertEqual(pp2.position_limit, 144)

    def test_invalid_budget_rejected_before_launch(self):
        worker = PP2Worker(self.engine, self.shards)
        try:
            for n, count in ((3, 0), (3, True), (3, 2.0), (3, 18),
                             (128, 18), (129, 17), (145, 1), (0, 1)):
                with self.subTest(n=n, count=count), self.assertRaises(ValueError):
                    list(worker.stream_tokens([1] * n, count, []))
            self.assertEqual(worker.last_tokens, [])
        finally:
            worker.close()
        self.assertEqual([line for line in self.lines() if line.startswith("REQ ")], [])


if __name__ == "__main__":
    unittest.main()
