"""Loopback smoke for the shared OpenAI handler and the native S24 CPU backend."""
import http.client
from http.server import HTTPServer
import json
import os
from pathlib import Path
import threading
import unittest

from s24_api import S24Context
from serve import make_handler
from test_engine_input import ENGINE

PROMPT = [154822, 154824, 154826, 25062, 287, 29905, 371, 25, 12035,
          154827, 13041, 154828, 154841]


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and S24")
class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shards = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        cls.ctx = S24Context(ENGINE, shards)

    def request(self, **options):
        body = dict(model=self.ctx.model_id, messages=[{"role": "user", "content": "Hi"}],
                    temperature=0, max_tokens=2, reasoning_effort="low")
        body.update(options)
        with HTTPServer(("127.0.0.1", 0), make_handler(self.ctx)) as server:
            server.timeout = 5
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            client = http.client.HTTPConnection(*server.server_address, timeout=930)
            try:
                client.request("POST", "/v1/chat/completions", json.dumps(body),
                               {"Content-Type": "application/json", "Connection": "close"})
                response = client.getresponse()
                return response.status, json.loads(response.read())
            finally:
                client.close()
                thread.join(timeout=6)

    def test_template_and_rejections(self):
        self.assertEqual(self.ctx.tokenizer.encode_user("Hi"), PROMPT)
        for option in (dict(temperature=1), dict(max_tokens=3), dict(stream=True),
                       dict(messages=[{"role": "user", "content": "two words"}])):
            code, result = self.request(**option)
            self.assertEqual(code, 400, result)

    def test_real_chat(self):
        self.assertEqual(self.ctx.tokenizer.encode_user("Hi"), PROMPT)
        code, result = self.request()
        self.assertEqual(code, 200, result)
        self.assertEqual(result["usage"], dict(prompt_tokens=13, completion_tokens=2,
                                               total_tokens=15))
        tokens = self.ctx.worker.last_tokens
        print(f"HTTP {code} greedy={tokens}", flush=True)
        self.assertEqual(tokens, [154842, 9703])
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["message"]["content"], "Hello")


if __name__ == "__main__":
    unittest.main()
