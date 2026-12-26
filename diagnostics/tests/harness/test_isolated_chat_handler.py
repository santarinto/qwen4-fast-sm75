"""Isolated tools/serve.py handler checks with fake contexts (no real ServerContext).

Follows tests/test_serve_auth.py, test_serve_health.py,
test_serve_post_framing.py and test_serve_stream.py.  Confirms the production
handler still serves the edited shell bytes at / and /index.html, keeps normal
production health without any fixture Inspector header, preserves chat auth /
Host-Origin / framing rules, and streams SSE with a fake context.
"""
from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools import serve

REPO_ROOT = Path(__file__).resolve().parents[3]
HTML = REPO_ROOT / "tools" / "chat_ui.html"


def shell_ctx(**overrides):
    values = dict(
        api_key="",
        model_id="fixture-model",
        max_seq=4096,
        track="fixture",
        backend_desc="fixture-backend",
        vision_enabled=False,
        default_reasoning_effort="high",
        worker=SimpleNamespace(default_mode="hybrid", sampling_enabled=False),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def raw_request(ctx, address, request: bytes) -> bytes:
    wire = io.BytesIO()
    handler_cls = serve.make_handler(ctx)
    handler = handler_cls.__new__(handler_cls)
    handler.client_address = (address, 12345)
    handler.rfile = io.BytesIO(request)
    handler.wfile = wire
    with patch.object(handler, "log_message"):
        handler.handle()
    return wire.getvalue()


class IsolatedChatShellHandlerTests(unittest.TestCase):
    def test_shell_served_exactly_at_root_and_index(self) -> None:
        expected = HTML.read_bytes()
        for path in ("/", "/index.html"):
            wire = raw_request(
                shell_ctx(),
                "127.0.0.1",
                f"GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n".encode(),
            )
            head, _, body = wire.partition(b"\r\n\r\n")
            self.assertIn(b"HTTP/1.1 200", head)
            self.assertIn(b"Content-Type: text/html; charset=utf-8", head)
            self.assertEqual(body, expected)
            self.assertIn(b"inspectorBtn", body)

    def test_production_health_has_no_fixture_inspector_signal(self) -> None:
        for address, headers, expect_full in (
            ("127.0.0.1", b"", True),
            ("192.0.2.34", b"", False),
        ):
            wire = raw_request(
                shell_ctx(api_key="fixture-key"),
                address,
                b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n"
                + headers
                + b"\r\n",
            )
            head, _, payload = wire.partition(b"\r\n\r\n")
            self.assertIn(b"HTTP/1.1 200", head)
            self.assertNotIn(b"x-q4sm-inspector-fixture", head.lower())
            body = json.loads(payload)
            self.assertEqual(body["status"], "ok")
            if expect_full:
                self.assertEqual(body["model"], "fixture-model")
            else:
                self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_chat_auth_loopback_remote_and_origin_policy_scoped_to_chat(self) -> None:
        for address in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            wire = raw_request(
                shell_ctx(api_key="fixture-key"),
                address,
                b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n\r\n",
            )
            self.assertIn(b"HTTP/1.1 200", wire)
            wire = raw_request(
                shell_ctx(api_key="fixture-key"),
                address,
                b"GET /v1/models HTTP/1.1\r\nHost: test\r\nOrigin: https://evil.invalid\r\n"
                b"Connection: close\r\n\r\n",
            )
            self.assertIn(b"HTTP/1.1 403", wire)
        for key in ("", "   "):
            wire = raw_request(
                shell_ctx(api_key=key),
                "192.0.2.34",
                b"GET /v1/models HTTP/1.1\r\nHost: test\r\nConnection: close\r\n"
                b"Authorization: Bearer fixture-key\r\n\r\n",
            )
            self.assertIn(b"HTTP/1.1 401", wire)
        for headers, expected in (
            (b"", b"HTTP/1.1 401"),
            (b"Authorization: Bearer wrong\r\n", b"HTTP/1.1 401"),
            (b"x-api-key: wrong\r\n", b"HTTP/1.1 401"),
            (b"Authorization: Bearer fixture-key\r\n", b"HTTP/1.1 200"),
            (b"x-api-key: fixture-key\r\n", b"HTTP/1.1 200"),
        ):
            wire = raw_request(
                shell_ctx(api_key="fixture-key"),
                "192.0.2.34",
                b"GET /v1/models HTTP/1.1\r\nHost: test\r\nConnection: close\r\n"
                + headers
                + b"\r\n",
            )
            self.assertIn(expected, wire)
        # Matching Host/Origin loopback origin remains allowed when key is configured remotely.
        wire = raw_request(
            shell_ctx(api_key="fixture-key"),
            "192.0.2.34",
            b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n"
            b"Origin: http://127.0.0.1:8080\r\nx-api-key: fixture-key\r\nConnection: close\r\n\r\n",
        )
        self.assertIn(b"HTTP/1.1 200", wire)

    def test_framing_rejected_before_read_and_post_chat_remains_unhandled_without_engine(self) -> None:
        ctx = shell_ctx(api_key="fixture-key")
        for request in (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\n{}",
            b"GET /health HTTP/1.1\r\nHost: test\r\nContent-Length: 5\r\n\r\nhello",
        ):
            wire = raw_request(ctx, "127.0.0.1", request)
            self.assertIn(b"HTTP/1.1 400", wire)
            self.assertIn(b"Connection: close", wire)
        # Rejected remote chat POST must not reach ctx.encode_chat / worker (no fake hardware here).
        wire = raw_request(
            shell_ctx(api_key="fixture-key"),
            "192.0.2.34",
            b'POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n'
            b'Content-Length: 2\r\n\r\n{}',
        )
        self.assertIn(b"HTTP/1.1 401", wire)
        wire = raw_request(ctx, "127.0.0.1", b"POST /v1/search HTTP/1.1\r\nHost: test\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
        self.assertIn(b"HTTP/1.1 400", wire)

    def test_chat_stream_handler_with_fake_ctx_preserves_reasoning_content_and_done(self) -> None:
        ids = lambda text: list(map(ord, text))
        ctx = Mock(
            stop_ids=[],
            max_seq=4096,
            id_tc_start=501,
            id_tc_end=502,
            id_think_start=601,
            id_think_end=602,
            tokenizer=SimpleNamespace(decode=lambda token_ids, **kw: "".join(map(chr, token_ids))),
        )
        stream_events = [
            ("tokens", [601, *ids("fixture reason"), 602, *ids("hello ")]),
            ("tokens", ids("world")),
            ("done", {}),
        ]
        ctx.worker.stream_tokens.return_value = stream_events
        ctx.stream_reply.return_value = stream_events
        handler = Mock(wfile=io.BytesIO())
        handler._peer_closed.return_value = False
        events = []
        handler._send_sse = lambda obj: events.append(obj) or True
        serve.make_handler(ctx)._handle_stream(
            handler, "id", 0, "model", [1], 1, 64, False, None, [], True
        )
        deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "fixture reason")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "hello world")
        self.assertTrue(any(e.get("usage") for e in events))
        self.assertTrue(any(e.get("timings") for e in events))
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
