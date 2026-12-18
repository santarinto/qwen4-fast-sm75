import json
import unittest
from unittest.mock import Mock

from tools.serve import anthropic_to_openai, make_handler


BODY = {
    "model": "m", "max_tokens": 16,
    "system": [{"type": "text", "text": "sys"}],
    "tools": [{"name": "demo", "description": "d",
               "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}}],
    "thinking": {"type": "enabled", "budget_tokens": 512},
    "messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "toolu_1", "name": "demo", "input": {"x": "y"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1",
             "content": [{"type": "text", "text": "result-text"}]},
            {"type": "text", "text": "thanks"},
        ]},
    ],
}


class AnthropicConversionTests(unittest.TestCase):
    def test_tools_tool_use_tool_result_and_reasoning(self):
        msgs, tools, fake = anthropic_to_openai(BODY)
        self.assertEqual(msgs[0], {"role": "system", "content": "sys"})
        assistant = [m for m in msgs if m["role"] == "assistant"][0]
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "demo")
        self.assertEqual(json.loads(assistant["tool_calls"][0]["function"]["arguments"]), {"x": "y"})
        tool_msg = [m for m in msgs if m["role"] == "tool"][0]
        self.assertEqual(tool_msg, {"role": "tool", "tool_call_id": "toolu_1", "content": "result-text"})
        self.assertEqual(tools[0]["function"]["parameters"]["properties"], {"x": {"type": "string"}})
        self.assertEqual(fake["reasoning_effort"], "high")
        self.assertEqual(fake["thinking"], {"type": "enabled", "budget_tokens": 512})

    def test_disabled_thinking(self):
        _, _, fake = anthropic_to_openai({**BODY, "thinking": {"type": "disabled"}})
        self.assertEqual(fake["reasoning_effort"], "off")


class CountTokensParityTests(unittest.TestCase):
    def capture_encode_args(self, handler_fn):
        ctx = Mock(max_seq=4096, model_id="m")
        ctx.encode_chat.return_value = ([1, 2, 3], False)
        ctx.extract_sampling.return_value = (0, 1, 1, 0)
        ctx.extract_thinking_budget.return_value = None
        ctx.extract_mode.return_value = None
        ctx.stream_reply.return_value = iter([("done", {})])
        handler = make_handler(ctx)()
        # Bypass socket writing; handlers are invoked unbound with this mock self below.
        handler._send_json = Mock()
        return ctx, handler

    def test_count_tokens_uses_same_conversion_as_messages(self):
        seen = {}

        def fake_encode(msgs, tools, body):
            seen["msgs"] = msgs; seen["tools"] = tools; seen["body"] = body
            return ([1, 2, 3], False)

        # count_tokens path
        ctx = Mock(max_seq=4096, model_id="m")
        ctx.encode_chat.side_effect = fake_encode
        handler = Mock()
        handler._send_json = Mock()
        make_handler(ctx)._handle_anthropic_count_tokens(handler, BODY)
        count_args = (seen["msgs"], seen["tools"], seen["body"])
        self.assertEqual(handler._send_json.call_args.args[1], {"input_tokens": 3})

        # messages path (sync) must encode identically
        seen.clear()
        ctx2 = Mock(max_seq=4096, model_id="m")
        ctx2.encode_chat.side_effect = fake_encode
        ctx2.extract_sampling.return_value = (0, 1, 1, 0)
        ctx2.extract_thinking_budget.return_value = None
        ctx2.extract_mode.return_value = None

        def gen(*a, **kw):
            yield ("done", {"completion_tokens": 0})
        ctx2.stream_reply.side_effect = gen
        handler2 = Mock()
        handler2._send_json = Mock()
        make_handler(ctx2)._handle_anthropic_messages(handler2, BODY)
        self.assertEqual((seen["msgs"], seen["tools"], seen["body"]), count_args)


if __name__ == "__main__":
    unittest.main()
