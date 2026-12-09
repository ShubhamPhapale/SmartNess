"""
tests/test_ai.py: LAYER 1. Codecs, streaming, retries, the wire log.
Offline: urllib.request.urlopen is patched with canned wire JSON.
"""

from __future__ import annotations

import json
import unittest
import urllib.error
from unittest import mock

from smartness.ai import PROVIDERS, AnthropicProvider, GeminiProvider, OpenAICompatProvider, register_provider
from smartness.ai.anthropic import encode_messages as anthropic_messages
from smartness.ai.gemini import to_upper_schema
from smartness.ai.openai_compat import ThinkSplitter, encode_messages, split_think
from smartness.ai.provider import Provider, ProviderError
from smartness.ai.transcript import function_response_part
from smartness.core import ContextManager

from .helpers import USER_X, http_error, json_response, patch_urlopen, sse

TRANSCRIPT = [
    {"role": "user", "parts": [{"text": "read a and b"}]},
    {"role": "model", "parts": [{"text": "reading"},
                                {"functionCall": {"name": "read", "args": {"path": "a"}}},
                                {"functionCall": {"name": "read", "args": {"path": "b"}}}]},
    {"role": "user", "parts": [
        {"functionResponse": {"name": "read", "response": {"result": "A"}}},
        {"functionResponse": {"name": "read", "response": {"result": "B"}}}]},
    {"role": "model", "parts": [{"text": "done"}]},
]
SCHEMA = [{"name": "read", "description": "d", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
CFG = {"temperature": 0.2, "max_tokens": 10, "thinking_level": None, "include_thoughts": False}


class TestGeminiDecode(unittest.TestCase):
    def test_text_and_calls(self):
        r = GeminiProvider.decode({"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "I'll read it. "},
            {"functionCall": {"name": "read", "args": {"path": "a.txt"}}}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}})
        self.assertEqual(r["text"], "I'll read it. ")
        self.assertEqual(r["calls"], [{"name": "read", "args": {"path": "a.txt"}}])
        self.assertEqual((r["usage"]["input_tokens"], r["usage"]["output_tokens"]), (10, 5))

    def test_empty(self):
        r = GeminiProvider.decode({"candidates": [{"content": {"parts": []}}]})
        self.assertEqual((r["text"], r["calls"]), ("", []))

    def test_signatures_round_trip_verbatim(self):
        parts = [{"text": "hi", "thoughtSignature": "sig123"},
                 {"functionCall": {"name": "read", "args": {"path": "a"}}, "thoughtSignature": "sig456"}]
        r = GeminiProvider.decode({"candidates": [{"content": {"parts": parts}}]})
        self.assertEqual(r["calls"][0]["thoughtSignature"], "sig456")   # read from the PART
        c = ContextManager()
        c.add_model(r["text"], r["calls"], model_parts=r["model_parts"])
        self.assertEqual(c.contents[0]["parts"], parts)

    def test_legacy_signature_inside_call_still_read(self):
        r = GeminiProvider.decode({"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "r", "args": {}, "thoughtSignature": "IN"}}]}}]})
        self.assertEqual(r["calls"][0]["thoughtSignature"], "IN")

    def test_hand_built_call_keeps_signature_on_the_part(self):
        c = ContextManager()
        c.add_model("", [{"name": "read", "args": {}, "thoughtSignature": "S"}])
        self.assertEqual(c.contents[0]["parts"][0]["thoughtSignature"], "S")

    def test_thought_parts_never_become_the_answer(self):
        parts = [{"text": "reasoning", "thought": True, "thoughtSignature": "SIG"}, {"text": "408"}]
        r = GeminiProvider.decode({"candidates": [{"content": {"parts": parts}}]})
        self.assertEqual((r["text"], r["thoughts"]), ("408", "reasoning"))
        self.assertEqual(r["model_parts"], parts)


class TestGeminiWire(unittest.TestCase):
    def test_encode_uppercases_schema_and_strips_foreign_extra(self):
        url, body = GeminiProvider(api_key="k").encode(
            [{"role": "model", "parts": [{"text": "t", "extra": {"anthropic": {}}}]}],
            "SYS", SCHEMA, CFG, False)
        params = body["tools"][0]["functionDeclarations"][0]["parameters"]
        self.assertEqual((params["type"], params["properties"]["path"]["type"]), ("OBJECT", "STRING"))
        self.assertEqual(body["contents"][0]["parts"], [{"text": "t"}])
        self.assertEqual(SCHEMA[0]["parameters"]["type"], "object")   # canonical untouched
        self.assertTrue(url.endswith("/models/gemini-3.1-flash-lite:generateContent"))
        self.assertEqual(to_upper_schema({"type": "array", "items": {"type": "string"}}),
                         {"type": "ARRAY", "items": {"type": "STRING"}})

    def test_key_in_header_never_in_url(self):
        seen = {}

        def capture(req, timeout=None):
            seen["url"], seen["headers"] = req.full_url, dict(req.header_items())
            return json_response({"candidates": []})
        with patch_urlopen(side_effect=capture):
            GeminiProvider(api_key="SECRETKEY").generate(USER_X)
        self.assertNotIn("SECRETKEY", seen["url"])
        self.assertEqual(seen["headers"].get("X-goog-api-key"), "SECRETKEY")

    def test_wire_log_records_exact_json_and_caps(self):
        canned = {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}
        client = GeminiProvider(api_key="k")
        with patch_urlopen(side_effect=lambda *a, **k: json_response(canned)):
            for i in range(3):
                client.generate([{"role": "user", "parts": [{"text": f"m{i}"}]}], system_text="SYS")
            self.assertEqual(client.last_request["system_instruction"], {"parts": [{"text": "SYS"}]})
            self.assertEqual(client.last_response, canned)
            self.assertIs(client.last_request, client.log[-1][0])
            client.log_max = 2
            client.generate([{"role": "user", "parts": [{"text": "m3"}]}])
        self.assertEqual([e[0]["contents"][0]["parts"][0]["text"] for e in client.log], ["m2", "m3"])
        self.assertEqual(client.log[-1][2]["provider"], "gemini")   # neutral summary for /log

    def test_logged_request_is_a_snapshot(self):
        """The loop keeps appending to the live list; the log must not change."""
        contents = [{"role": "user", "parts": [{"text": "a"}]}]
        client = GeminiProvider(api_key="k")
        with patch_urlopen(return_value=json_response({"candidates": []})):
            client.generate(contents)
        contents.append({"role": "model", "parts": [{"text": "later"}]})
        self.assertEqual(len(client.last_request["contents"]), 1)


class TestGeminiStream(unittest.TestCase):
    def _stream(self, chunks, **kw):
        with patch_urlopen(return_value=sse(chunks)):
            return GeminiProvider(api_key="k").generate(USER_X, stream=True, **kw)

    def test_assembles_text_calls_signatures_usage(self):
        deltas = []
        r = self._stream([
            {"candidates": [{"content": {"parts": [{"text": "I'll read ", "thoughtSignature": "SIG"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "it now."}]}}]},
            {"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "read", "args": {"path": "a"}}, "thoughtSignature": "S2"}]}}]},
            {"candidates": [{"finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}}],
            on_text=deltas.append)
        self.assertEqual(deltas, ["I'll read ", "it now."])
        self.assertEqual(r["text"], "I'll read it now.")
        self.assertEqual(r["calls"], [{"name": "read", "args": {"path": "a"}, "thoughtSignature": "S2"}])
        self.assertEqual(r["model_parts"][0]["thoughtSignature"], "SIG")
        self.assertEqual((r["usage"]["input_tokens"], r["finish"]), (9, "STOP"))

    def test_stream_equals_blocking(self):
        raw = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "hello"}]}}],
               "usageMetadata": {"promptTokenCount": 3}}
        with patch_urlopen(return_value=json_response(raw)):
            a = GeminiProvider(api_key="k").generate(USER_X)
        b = self._stream([{"candidates": [{"content": {"parts": [{"text": "hel"}]}}]},
                          {"candidates": [{"content": {"parts": [{"text": "lo"}]}}]},
                          {"candidates": [{"finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3}}])
        for k in ("text", "calls", "usage", "finish"):
            self.assertEqual(a[k], b[k], k)

    def test_every_signature_survives(self):
        r = self._stream([{"candidates": [{"content": {"parts": [{"text": "a", "thoughtSignature": "SA"}]}}]},
                          {"candidates": [{"content": {"parts": [{"text": "b"}]}}]},
                          {"candidates": [{"content": {"parts": [{"text": "c", "thoughtSignature": "SB"}]}}]}])
        self.assertEqual([p["thoughtSignature"] for p in r["model_parts"] if "thoughtSignature" in p],
                         ["SA", "SB"])

    def test_thought_deltas_go_to_on_thought_only(self):
        texts, thoughts = [], []
        r = self._stream([
            {"candidates": [{"content": {"parts": [{"text": "hmm ", "thought": True}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "think", "thought": True, "thoughtSignature": "T"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "408"}]}}]}],
            on_text=texts.append, on_thought=thoughts.append)
        self.assertEqual((thoughts, texts), (["hmm ", "think"], ["408"]))
        self.assertEqual(r["model_parts"], [{"text": "hmm ", "thought": True},
                                            {"text": "think", "thought": True, "thoughtSignature": "T"},
                                            {"text": "408"}])

    def test_error_chunk_raises_instead_of_empty_reply(self):
        with self.assertRaises(ProviderError) as ctx:
            self._stream([{"error": {"message": "model overloaded"}}])
        self.assertIn("model overloaded", str(ctx.exception))

    def test_include_thoughts_off_by_default(self):
        with patch_urlopen(return_value=json_response({"candidates": []})):
            client = GeminiProvider(api_key="k")
            client.generate(USER_X)
        self.assertIsNone(client.last_request["generationConfig"].get("thinkingConfig", {})
                          .get("includeThoughts"))


class TestRetries(unittest.TestCase):
    """The retry RULES are the lesson (ai/provider.py:_post)."""

    def test_429_retried_after_the_documented_delay(self):
        seq = [http_error(429, b'{"error": {"message": "quota", "retryDelay": "0s"}}'),
               json_response({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})]

        def next_response(*a, **k):
            item = seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        with patch_urlopen(side_effect=next_response):
            r = GeminiProvider(api_key="k").generate(USER_X)
        self.assertEqual(r["text"], "ok")

    def test_exhausted_retries_report_the_last_body(self):
        body = b'{"error": {"message": "quota exhausted", "retryDelay": "0s"}}'

        def always_429(*a, **k):
            raise http_error(429, body)
        with patch_urlopen(side_effect=always_429):
            with self.assertRaises(ProviderError) as ctx:
                GeminiProvider(api_key="k").generate(USER_X)
        self.assertIn("quota exhausted", str(ctx.exception))   # body read ONCE, not lost
        self.assertEqual(ctx.exception.status, 429)

    def test_a_wait_too_long_to_sit_through_fails_at_once(self):
        """A daily quota says "retry in 1h20m": waiting 30 s twice only
        delays the same error (that was a minute of a stuck spinner)."""
        body = json.dumps({"error": {"code": 429, "message": "You exceeded your quota.\n* limit: 500",
                                     "details": [{"retryDelay": "4821s"}]}}).encode()
        calls, sleeps = {"n": 0}, []

        def daily_quota(*a, **k):
            calls["n"] += 1
            raise http_error(429, body)
        with patch_urlopen(side_effect=daily_quota), mock.patch("time.sleep", side_effect=sleeps.append):
            with self.assertRaises(ProviderError) as ctx:
                GeminiProvider(api_key="k").generate(USER_X)
        self.assertEqual((calls["n"], sleeps), (1, []))
        self.assertEqual(str(ctx.exception),
                         "HTTP 429 from gemini: You exceeded your quota. * limit: 500")

    def test_4xx_not_retried_and_body_surfaced(self):
        calls = {"n": 0}

        def bad(*a, **k):
            calls["n"] += 1
            raise http_error(400, b'{"error": {"message": "bad schema"}}')
        with patch_urlopen(side_effect=bad):
            with self.assertRaises(ProviderError) as ctx:
                GeminiProvider(api_key="k").generate(USER_X)
        self.assertIn("bad schema", str(ctx.exception))
        self.assertEqual(calls["n"], 1)

    def test_5xx_honors_retry_after(self):
        seq = [http_error(503, b"busy", {"Retry-After": "7"}),
               json_response({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})]

        def next_response(*a, **k):
            item = seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        sleeps = []
        with patch_urlopen(side_effect=next_response), mock.patch("time.sleep", side_effect=sleeps.append):
            self.assertEqual(GeminiProvider(api_key="k").generate(USER_X)["text"], "ok")
        self.assertEqual(sleeps, [7.0])

    def test_connection_errors_are_wrapped(self):
        calls = {"n": 0}

        def down(*a, **k):
            calls["n"] += 1
            raise urllib.error.URLError("timed out")
        client = OpenAICompatProvider(model="m", base_url="http://localhost:9/v1")
        client.retry_base_delay = 0
        with patch_urlopen(side_effect=down):
            with self.assertRaises(ProviderError) as ctx:
                client.generate(USER_X)
        self.assertEqual(calls["n"], 3)                    # 1 + max_retries
        self.assertIn("is the server at", str(ctx.exception))   # a hint, not a stack trace

    def test_401_refreshes_auth_once(self):
        class Refreshing(GeminiProvider):
            refreshed = 0

            def refresh_auth(self):
                self.refreshed += 1
                return True
        seq = [http_error(401, b"expired"), json_response({"candidates": []})]

        def next_response(*a, **k):
            item = seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        client = Refreshing(api_key="k")
        with patch_urlopen(side_effect=next_response):
            client.generate(USER_X)
        self.assertEqual(client.refreshed, 1)


class TestOpenAICompat(unittest.TestCase):
    def test_encode_pairs_by_synthesized_ids(self):
        msgs = encode_messages(TRANSCRIPT, "SYS")
        self.assertEqual([m["role"] for m in msgs],
                         ["system", "user", "assistant", "tool", "tool", "assistant"])
        ids = [tc["id"] for tc in msgs[2]["tool_calls"]]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual([msgs[3]["tool_call_id"], msgs[4]["tool_call_id"]], ids)
        self.assertEqual(json.loads(msgs[2]["tool_calls"][1]["function"]["arguments"]), {"path": "b"})

    def test_encode_keeps_provider_ids(self):
        msgs = encode_messages([
            {"role": "model", "parts": [{"functionCall": {"id": "call_X", "name": "r", "args": {}}}]},
            {"role": "user", "parts": [{"functionResponse": {"id": "call_X", "name": "r",
                                                             "response": {"result": "ok"}}}]}])
        self.assertEqual((msgs[0]["tool_calls"][0]["id"], msgs[1]["tool_call_id"]), ("call_X", "call_X"))

    def test_decode_calls_usage_reasoning_and_invalid_args(self):
        r = OpenAICompatProvider.decode({"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "<think>plan it</think>\n\nOK", "reasoning_content": "deep ",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}},
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"path": '}}]}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                      "completion_tokens_details": {"reasoning_tokens": 3}}})
        self.assertEqual((r["text"], r["thoughts"]), ("OK", "deep plan it"))
        self.assertEqual(r["calls"][0], {"name": "read", "id": "c1", "args": {"path": "a"}})
        self.assertIn("args_error", r["calls"][1])
        self.assertEqual((r["usage"]["input_tokens"], r["usage"]["thought_tokens"]), (11, 3))
        self.assertFalse(any(p.get("thought") for p in r["model_parts"]))   # reasoning not stored

    def test_vendor_extra_content_round_trips(self):
        """Gemini behind the OpenAI API returns signatures in extra_content and
        400s on the next turn without them. Found live; pinned here."""
        ec = {"google": {"thought_signature": "SIG"}}
        tc = {"id": "c1", "type": "function", "extra_content": ec,
              "function": {"name": "read", "arguments": "{}"}}
        blocking = OpenAICompatProvider.decode({"choices": [{"message": {"tool_calls": [tc]}}]})
        with patch_urlopen(return_value=sse([{"choices": [{"delta": {"tool_calls": [dict(tc, index=0)]}}]},
                                             "[DONE]"])):
            streamed = OpenAICompatProvider(model="m", base_url="http://x").generate(USER_X, stream=True)
        for r in (blocking, streamed):
            self.assertEqual(r["model_parts"][0]["extra"], {"openai": {"extra_content": ec}})
            msgs = encode_messages([{"role": "model", "parts": r["model_parts"]}])
            self.assertEqual(msgs[0]["tool_calls"][0]["extra_content"], ec)

    def test_notice_when_a_tool_call_arrives_as_plain_text(self):
        r = OpenAICompatProvider.decode({"choices": [{"message": {
            "content": '<tool_call>{"name": "read", "arguments": {}}</tool_call>'}}]})
        self.assertIn("tool-call parser", r["notice"])

    def test_think_splitter_handles_tags_split_across_chunks(self):
        sp, out = ThinkSplitter(), []
        for chunk in ["Hi <th", "ink>secr", "et</thi", "nk> there"]:
            out += sp.feed(chunk)
        out += sp.flush()
        self.assertEqual("".join(t for k, t in out if k == "text"), "Hi  there")
        self.assertEqual("".join(t for k, t in out if k == "thought"), "secret")
        self.assertEqual(split_think("reasoning only</think>\nanswer"), ("answer", "reasoning only"))

    def test_stream_equals_blocking_with_fragmented_args(self):
        chunks = [
            {"choices": [{"delta": {"content": "<thi"}}]},
            {"choices": [{"delta": {"content": "nk>hmm</think>Rea"}}]},
            {"choices": [{"delta": {"content": "ding."}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c9", "type": "function",
                                                    "function": {"name": "read", "arguments": '{"pa'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'th": '}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a"}'}}]},
                          "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            "[DONE]"]
        texts, thoughts = [], []
        client = OpenAICompatProvider(model="m", base_url="http://local/v1")
        with patch_urlopen(return_value=sse(chunks)):
            r = client.generate(USER_X, stream=True, on_text=texts.append, on_thought=thoughts.append)
        self.assertEqual(("".join(texts), "".join(thoughts)), ("Reading.", "hmm"))
        self.assertEqual(r["calls"], [{"name": "read", "id": "c9", "args": {"path": "a"}}])
        self.assertEqual((r["usage"]["input_tokens"], r["finish"]), (5, "tool_calls"))
        self.assertEqual(client.last_request["messages"][0], {"role": "user", "content": "x"})

    def test_reasoning_effort_only_when_the_session_enables_thinking(self):
        cfg = dict(CFG, thinking_level="high")
        _, off = OpenAICompatProvider(model="m").encode([], "", [], cfg, False)
        self.assertNotIn("reasoning_effort", off)
        _, on = OpenAICompatProvider(model="m", thinking_level="low").encode([], "", [], cfg, False)
        self.assertEqual(on["reasoning_effort"], "high")


class TestAnthropic(unittest.TestCase):
    def test_encode_blocks_merge_roles_and_keep_signed_thinking(self):
        msgs = anthropic_messages([
            {"role": "user", "parts": [{"text": "q"}]},
            {"role": "user", "parts": [{"text": "more"}]},
            {"role": "model", "parts": [
                {"text": "th", "thought": True, "extra": {"anthropic": {"signature": "SIG"}}},
                {"text": "gemini thought", "thought": True},       # not Anthropic's: dropped
                {"functionCall": {"name": "read", "args": {"path": "a"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read", "response": {"result": "A"}}}]}])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"][0], {"type": "thinking", "thinking": "th", "signature": "SIG"})
        self.assertEqual(msgs[2]["content"][0]["tool_use_id"], msgs[1]["content"][1]["id"])
        _, body = AnthropicProvider(model="m", api_key="k", thinking_level="high").encode(
            [], "S", SCHEMA, dict(CFG, max_tokens=8192, thinking_level="high"), False)
        self.assertEqual(body["thinking"]["budget_tokens"], 7168)   # below max_tokens
        self.assertNotIn("temperature", body)
        self.assertEqual(body["tools"][0]["input_schema"]["type"], "object")

    def test_no_temperature_is_sent_unless_one_is_set(self):
        from smartness.ai import OpenAICompatProvider
        unset = dict(CFG, temperature=None)
        for p in (GeminiProvider("m", "k"), OpenAICompatProvider("m", "k", "http://x/v1"),
                  AnthropicProvider("m", "k")):
            _, body = p.encode([], "S", [], unset, False)
            self.assertNotIn("temperature", json.dumps(body), p.name)    # the model's default
            _, body = p.encode([], "S", [], dict(CFG, temperature=0.6), False)
            self.assertIn('"temperature": 0.6', json.dumps(body), p.name)

    def test_stream_equals_blocking(self):
        blocking = {"content": [{"type": "thinking", "thinking": "plan", "signature": "S1"},
                                {"type": "text", "text": "Reading."},
                                {"type": "tool_use", "id": "tu1", "name": "read", "input": {"path": "a"}}],
                    "stop_reason": "tool_use", "usage": {"input_tokens": 4, "output_tokens": 6}}

        def delta(i, d):
            return ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})

        def start(i, block):
            return ("content_block_start", {"type": "content_block_start", "index": i, "content_block": block})
        events = [
            ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 4}}}),
            start(0, {"type": "thinking", "thinking": ""}),
            delta(0, {"type": "thinking_delta", "thinking": "plan"}),
            delta(0, {"type": "signature_delta", "signature": "S1"}),
            start(1, {"type": "text", "text": ""}),
            delta(1, {"type": "text_delta", "text": "Read"}),
            delta(1, {"type": "text_delta", "text": "ing."}),
            start(2, {"type": "tool_use", "id": "tu1", "name": "read"}),
            delta(2, {"type": "input_json_delta", "partial_json": '{"path":'}),
            delta(2, {"type": "input_json_delta", "partial_json": ' "a"}'}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                               "usage": {"output_tokens": 6}}),
            ("message_stop", {"type": "message_stop"})]
        a = AnthropicProvider.decode(blocking)
        with patch_urlopen(return_value=sse(events)):
            b = AnthropicProvider(model="m", api_key="k").generate(USER_X, stream=True)
        for k in ("text", "thoughts", "calls", "finish", "usage", "model_parts"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(a["model_parts"][0]["extra"], {"anthropic": {"signature": "S1"}})


    def test_prompt_cache_marks_system_and_newest_message_only(self):
        history = [{"role": "user", "parts": [{"text": "hi"}]},
                   {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}, "id": "toolu_1"}}]},
                   {"role": "user", "parts": [{"functionResponse": {"name": "f", "id": "toolu_1",
                                                                     "response": {"result": "r"}}}]}]
        _, body = AnthropicProvider(model="m", api_key="k").encode(
            history, "SYS", [], {"max_tokens": 4096, "thinking_level": None, "temperature": 1}, False)
        self.assertEqual(body["system"], [{"type": "text", "text": "SYS",
                                           "cache_control": {"type": "ephemeral"}}])
        marks = [b for m in body["messages"] for b in m["content"] if "cache_control" in b]
        self.assertEqual(len(marks), 1)
        self.assertIs(body["messages"][-1]["content"][-1], marks[0])


class TestDecisions(unittest.TestCase):
    """A decision model: closed questions in, probabilities out, no text."""

    def test_the_wire_format(self):
        from smartness.ai import GeminiDecisions
        sent = {}

        def capture(req, timeout=None):
            sent.update(url=req.full_url, body=json.loads(req.data), key=req.get_header("X-goog-api-key"))
            return json_response({"answers": {"risky": {"type": "noul", "noul": 0.97, "confidence": 0.97}},
                                  "usage": {"total_input_tokens": 50, "total_output_tokens": 0}})
        with patch_urlopen(side_effect=capture):
            got = GeminiDecisions("k").decide("case text", {"risky": "Is it risky?"})
        self.assertEqual(got, {"risky": 0.97})
        self.assertEqual(sent["url"], "https://generativelanguage.googleapis.com/v1beta/decisions")
        self.assertEqual(sent["body"], {"model": "gemini-decision-1", "input": "case text",
                                        "questions": {"risky": {"type": "noul",
                                                                "instructions": "Is it risky?"}}})
        self.assertEqual(sent["key"], "k")                      # in a header, never the URL

    def test_errors_and_missing_answers_raise(self):
        from smartness.ai import GeminiDecisions
        with patch_urlopen(side_effect=http_error(400, b'{"error": {"code": "safety"}}')):
            with self.assertRaisesRegex(ProviderError, "HTTP 400"):
                GeminiDecisions("k").decide("x", {"q": "?"})
        with patch_urlopen(return_value=json_response({"answers": {}})):
            with self.assertRaisesRegex(ProviderError, "no answer"):
                GeminiDecisions("k").decide("x", {"q": "?"})


class TestRegistry(unittest.TestCase):
    def test_register_provider_is_open_for_extension(self):
        class Echo(Provider):
            name = "echo"
        register_provider("echo", Echo)
        try:
            self.assertIs(PROVIDERS["echo"], Echo)
        finally:
            PROVIDERS.pop("echo")

    def test_function_response_part_caps_and_echoes_id(self):
        part = function_response_part("read", "x" * 50, call_id="c1", max_chars=10)
        self.assertEqual(part["functionResponse"]["id"], "c1")
        self.assertIn("[truncated 40 chars]", part["functionResponse"]["response"]["result"])
