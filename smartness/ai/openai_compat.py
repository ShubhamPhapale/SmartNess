"""
ai/openai_compat.py: the OPENAI-COMPATIBLE codec (Chat Completions).
Stdlib only.

ONE CODEC, MANY SERVERS
-----------------------
`POST {base_url}/chat/completions` is the de facto standard wire format. The
same codec talks to:
  - your Colab inference server (vLLM / Ollama / llama.cpp / TGI / SGLang
    behind a tunnel)            LLM_BASE_URL=https://<tunnel>/v1
  - local Ollama                LLM_BASE_URL=http://localhost:11434/v1
  - local llama.cpp server      LLM_BASE_URL=http://localhost:8080/v1
  - LM Studio, vLLM             LLM_BASE_URL=http://localhost:<port>/v1
  - hosted: OpenAI, OpenRouter, Groq, Together, DeepSeek, Mistral, and
    Gemini's own OpenAI-compatible endpoint
    (https://generativelanguage.googleapis.com/v1beta/openai)

WHAT THIS CODEC TEACHES
-----------------------
1. ID-BASED PAIRING. Every tool call has an `id`; every tool result is its own
   {"role": "tool", "tool_call_id": id} message. (Gemini pairs by position.)
   When the canonical transcript has no ids, encode() synthesizes stable ones
   and pairs results to calls by position, so both worlds meet.
2. ARGUMENTS ARE A JSON *STRING*. `function.arguments` is text the model
   wrote; small open models sometimes write invalid JSON. That becomes an
   `args_error` on the call, and the agent loop answers it with an error RESULT
   (error-as-feedback) instead of crashing.
3. STREAMED ARGUMENT FRAGMENTS. In SSE, a tool call arrives in pieces:
   delta.tool_calls[{index, id?, function: {name?, arguments: "<fragment>"}}].
   You must accumulate per `index` and parse only at the end.
4. OPAQUE STATE STILL HAS TO ROUND-TRIP, even through the "standard" API.
   Gemini 3 behind its OpenAI-compatible endpoint returns each tool call's
   thought signature in a vendor extension field,
   tool_calls[i].extra_content = {"google": {"thought_signature": "..."}},
   and 400s on the next turn if it is not sent back. So any tool call's
   `extra_content` is kept verbatim in the canonical part's extra.openai
   slot and echoed by encode(). I only found this one by running it live;
   my offline fakes passed because they only contained what I expected.
5. REASONING HAS NO STANDARD FIELD. Servers with a reasoning parser send it
   as `reasoning_content` (vLLM, DeepSeek) or `reasoning` (Ollama, others);
   without a parser, models print `<think>...</think>` inline. All three
   routes land in `thoughts`. Reasoning is NOT stored in history: chat
   templates drop it anyway, so storing it would only waste context budget
   (store only what must round-trip).

WIRE SHAPE
----------
  {"model": "...", "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..." | null,
       "tool_calls": [{"id": "c1", "type": "function",
                       "function": {"name": "read", "arguments": "{\"path\": \"a\"}"}}]},
      {"role": "tool", "tool_call_id": "c1", "content": "...result..."}],
   "tools": [{"type": "function", "function": {name, description, parameters}}],
   "max_tokens": 8192, "stream": true,
   "stream_options": {"include_usage": true}}
"""

from __future__ import annotations

import json

from .provider import Provider, ProviderError
from .transcript import empty_usage

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


class OpenAICompatProvider(Provider):
    name = "openai"
    default_model = ""                  # servers name models differently: config sets it
    default_max_tokens = 8192
    default_context_tokens = 32768      # no discovery API: set LLM_CONTEXT_TOKENS
    default_thinking = None
    default_base_url = "https://api.openai.com/v1"
    key_env = ("OPENAI_API_KEY",)

    def describe(self) -> str:
        return f"provider={self.name} model={self.model} base_url={self.endpoint_base()}"

    def endpoint_base(self) -> str:
        return self.base_url or self.default_base_url

    def models_url(self) -> str | None:
        return f"{self.endpoint_base()}/models"

    def auth_headers(self) -> dict:
        # Local servers usually need no key; send the header only when set.
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    # -- encode: canonical -> Chat Completions --------------------------------
    def encode(self, contents, system_text, tool_schemas, cfg, stream):
        body: dict = {"model": self.model,
                      "messages": encode_messages(contents, system_text),
                      "max_tokens": cfg["max_tokens"]}
        if cfg.get("temperature") is not None:
            body["temperature"] = cfg["temperature"]
        if tool_schemas:
            body["tools"] = [{"type": "function",
                              "function": {"name": s["name"],
                                           "description": s.get("description", ""),
                                           "parameters": s.get("parameters", {"type": "object"})}}
                             for s in tool_schemas]
        # Reasoning effort is sent ONLY when the user enabled thinking for this
        # session: many open servers reject fields they don't know, so a
        # per-call override may change the level but never switch it on.
        if self.thinking_level and cfg["thinking_level"]:
            body["reasoning_effort"] = cfg["thinking_level"]
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}  # usage in the last chunk
        return f"{self.endpoint_base()}/chat/completions", body

    # -- decode: Chat Completions -> canonical Reply ----------------------------
    @staticmethod
    def decode(raw: dict) -> dict:
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = _content_text(msg.get("content"))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content, inline_thoughts = split_think(content)
        thoughts = reasoning + inline_thoughts
        model_parts: list[dict] = []
        if content:
            model_parts.append({"text": content})
        calls: list[dict] = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            call: dict = {"name": fn.get("name", ""),
                          "id": tc.get("id") or f"call_{i}"}
            args_text = fn.get("arguments")
            if isinstance(args_text, dict):          # a few servers send an object
                call["args"] = args_text
            else:
                try:
                    parsed = json.loads(args_text) if (args_text or "").strip() else {}
                    if not isinstance(parsed, dict):
                        raise ValueError("arguments must be a JSON object")
                    call["args"] = parsed
                except ValueError:
                    call["args"] = {}
                    call["args_error"] = str(args_text)[:500]
            calls.append(call)
            part: dict = {"functionCall": {"id": call["id"], "name": call["name"],
                                           "args": call["args"]}}
            if tc.get("extra_content"):  # vendor opaque state (e.g. Gemini signatures)
                part["extra"] = {"openai": {"extra_content": tc["extra_content"]}}
            model_parts.append(part)
        u = raw.get("usage") or {}
        usage = empty_usage()
        usage.update(
            input_tokens=int(u.get("prompt_tokens", 0) or 0),
            output_tokens=int(u.get("completion_tokens", 0) or 0),
            thought_tokens=int((u.get("completion_tokens_details") or {})
                               .get("reasoning_tokens", 0) or 0),
            cached_tokens=int((u.get("prompt_tokens_details") or {})
                              .get("cached_tokens", 0) or 0))
        reply = {"text": content, "thoughts": thoughts, "calls": calls,
                 "finish": choice.get("finish_reason") or "", "usage": usage,
                 "model_parts": model_parts, "raw": raw}
        if not calls and _looks_like_text_tool_call(content):
            reply["notice"] = ("the model wrote a tool call as plain text. Enable "
                               "your server's tool-call parser (vLLM: "
                               "--enable-auto-tool-choice --tool-call-parser <name>; "
                               "llama.cpp: --jinja; Ollama: use a tools-capable model)")
        return reply

    # -- stream: SSE deltas -> the same raw shape decode() takes ----------------
    def consume_stream(self, resp, on_text, on_thought) -> dict:
        text: list[str] = []
        reasoning: list[str] = []
        slots: dict[int, dict] = {}   # tool calls by stream index
        finish, usage = "", {}
        splitter = ThinkSplitter()

        def route(kind: str, piece: str):
            if kind == "thought":
                reasoning.append(piece)
                if on_thought:
                    on_thought(piece)
            else:
                text.append(piece)
                if on_text:
                    on_text(piece)

        for _event, data in self.iter_sse(resp):
            if data.strip() == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                err = chunk["error"]
                raise ProviderError(f"{self.name} stream error: "
                                    f"{err.get('message', err) if isinstance(err, dict) else err}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if r:
                    route("thought", r)
                if delta.get("content"):
                    for kind, piece in splitter.feed(delta["content"]):
                        route(kind, piece)
                for tc in delta.get("tool_calls") or []:
                    slot = slots.setdefault(tc.get("index", len(slots)),
                                            {"id": "", "name": "", "args": [], "extra": None})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    if tc.get("extra_content"):
                        slot["extra"] = tc["extra_content"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["name"]:
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["args"].append(fn["arguments"])
                finish = choice.get("finish_reason") or finish
        for kind, piece in splitter.flush():
            route(kind, piece)
        answer = "".join(text)
        # Same normalization as the blocking path (split_think): the newlines
        # a model prints after its reasoning are not part of the answer.
        message: dict = {"role": "assistant",
                         "content": answer.lstrip("\n") if reasoning else answer}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if slots:
            message["tool_calls"] = []
            for i, slot in sorted(slots.items()):
                tc = {"id": slot["id"] or f"call_{i}", "type": "function",
                      "function": {"name": slot["name"], "arguments": "".join(slot["args"])}}
                if slot["extra"]:
                    tc["extra_content"] = slot["extra"]
                message["tool_calls"].append(tc)
        return {"choices": [{"message": message, "finish_reason": finish}],
                "usage": usage}


# ---------------------------------------------------------------------------
# canonical -> messages
# ---------------------------------------------------------------------------
def encode_messages(contents: list, system_text: str = "") -> list:
    """
    Translate the canonical transcript into Chat Completions messages.

    The pairing problem, solved in one place: a model turn's calls get ids
    (theirs, or synthesized `call_<msg>_<i>`); the NEXT user turn's results
    are matched to those ids by position when they carry none.
    """
    messages: list[dict] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    last_call_ids: list[str] = []
    for mi, m in enumerate(contents):
        parts = m.get("parts") or []
        if m.get("role") == "model":
            text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
            tool_calls, last_call_ids = [], []
            for ci, p in enumerate(q for q in parts if "functionCall" in q):
                fc = p["functionCall"]
                cid = fc.get("id") or f"call_{mi}_{ci}"
                last_call_ids.append(cid)
                tc = {"id": cid, "type": "function",
                      "function": {"name": fc.get("name", ""),
                                   "arguments": json.dumps(fc.get("args") or {})}}
                extra = ((p.get("extra") or {}).get("openai") or {}).get("extra_content")
                if extra:
                    tc["extra_content"] = extra  # echo vendor opaque state verbatim
                tool_calls.append(tc)
            if not text and not tool_calls:
                continue
            msg: dict = {"role": "assistant", "content": text or None}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        else:
            texts, ri = [], 0
            for p in parts:
                if "functionResponse" in p:
                    fr = p["functionResponse"]
                    cid = fr.get("id") or (last_call_ids[ri] if ri < len(last_call_ids)
                                           else f"call_{mi}_{ri}")
                    ri += 1
                    messages.append({"role": "tool", "tool_call_id": cid,
                                     "content": str((fr.get("response") or {}).get("result", ""))})
                elif "text" in p:
                    texts.append(p["text"])
            if texts:
                messages.append({"role": "user", "content": "\n".join(texts)})
    return messages


def _content_text(content) -> str:
    """`content` is usually a string; some servers send a list of parts."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _looks_like_text_tool_call(text: str) -> bool:
    t = text.strip()
    return "<tool_call>" in t or (t.startswith("{") and '"name"' in t and '"arguments"' in t)


# ---------------------------------------------------------------------------
# <think> tags: reasoning printed inline by models without a server parser
# ---------------------------------------------------------------------------
def split_think(text: str) -> tuple[str, str]:
    """Non-streamed split: ("answer", "reasoning"). Also handles templates
    that open the think block themselves, so the output starts mid-thought
    and only the closing tag appears."""
    if THINK_CLOSE in text and THINK_OPEN not in text:
        before, _, after = text.partition(THINK_CLOSE)
        return after.lstrip("\n"), before
    answer, thoughts = [], []
    for kind, piece in ThinkSplitter().feed_all(text):
        (thoughts if kind == "thought" else answer).append(piece)
    out = "".join(answer)
    return (out.lstrip("\n") if thoughts else out), "".join(thoughts)


class ThinkSplitter:
    """
    Streaming state machine: route text inside <think>...</think> to
    "thought" and everything else to "text", even when a tag is split across
    chunks ("<thi" + "nk>"). The trick: hold back the longest suffix that
    could still be the start of the tag we are waiting for, and emit the rest
    immediately so streaming stays live.
    """

    def __init__(self):
        self.buf = ""
        self.in_think = False

    def feed(self, s: str) -> list[tuple[str, str]]:
        self.buf += s
        out: list[tuple[str, str]] = []
        while True:
            tag = THINK_CLOSE if self.in_think else THINK_OPEN
            kind = "thought" if self.in_think else "text"
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append((kind, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.in_think = not self.in_think
                continue
            keep = 0
            for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            emit = self.buf[:len(self.buf) - keep]
            if emit:
                out.append((kind, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            return out

    def flush(self) -> list[tuple[str, str]]:
        out = [("thought" if self.in_think else "text", self.buf)] if self.buf else []
        self.buf = ""
        return out

    def feed_all(self, s: str) -> list[tuple[str, str]]:
        return self.feed(s) + self.flush()
