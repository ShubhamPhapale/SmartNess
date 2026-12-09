"""
ai/anthropic.py: the ANTHROPIC codec (Messages API). Stdlib only.

WHAT THIS CODEC TEACHES
-----------------------
1. CONTENT BLOCKS. A message's content is a list of typed blocks:
   text, tool_use {id, name, input}, tool_result {tool_use_id, content},
   thinking {thinking, signature}, redacted_thinking {data}.
2. ID-BASED PAIRING, like OpenAI, but the result lives INSIDE a user
   message as a tool_result block (not a separate "tool" role).
3. SIGNED THINKING BLOCKS. With extended thinking on, the assistant's
   thinking blocks carry a `signature`, and during tool use they must be
   sent back unmodified in that assistant turn: Anthropic's version of
   Gemini's thoughtSignature rule. We keep them in the canonical part's
   `extra.anthropic` slot so they round-trip verbatim.
4. NAMED SSE EVENTS. Unlike Gemini/OpenAI (data-only), every event is named:
   message_start, content_block_start / _delta / _stop, message_delta,
   message_stop, ping, error. Deltas: text_delta, input_json_delta (tool
   arguments as JSON fragments), thinking_delta, signature_delta.
5. STRICTER RULES. `max_tokens` is required; the system prompt is a
   top-level field; empty text blocks are rejected; consecutive messages of
   the same role are merged here so turns always alternate.

WIRE SHAPE
----------
  POST {base}/v1/messages
  headers: x-api-key, anthropic-version: 2023-06-01
  {"model": "...", "max_tokens": 8192, "system": "...",
   "messages": [{"role": "user"|"assistant", "content": [blocks]}],
   "tools": [{"name", "description", "input_schema"}],
   "thinking": {"type": "enabled", "budget_tokens": N}   (optional)}
"""

from __future__ import annotations

import json

from .provider import Provider, ProviderError
from .transcript import empty_usage

API_BASE = "https://api.anthropic.com"
API_VERSION_HEADER = "2023-06-01"

# canonical thinking_level -> thinking budget (tokens). 1024 is the API minimum.
THINKING_BUDGET = {"minimal": 1024, "low": 2048, "medium": 8192, "high": 16384}


class AnthropicProvider(Provider):
    name = "anthropic"
    default_model = ""            # take model ids from config, never hardcode
    default_max_tokens = 8192
    default_context_tokens = 200_000
    default_thinking = None
    key_env = ("ANTHROPIC_API_KEY",)

    def auth_headers(self) -> dict:
        return {"x-api-key": self.api_key, "anthropic-version": API_VERSION_HEADER}

    def models_url(self) -> str | None:
        return f"{self.base_url or API_BASE}/v1/models?limit=100"

    # -- encode ---------------------------------------------------------------
    def encode(self, contents, system_text, tool_schemas, cfg, stream):
        body: dict = {"model": self.model, "max_tokens": cfg["max_tokens"],
                      "messages": mark_cache(encode_messages(contents))}
        if system_text:
            # A list of blocks (not a plain string) so it can carry a cache
            # mark: everything up to here (tools + system) is reused next call.
            body["system"] = [{"type": "text", "text": system_text, "cache_control": EPHEMERAL}]
        if tool_schemas:
            body["tools"] = [{"name": s["name"], "description": s.get("description", ""),
                              "input_schema": s.get("parameters", {"type": "object"})}
                             for s in tool_schemas]
        budget = THINKING_BUDGET.get(cfg["thinking_level"] or "") if self.thinking_level else None
        if budget and cfg["max_tokens"] > 2048:
            # the budget must stay below max_tokens (it is part of the output)
            budget = max(1024, min(budget, cfg["max_tokens"] - 1024))
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            # extended thinking does not accept a modified temperature
        elif cfg.get("temperature") is not None:
            body["temperature"] = cfg["temperature"]
        if stream:
            body["stream"] = True
        return f"{self.base_url or API_BASE}/v1/messages", body

    # -- decode ---------------------------------------------------------------
    @staticmethod
    def decode(raw: dict) -> dict:
        if raw.get("type") == "error":
            err = raw.get("error") or {}
            raise ProviderError(f"anthropic error: {err.get('message', err)}")
        text, thoughts, calls, parts = [], [], [], []
        for b in raw.get("content") or []:
            t = b.get("type")
            if t == "text":
                text.append(b.get("text", ""))
                parts.append({"text": b.get("text", "")})
            elif t == "thinking":
                thoughts.append(b.get("thinking", ""))
                parts.append({"text": b.get("thinking", ""), "thought": True,
                              "extra": {"anthropic": {"signature": b.get("signature", "")}}})
            elif t == "redacted_thinking":
                parts.append({"text": "", "thought": True,
                              "extra": {"anthropic": {"redacted": b.get("data", "")}}})
            elif t == "tool_use":
                args = b.get("input") or {}
                call = {"id": b.get("id", ""), "name": b.get("name", ""),
                        "args": args if isinstance(args, dict) else {}}
                if not isinstance(args, dict):
                    call["args_error"] = str(args)[:500]
                calls.append(call)
                parts.append({"functionCall": {"id": call["id"], "name": call["name"],
                                               "args": call["args"]}})
        u = raw.get("usage") or {}
        usage = empty_usage()
        usage.update(input_tokens=int(u.get("input_tokens", 0) or 0),
                     output_tokens=int(u.get("output_tokens", 0) or 0),
                     cached_tokens=int(u.get("cache_read_input_tokens", 0) or 0))
        return {"text": "".join(text), "thoughts": "".join(thoughts), "calls": calls,
                "finish": raw.get("stop_reason") or "", "usage": usage,
                "model_parts": parts, "raw": raw}

    # -- stream -----------------------------------------------------------------
    def consume_stream(self, resp, on_text, on_thought) -> dict:
        """Rebuild the full message from named events (same shape decode() takes)."""
        message: dict = {"content": [], "usage": {}, "stop_reason": ""}
        blocks: dict[int, dict] = {}
        json_parts: dict[int, list[str]] = {}
        for event, data in self.iter_sse(resp):
            ev = json.loads(data)
            kind = ev.get("type") or event
            if kind == "error":
                err = ev.get("error") or {}
                raise ProviderError(f"anthropic stream error: {err.get('message', err)}")
            if kind == "message_start":
                message["usage"].update((ev.get("message") or {}).get("usage") or {})
            elif kind == "content_block_start":
                block = dict(ev.get("content_block") or {})
                if block.get("type") == "tool_use":
                    block["input"] = {}
                    json_parts[ev["index"]] = []
                blocks[ev["index"]] = block
            elif kind == "content_block_delta":
                b, d = blocks.get(ev["index"], {}), ev.get("delta") or {}
                dt = d.get("type")
                if dt == "text_delta":
                    b["text"] = b.get("text", "") + d.get("text", "")
                    if on_text:
                        on_text(d.get("text", ""))
                elif dt == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
                    if on_thought:
                        on_thought(d.get("thinking", ""))
                elif dt == "signature_delta":
                    b["signature"] = b.get("signature", "") + d.get("signature", "")
                elif dt == "input_json_delta":
                    json_parts.setdefault(ev["index"], []).append(d.get("partial_json", ""))
            elif kind == "message_delta":
                message["stop_reason"] = (ev.get("delta") or {}).get("stop_reason") or ""
                message["usage"].update(ev.get("usage") or {})
        for i, frags in json_parts.items():
            joined = "".join(frags).strip()
            try:
                blocks[i]["input"] = json.loads(joined) if joined else {}
            except ValueError:
                blocks[i]["input"] = joined  # decode() turns this into args_error
        message["content"] = [blocks[i] for i in sorted(blocks)]
        return message


EPHEMERAL = {"type": "ephemeral"}   # Anthropic's cache mark (about 5 minutes of reuse)


def mark_cache(messages: list) -> list:
    """
    Mark the newest message's last block so the NEXT call can reuse this
    whole conversation from cache (see PROMPT CACHING in ai/provider.py).
    The mark moves forward every call, and the API allows four, so system +
    newest message stays well inside the limit. The last message is always
    the user's turn (text or tool results); thinking blocks never get marks.
    """
    if messages and messages[-1]["content"]:
        last = messages[-1]["content"][-1]
        if last.get("type") in ("text", "tool_result"):
            last["cache_control"] = EPHEMERAL
    return messages


def encode_messages(contents: list) -> list:
    """Canonical transcript -> Messages API, merging same-role neighbours."""
    out: list[dict] = []
    last_ids: list[str] = []
    for mi, m in enumerate(contents):
        role = "assistant" if m.get("role") == "model" else "user"
        blocks: list[dict] = []
        if role == "assistant":
            last_ids = []
            ci = 0
            for p in m.get("parts") or []:
                extra = (p.get("extra") or {}).get("anthropic") or {}
                if p.get("thought"):
                    # only thinking we got FROM Anthropic can go back (it is signed)
                    if "signature" in extra:
                        blocks.append({"type": "thinking", "thinking": p.get("text", ""),
                                       "signature": extra["signature"]})
                    elif "redacted" in extra:
                        blocks.append({"type": "redacted_thinking", "data": extra["redacted"]})
                elif "text" in p and p["text"]:
                    blocks.append({"type": "text", "text": p["text"]})
                elif "functionCall" in p:
                    fc = p["functionCall"]
                    cid = fc.get("id") or f"toolu_{mi}_{ci}"
                    ci += 1
                    last_ids.append(cid)
                    blocks.append({"type": "tool_use", "id": cid, "name": fc.get("name", ""),
                                   "input": fc.get("args") or {}})
        else:
            ri = 0
            for p in m.get("parts") or []:
                if "functionResponse" in p:
                    fr = p["functionResponse"]
                    cid = fr.get("id") or (last_ids[ri] if ri < len(last_ids) else f"toolu_{mi}_{ri}")
                    ri += 1
                    blocks.append({"type": "tool_result", "tool_use_id": cid,
                                   "content": str((fr.get("response") or {}).get("result", ""))})
                elif "text" in p and p["text"]:
                    blocks.append({"type": "text", "text": p["text"]})
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)  # roles must alternate
        else:
            out.append({"role": role, "content": blocks})
    return out
