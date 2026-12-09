"""
ai/transcript.py: the ONE conversation format the whole harness speaks.

WHY ONE FORMAT
--------------
Every vendor invented its own JSON for "a conversation with tool calls".
If the agent loop spoke any of them, switching from Gemini to my Colab
server would mean touching the loop, the context manager and every tool.
So I keep ONE canonical transcript, and each provider is a CODEC
(ai/gemini.py, ai/openai_compat.py, ai/anthropic.py) that translates it to
and from its wire format at the edge. Nothing above smartness/ai/ ever sees a
vendor's JSON. That is the single most important design rule here.

THE CANONICAL TRANSCRIPT (the contract every codec is tested against)
---------------------------------------------------------------------
A list of messages: {"role": "user" | "model", "parts": [part, ...]}
A part is exactly one of:
  {"text": str}                                   plain text
  {"text": str, "thought": True}                  reasoning summary (never the answer)
  {"functionCall": {"name": str, "args": dict, "id"?: str}}
  {"functionResponse": {"name": str, "response": {"result": str}, "id"?: str}}
Optional keys on ANY part (opaque provider state that must round-trip):
  "thoughtSignature": str           Gemini's native slot
  "extra": {"<provider>": {...}}    everyone else's (Anthropic's signed
                                    thinking, OpenAI-compat vendor fields).
                                    A codec reads ONLY its own key.

Why this shape: it is the most expressive common denominator (mixed text
and calls in one turn, thought flags, per-part opaque state). It happens to
be Gemini's native shape, which is why that codec is the thinnest. `id` is
optional because Gemini pairs calls and results by POSITION, while OpenAI
and Anthropic pair them by ID; a codec that needs ids synthesizes them.

THE PAIRING RULE (the invariant that breaks sessions when violated)
-------------------------------------------------------------------
Every functionCall gets exactly one functionResponse in the very next
message, in the same order. Every provider rejects a transcript with a
dangling call, and it keeps rejecting it on every later turn, so one
violation poisons the whole session. The loop (core/agent.py) and the
context manager (core/context.py) are both written around this rule.

THE REPLY (what Provider.generate() returns, identical for every provider)
--------------------------------------------------------------------------
  {"text": str,            answer text (thoughts excluded)
   "thoughts": str,        reasoning summary, for display only
   "calls": [{"name", "args", "id"?, "thoughtSignature"?, "args_error"?}],
   "finish": str,          the provider's raw finish/stop reason
   "usage": {"input_tokens", "output_tokens", "thought_tokens", "cached_tokens"},
   "model_parts": [...],   canonical parts to STORE in history (opaque state
                           kept verbatim; nothing that need not round-trip)
   "notice": str,          optional one-line hint for the user
   "raw": dict}            the wire response, for /response
"""

from __future__ import annotations

# I cap one tool result before it enters history, so a single huge file
# can't flood the window. core/context.py lowers this for small windows.
TOOL_RESULT_MAX_CHARS = 12000


def user_text(text: str) -> dict:
    """A plain user message."""
    return {"role": "user", "parts": [{"text": text}]}


def function_response_part(name: str, result: str, call_id: str | None = None,
                           max_chars: int = TOOL_RESULT_MAX_CHARS) -> dict:
    """
    The part that carries one tool result back to the model.

    The result is always a plain STRING: whatever the tool did, the model
    reads text. `call_id` echoes the call's id when the provider gave one
    (id-based pairing); without it, pairing is by position.
    """
    if len(result) > max_chars:
        result = result[:max_chars] + f"\n...[truncated {len(result) - max_chars} chars]"
    fr: dict = {"name": name, "response": {"result": result}}
    if call_id:
        fr["id"] = call_id
    return {"functionResponse": fr}


def empty_usage() -> dict:
    """The neutral usage shape every codec normalizes into."""
    return {"input_tokens": 0, "output_tokens": 0,
            "thought_tokens": 0, "cached_tokens": 0}


def text_reply(text: str) -> dict:
    """A complete Reply with only text. Handy for tests and scripted
    providers, and it documents the minimum a Reply must contain."""
    return {"text": text, "thoughts": "", "calls": [], "finish": "STOP",
            "usage": empty_usage(), "raw": {},
            "model_parts": [{"text": text}] if text else []}
