"""
ai/gemini.py: the GEMINI codec (Google AI Studio) and its Vertex AI
sibling (Google Cloud credits). Stdlib only.

WHAT THIS CODEC TEACHES
-----------------------
1. A native wire format that is almost the canonical transcript itself:
   {"contents": [{"role": "user"|"model", "parts": [...]}], ...}
   Roles are ONLY "user" and "model". Tool results go back as role "user"
   with a functionResponse part. Calls and results pair by POSITION.
2. THOUGHT SIGNATURES. Thinking models attach an opaque `thoughtSignature`
   to parts (text parts and functionCall parts). The API REQUIRES them back
   verbatim in later turns, or it 400s ("missing a thought_signature"). So
   decode() returns the ORIGINAL parts as `model_parts` for history.
3. SSE STREAMING with `:streamGenerateContent?alt=sse`: text arrives as
   deltas; function calls arrive whole; signatures can ride on ANY text
   part, so the stream is segmented at signature boundaries (merging
   segments "first signature wins" loses data).
4. SAME WIRE, DIFFERENT AUTH (VertexProvider): Vertex AI takes the identical
   body at a different URL with an OAuth bearer token instead of an API key.

WIRE SHAPE (v1beta)
-------------------
  POST https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent
  header  x-goog-api-key: {KEY}
  {
    "system_instruction": {"parts": [{"text": "..."}]},
    "contents": [ ...canonical messages... ],
    "tools": [{"functionDeclarations": [{name, description, parameters}]}],
    "generationConfig": {"maxOutputTokens": 32768,
                         "thinkingConfig": {"thinkingLevel": "high"}}
  }
  reply: {"candidates": [{"content": {"parts": [...]}, "finishReason": ...}],
          "usageMetadata": {"promptTokenCount": N, ...}}
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import time

from .provider import Provider, ProviderError
from .transcript import empty_usage

API_HOST = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"


class GeminiProvider(Provider):
    name = "gemini"
    default_model = "gemini-3.1-flash-lite"
    default_max_tokens = 32768          # model max is 65536; thoughts count too
    default_context_tokens = 1_048_576  # gemini-3.1-flash-lite input window
    default_thinking = "high"
    key_env = ("GOOGLE_API_KEY", "GEMINI_API_KEY")

    # -- endpoint + auth ------------------------------------------------------
    def endpoint(self, stream: bool) -> str:
        base = self.base_url or f"{API_HOST}/{API_VERSION}"
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{base}/models/{self.model}:{method}"

    def models_url(self) -> str | None:
        return f"{self.base_url or f'{API_HOST}/{API_VERSION}'}/models?pageSize=1000"

    @staticmethod
    def parse_models(raw: dict) -> list[str]:
        # {"models": [{"name": "models/gemini-...", "supportedGenerationMethods": [...]}]}:
        # keep only models that can chat (not embedding or image-only ones).
        return [m["name"].removeprefix("models/") for m in raw.get("models") or []
                if "generateContent" in m.get("supportedGenerationMethods", [])]

    def auth_headers(self) -> dict:
        # Header, not the `?key=` query param: URLs end up in proxy logs,
        # exception messages and shell history; headers mostly don't.
        return {"x-goog-api-key": self.api_key} if self.api_key else {}

    # -- encode: canonical -> wire ------------------------------------------
    def encode(self, contents, system_text, tool_schemas, cfg, stream):
        gen_cfg: dict = {"maxOutputTokens": cfg["max_tokens"]}
        if cfg.get("temperature") is not None:
            gen_cfg["temperature"] = cfg["temperature"]
        level, thoughts = cfg["thinking_level"], cfg["include_thoughts"]
        if level or thoughts:
            gen_cfg["thinkingConfig"] = {}
        if level:
            # REST is camelCase thinkingConfig.thinkingLevel (SDKs spell it
            # thinking_level: same field).
            gen_cfg["thinkingConfig"]["thinkingLevel"] = level
        if thoughts:
            gen_cfg["thinkingConfig"]["includeThoughts"] = True
        body: dict = {"contents": _wire_contents(contents), "generationConfig": gen_cfg}
        if system_text:
            body["system_instruction"] = {"parts": [{"text": system_text}]}
        if tool_schemas:
            # Gemini nests declarations under tools[].functionDeclarations and
            # spells schema types in UPPERCASE (see to_upper_schema below).
            body["tools"] = [{"functionDeclarations": [
                dict(s, parameters=to_upper_schema(s.get("parameters", {})))
                for s in tool_schemas]}]
        return self.endpoint(stream), body

    # -- decode: wire -> canonical Reply --------------------------------------
    @staticmethod
    def decode(raw: dict) -> dict:
        """
        A reply's content.parts is a MIXED list. Each element is one of:
          {"text": "..."}                            the model talking
          {"text": "...", "thought": true}           thought summary (includeThoughts)
          {"functionCall": {"name": ..., "args": ...}}  a tool request
        Thought parts go to `thoughts` so they can never leak into the answer.
        `model_parts` keeps the parts VERBATIM (signatures included) for history.
        """
        cand = (raw.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text, thoughts, calls = [], [], []
        for p in parts:
            if "text" in p:
                (thoughts if p.get("thought") else text).append(p["text"])
            if "functionCall" in p:
                fc = p["functionCall"]
                call: dict = {"name": fc.get("name", ""), "args": fc.get("args", {}) or {}}
                if fc.get("id"):
                    call["id"] = fc["id"]
                # The signature rides on the PART, next to functionCall. Older
                # payloads (and our own tests) put it inside; accept both.
                sig = p.get("thoughtSignature", fc.get("thoughtSignature"))
                if sig is not None:
                    call["thoughtSignature"] = sig
                calls.append(call)
        meta = raw.get("usageMetadata") or {}
        usage = empty_usage()
        usage.update(input_tokens=int(meta.get("promptTokenCount", 0) or 0),
                     output_tokens=int(meta.get("candidatesTokenCount", 0) or 0),
                     thought_tokens=int(meta.get("thoughtsTokenCount", 0) or 0),
                     cached_tokens=int(meta.get("cachedContentTokenCount", 0) or 0))
        return {"text": "".join(text), "thoughts": "".join(thoughts), "calls": calls,
                "finish": cand.get("finishReason", "") or "", "usage": usage,
                "model_parts": copy.deepcopy(parts), "raw": raw}

    # -- stream: SSE -> the same raw shape decode() takes -----------------------
    def consume_stream(self, resp, on_text, on_thought) -> dict:
        """
        Gemini SSE facts (the part SDKs hide):
        - text parts arrive as ordered DELTAS -> concatenate within segments
        - a thoughtSignature can ride on ANY text part; ALL of them must be
          echoed verbatim -> close the segment at every signature boundary
        - thought parts are text parts with thought: true -> their deltas go
          to on_thought (never on_text) and keep the flag through reassembly
        - functionCall parts arrive whole -> keep verbatim (with signatures).
          They are appended after the text segments: Gemini sends calls at
          the end of a turn, so arrival order and this order agree.
        - usageMetadata + finishReason arrive on the final chunks
        - an {"error": ...} chunk mid-stream is a failure, not an empty reply
        """
        segments: list[dict] = []
        cur: dict = {"text": [], "sig": None, "thought": False}
        call_parts: list[dict] = []
        usage: dict = {}
        finish = ""
        for _event, data in self.iter_sse(resp):
            chunk = json.loads(data)
            if chunk.get("error"):
                err = chunk["error"]
                raise ProviderError(f"{self.name} stream error: "
                                    f"{err.get('message', err) if isinstance(err, dict) else err}")
            if chunk.get("usageMetadata"):
                usage = chunk["usageMetadata"]
            cand = (chunk.get("candidates") or [{}])[0]
            finish = cand.get("finishReason") or finish
            for p in (cand.get("content") or {}).get("parts") or []:
                if "text" in p:
                    sig = p.get("thoughtSignature")
                    thought = bool(p.get("thought"))
                    # Boundary: a signature (verbatim-echo rule) or the thought
                    # flag flipping (thought vs answer segments).
                    if ((sig is not None and (cur["text"] or cur["sig"] is not None))
                            or (thought != cur["thought"] and cur["text"])):
                        segments.append(cur)
                        cur = {"text": [], "sig": None, "thought": thought}
                    cur["thought"] = thought
                    cur["text"].append(p["text"])
                    if sig is not None:
                        cur["sig"] = sig
                    if thought:
                        if on_thought:
                            on_thought(p["text"])
                    elif on_text:
                        on_text(p["text"])
                if "functionCall" in p:
                    call_parts.append(p)
        if cur["text"]:
            segments.append(cur)
        parts: list[dict] = []
        for seg in segments:
            part: dict = {"text": "".join(seg["text"])}
            if seg["sig"] is not None:
                part["thoughtSignature"] = seg["sig"]
            if seg["thought"]:
                part["thought"] = True
            parts.append(part)
        parts.extend(call_parts)
        return {"candidates": [{"content": {"parts": parts}, "finishReason": finish}],
                "usageMetadata": usage}


def to_upper_schema(schema):
    """
    Standard JSON Schema -> Gemini's schema dialect (type names UPPERCASE).

    I write every tool schema in standard lowercase JSON Schema, the shape
    OpenAI, Anthropic and MCP all use. Gemini's REST API documents its own
    enum spelling (OBJECT, STRING, ...), so only this codec converts.
    Recursive over properties/items; everything else is copied unchanged.
    """
    if isinstance(schema, list):
        return [to_upper_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.upper()
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: to_upper_schema(s) for name, s in v.items()}
        elif k in ("items", "anyOf", "oneOf", "allOf"):
            out[k] = to_upper_schema(v)
        else:
            out[k] = v
    return out


def _wire_contents(contents: list) -> list:
    """Canonical -> Gemini contents. Identical except for "extra" (other
    providers' opaque state), which Gemini would reject as an unknown field.
    Returns the SAME list when nothing needs stripping (the common case)."""
    if not any("extra" in p for m in contents for p in m.get("parts", [])):
        return contents
    def strip(part: dict) -> dict:
        return {k: v for k, v in part.items() if k != "extra"}
    return [{**m, "parts": [strip(p) for p in m.get("parts", [])]} for m in contents]


class VertexProvider(GeminiProvider):
    """
    Gemini on Vertex AI: the path for Google Cloud credits.

    SAME WIRE FORMAT, DIFFERENT URL AND AUTH: the lesson in ~40 lines.
      URL:  https://{LOC}-aiplatform.googleapis.com/v1/projects/{P}/locations/{LOC}
            /publishers/google/models/{MODEL}:generateContent
            (location "global" uses the host aiplatform.googleapis.com)
      Auth: Authorization: Bearer <OAuth access token>

    STDLIB CONSTRAINT: minting a token from a service-account key needs RSA
    signing, which the stdlib does not have. So the token comes from
    VERTEX_ACCESS_TOKEN, or from `gcloud auth print-access-token` (cached;
    tokens live ~1h; renewed once on HTTP 401).
    """

    name = "vertex"
    key_env = ()  # no API key: OAuth token instead
    TOKEN_TTL = 50 * 60

    def __init__(self, *args, project: str = "", location: str = "global", **kw):
        super().__init__(*args, **kw)
        self.project = project
        self.location = location or "global"
        self._token = ""
        self._token_at = 0.0

    def describe(self) -> str:
        return (f"provider={self.name} model={self.model} "
                f"project={self.project or '?'} location={self.location}")

    def models_url(self) -> str | None:
        return None   # Vertex lists publisher models per region; name yours in models.json

    def endpoint(self, stream: bool) -> str:
        host = ("https://aiplatform.googleapis.com" if self.location == "global"
                else f"https://{self.location}-aiplatform.googleapis.com")
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return (f"{self.base_url or host}/v1/projects/{self.project}/locations/"
                f"{self.location}/publishers/google/models/{self.model}:{method}")

    def auth_headers(self) -> dict:
        return {"Authorization": f"Bearer {self._access_token()}"}

    def refresh_auth(self) -> bool:
        if os.environ.get("VERTEX_ACCESS_TOKEN"):
            return False  # a fixed token can't be renewed by us
        self._token, self._token_at = "", 0.0
        return True

    def _access_token(self) -> str:
        fixed = os.environ.get("VERTEX_ACCESS_TOKEN", "").strip()
        if fixed:
            return fixed
        if self._token and time.time() - self._token_at < self.TOKEN_TTL:
            return self._token
        try:
            out = subprocess.run(["gcloud", "auth", "print-access-token"],
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ProviderError("vertex: no VERTEX_ACCESS_TOKEN and `gcloud` is "
                                f"unavailable ({e}). Install the gcloud CLI and run "
                                "`gcloud auth login`, or set VERTEX_ACCESS_TOKEN.") from e
        if out.returncode != 0 or not out.stdout.strip():
            raise ProviderError("vertex: `gcloud auth print-access-token` failed: "
                                f"{out.stderr.strip()[:300]}")
        self._token, self._token_at = out.stdout.strip(), time.time()
        return self._token
