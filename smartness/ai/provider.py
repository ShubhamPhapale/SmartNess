"""
ai/provider.py: HOW a model is called. Shared by every codec. Stdlib only.

WHAT THIS FILE TEACHES
----------------------
Claude Code, Cursor and Codex do not call "chat magic". Every turn is:
  1. ENCODE the canonical transcript into one vendor's JSON shape,
  2. POST it over HTTPS (retrying only the failures worth retrying),
  3. DECODE the JSON reply back into text + tool calls (a Reply),
  4. execute the tools locally and repeat (that loop is core/agent.py).

Steps 1 and 3 are the ONLY parts that differ between vendors, so they are
the only parts a codec writes. Everything else lives here, once: the HTTP
call, the retry rules, SSE framing, auth refresh and the introspection log.
This is the Template Method pattern: generate() is the fixed algorithm,
encode/decode/consume_stream are the steps a subclass fills in.

               core/agent.py (sees only the canonical transcript)
                                   |
                          Provider.generate()
              +--------------------+---------------------+
        ai/gemini.py        ai/openai_compat.py      ai/anthropic.py
   (parts, positional   (messages, tool_call ids,  (content blocks, tool_use
    pairing, thought     streamed JSON argument     ids, signed thinking,
    signatures, Vertex)  fragments, <think> tags)   named SSE events)

PROMPT CACHING (why the system prompt must never change mid-session)
-------------------------------------------------------------------
Every call resends the WHOLE conversation. Providers therefore cache the
longest PREFIX they have seen before and bill it at a fraction of the price
(and skip recomputing it, so the reply starts sooner). A cache hit needs the
prefix byte-identical: system prompt, tool list, then the old messages in
order. That one fact shapes the whole harness:
  - the system prompt is built ONCE at startup (core/addon.py); AGENTS.md,
    skills and the memory index are read then, never per turn;
  - history is append-only between compactions (core/context.py), so every
    call extends the previous call's prefix;
  - per-call extras (the task marker) go on the outgoing COPY, at the end.
Gemini and OpenAI-compatible servers (vLLM, llama.cpp's prompt cache) find
the shared prefix automatically. Anthropic caches only up to blocks the
request MARKS with cache_control, so its codec marks two: the end of the
system prompt and the newest message (ai/anthropic.py). Each Reply reports
usage.cached_tokens; /context sums them, so you can SEE the cache working.

WHY NO SDK
----------
An SDK would hide exactly what I want to learn and show: payload shapes,
error shapes, retry rules, stream framing. urllib + json shows everything,
and /request, /response and /log in the REPL print the exact wire JSON.
"""

from __future__ import annotations

import copy
import http.client
import json
import re
import time
import urllib.error
import urllib.request

# HTTP statuses worth retrying: 429 = rate limit / quota; 5xx = the server
# (or a Colab tunnel in front of it) hiccupped. Other 4xx are OUR mistakes
# (bad key, bad schema): retrying them only wastes the user's time.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_SLEEP = 30.0  # never block the user longer than this per attempt


class ProviderError(Exception):
    """Any provider failure: an HTTP error (with the server's error body),
    a timeout, a dropped connection or an unparseable payload. The loop
    treats every provider's failures the same way."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Provider:
    """
    One LLM turn over raw HTTP. Subclasses are CODECS.

    Template method: generate() = encode -> POST (with retries) -> decode.
    A codec implements three translation hooks plus its auth:
        encode(contents, system_text, tool_schemas, cfg, stream) -> (url, body)
        decode(raw) -> Reply                      (non-streamed wire JSON)
        consume_stream(resp, on_text, on_thought) -> raw
            (SSE reassembled into the SAME raw shape decode() takes, so
             streaming stays pure UX: stream == blocking downstream)
        auth_headers() -> dict                    (keys go in HEADERS, never
                                                   in the URL: URLs leak into
                                                   logs and error messages)
    Everything else (HTTP, retries, SSE framing, the log) lives here, once.
    """

    name = "base"
    key_env: tuple = ()              # env names config.py reads the key from
    default_model = ""
    default_max_tokens = 8192
    default_context_tokens = 32768   # the MODEL's window; config.py may override
    default_thinking: str | None = None

    def __init__(self, model: str = "", api_key: str = "", base_url: str | None = None,
                 timeout: int = 60, max_tokens: int | None = None,
                 thinking_level: str | None = None, include_thoughts: bool = False,
                 context_tokens: int | None = None, temperature: float | None = None):
        self.model = model or self.default_model
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/") or None
        self.timeout = timeout
        # Session-wide generation config (per-call args in generate() override).
        # max_tokens: per-reply OUTPUT cap; for thinking models it INCLUDES
        # thought tokens, so leave room for reasoning plus the answer.
        self.max_tokens = max_tokens or self.default_max_tokens
        # thinking_level: one canonical knob (None/minimal/low/medium/high);
        # each codec maps it onto its own field, or ignores it.
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        # temperature: None sends nothing, so the model's own default applies.
        # That default is usually tuned for it, and a lower one can hurt:
        # Google recommends keeping Gemini 3 at 1.0 and Qwen warns that low
        # temperatures make thinking models repeat themselves endlessly.
        self.temperature = temperature
        self.context_tokens = context_tokens or self.default_context_tokens
        # Retry policy (see _post). Tests set retry_base_delay=0.
        self.max_retries = 2
        self.retry_base_delay = 1.0
        # Introspection for education: an append-only trace of EVERY call as
        # (exact_wire_request_body, exact_wire_response, summary). Capped at
        # log_max (oldest dropped). /request, /response, /log read it.
        self.log: list = []
        self.log_max = 50
        # Everything this client has spent, never capped: /usage adds these
        # up. Counted HERE because every call passes through generate(): the
        # agent's turns, compaction memos, the reviewer, subagents, teams.
        self.calls = 0
        self.used = {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0,
                     "cached_tokens": 0}

    # -- introspection views ------------------------------------------------
    @property
    def last_request(self) -> dict | None:
        """Exact wire request body of the most recent call (None if none)."""
        return self.log[-1][0] if self.log else None

    @property
    def last_response(self) -> dict | None:
        """Exact wire response JSON of the most recent call (None if none)."""
        return self.log[-1][1] if self.log else None

    def describe(self) -> str:
        """One line for the startup banner."""
        where = f" base_url={self.base_url}" if self.base_url else ""
        return f"provider={self.name} model={self.model}{where}"

    # -- discovery: what models does this server have? -----------------------
    def list_models(self, timeout: int = 5) -> list[str]:
        """Model ids for the /model picker. Every API has a GET for this
        (OpenAI-compatible /models, which Ollama, llama.cpp and vLLM serve
        too; Gemini /models; Anthropic /v1/models), so nobody has to remember
        names. A picker is a convenience: any failure returns []."""
        url = self.models_url()
        if not url:
            return []
        try:
            req = urllib.request.Request(url, headers=self.auth_headers())
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return sorted(set(self.parse_models(json.loads(resp.read()))))
        except Exception:
            return []

    def models_url(self) -> str | None:
        return None

    @staticmethod
    def parse_models(raw: dict) -> list[str]:
        """The common shape: {"data": [{"id": ...}, ...]}."""
        return [m["id"] for m in raw.get("data") or [] if isinstance(m, dict) and m.get("id")]

    # -- the public call ----------------------------------------------------
    def generate(self, contents: list, system_text: str = "",
                 tool_schemas: list | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 thinking_level: str | None = None,
                 include_thoughts: bool | None = None,
                 stream: bool = False, on_text=None, on_thought=None) -> dict:
        """
        One LLM turn. No loop here: the LOOP lives in core/agent.py.

        `contents` is the canonical transcript (see the module docstring);
        `tool_schemas` are canonical (standard lowercase JSON Schema).
        Per-call knobs override the session config (None -> session value),
        e.g. compaction asks for its own output cap.
        `stream=True` calls on_text(delta) / on_thought(delta) as tokens
        arrive; the reply returned is identical to blocking mode.
        """
        cfg = {
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "thinking_level": (self.thinking_level if thinking_level is None
                               else thinking_level),
            "include_thoughts": (self.include_thoughts if include_thoughts is None
                                 else include_thoughts),
        }
        url, body = self.encode(contents, system_text, tool_schemas or [], cfg, stream)
        raw = self._post(url, body, stream, on_text, on_thought)
        try:
            reply = self.decode(raw)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"could not parse {self.name} response: {raw!r} ({e})") from e
        # The body is deep-copied: `contents` is a LIVE list the loop keeps
        # appending to. A reference would make /log show the session's
        # future instead of what actually crossed the wire.
        self.log.append((copy.deepcopy(body), raw, self._summary(contents, reply)))
        while len(self.log) > self.log_max:
            self.log.pop(0)
        self.calls += 1
        for key in self.used:
            self.used[key] += int((reply.get("usage") or {}).get(key, 0) or 0)
        return reply

    # -- codec hooks (subclasses implement) -----------------------------------
    def encode(self, contents, system_text, tool_schemas, cfg, stream) -> tuple[str, dict]:
        raise NotImplementedError

    def decode(self, raw: dict) -> dict:
        raise NotImplementedError

    def consume_stream(self, resp, on_text, on_thought) -> dict:
        raise NotImplementedError

    def auth_headers(self) -> dict:
        return {}

    def refresh_auth(self) -> bool:
        """Called once on HTTP 401. Return True if credentials were renewed
        and the request is worth retrying (Vertex's short-lived tokens)."""
        return False

    # -- shared plumbing ------------------------------------------------------
    def _post(self, url: str, body: dict, stream: bool, on_text, on_thought) -> dict:
        """
        POST with retries. The retry RULES are the lesson:
          - retry 429 / 5xx / dropped connections / timeouts (transient);
          - never retry other 4xx (our bug: bad key, bad schema);
          - wait as long as the server asks (Retry-After header, or Gemini's
            RetryInfo in the body), else exponential backoff, capped;
          - in stream mode, never retry once text reached the user (a retry
            would print the answer twice);
          - read each error body ONCE (a response body is a stream: reading
            it twice gives you "" the second time).
        Every failure leaves as ProviderError carrying the server's message.
        """
        data = json.dumps(body).encode("utf-8")
        emitted = {"any": False}

        def _wrap(cb):
            if cb is None:
                return None

            def inner(delta):
                emitted["any"] = True
                cb(delta)
            return inner

        tried_refresh = False
        attempt = 0
        while True:
            headers = {"Content-Type": "application/json", **self.auth_headers()}
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                # Call through the MODULE attribute (urllib.request.urlopen),
                # never a `from ... import urlopen` copy: the offline tests
                # patch the module attribute.
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if stream:
                        return self.consume_stream(resp, _wrap(on_text), _wrap(on_thought))
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                err_body = _read_error_body(e)
                if e.code == 401 and not tried_refresh and self.refresh_auth():
                    tried_refresh = True
                    continue
                wait = self._retry_delay(e, err_body, attempt)
                if e.code in RETRYABLE_STATUS and attempt < self.max_retries \
                        and wait <= MAX_RETRY_SLEEP:
                    time.sleep(wait)
                    attempt += 1
                    continue
                # A server asking for a longer wait than we'd ever sit through
                # (a daily quota: "retry in 1h20m") fails NOW: retrying sooner
                # only gets the same answer, a minute later.
                suffix = " (after retries)" if attempt else ""
                raise ProviderError(f"HTTP {e.code} from {self.name}{suffix}: "
                                    f"{error_text(err_body)}", status=e.code) from e
            except ProviderError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError,
                    http.client.HTTPException) as e:
                if attempt < self.max_retries and not emitted["any"]:
                    time.sleep(min(self.retry_base_delay * (2 ** attempt), MAX_RETRY_SLEEP))
                    attempt += 1
                    continue
                raise ProviderError(
                    f"request to {self.name} failed after {attempt + 1} attempt(s): {e}"
                    f"{self._unreachable_hint()}") from e
            except Exception as e:
                raise ProviderError(f"request to {self.name} failed: {e}") from e

    def _retry_delay(self, e: urllib.error.HTTPError, err_body: str, attempt: int) -> float:
        """How long the server asked us to wait (uncapped: the caller gives up
        when it is too long), else exponential backoff."""
        headers = getattr(e, "headers", None) or {}
        retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
        # Gemini documents the wait inside the error body (google.rpc.RetryInfo)
        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s?', err_body)
        if m:
            return float(m.group(1))
        return min(self.retry_base_delay * (2 ** attempt), MAX_RETRY_SLEEP)

    def _unreachable_hint(self) -> str:
        """Extra words for 'could not connect' errors; codecs may specialize."""
        if self.base_url:
            return (f" (is the server at {self.base_url} running? A Colab "
                    f"runtime may have stopped, or its tunnel URL changed)")
        return ""

    @staticmethod
    def iter_sse(resp):
        """
        Split a Server-Sent Events stream into (event, data) pairs.

        SSE framing: lines `event: <name>` and `data: <payload>`; a blank
        line ends one event; lines starting with ':' are comments. Gemini
        and OpenAI send only data lines; Anthropic names every event.
        """
        event, data_lines = "", []
        for raw_line in resp:
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            line = line.rstrip("\r\n")
            if not line:
                if data_lines:
                    yield event, "\n".join(data_lines)
                event, data_lines = "", []
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                event = value
            elif field == "data":
                data_lines.append(value)
        if data_lines:
            yield event, "\n".join(data_lines)

    def _summary(self, contents: list, reply: dict) -> dict:
        """Provider-neutral one-liner data for /log (works for every codec)."""
        query = "?"
        for m in reversed(contents):
            ps = m.get("parts") or []
            if m.get("role") == "user" and ps:
                if "text" in ps[0]:
                    query = ps[0]["text"]
                elif "functionResponse" in ps[0]:
                    query = f"[{ps[0]['functionResponse'].get('name', '?')} results]"
                break
        return {"provider": self.name, "model": self.model, "query": query[:300],
                "calls": [c.get("name", "?") for c in reply.get("calls", [])],
                "text": (reply.get("text") or "")[:200],
                "finish": reply.get("finish", "")}


def error_text(body: str, limit: int = 400) -> str:
    """The human part of an error body: {"error": {"message": ...}} is what
    nearly every API sends, and the rest (links, quota ids) is noise on a
    terminal. Anything else is shown as it came, shortened."""
    try:
        err = json.loads(body)
        err = err[0] if isinstance(err, list) and err else err
        message = (err.get("error") or {}).get("message") if isinstance(err, dict) else None
        if isinstance(message, str) and message.strip():
            body = message
    except (ValueError, AttributeError):
        pass
    body = " ".join(body.split())
    return body if len(body) <= limit else body[:limit - 1] + "…"


def _read_error_body(e: urllib.error.HTTPError) -> str:
    """Read an HTTPError's body exactly once. It says exactly what to fix
    (bad key, unknown model, schema error), so it must reach the user."""
    try:
        return e.read().decode("utf-8", errors="replace")
    except Exception:
        return "<could not read error body>"
