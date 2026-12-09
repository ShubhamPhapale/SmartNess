"""
core/context.py: CONTEXT MANAGEMENT. The #1 thing separating toys from Claude Code.

THE PROBLEM
-----------
Every LLM turn sends the ENTIRE conversation (all prior user messages, model
messages, tool outputs). Context windows are finite: 1M tokens for Gemini,
often 8k to 128k for a local or Colab model. One `read` of a big file is
thousands of tokens, and tool outputs accumulate fast.

REAL HARNESSES DO 4 THINGS (Cursor + Claude Code both do these):
  1. TRACK usage      count tokens per turn (providers report usage).
  2. BUDGET + TRIM    keep history under N tokens: drop/compact oldest first,
                      NEVER drop the first message or the live request.
  3. COMPACT          when full, ask the model to SUMMARIZE old turns into a
                      short memo, then replace them with [memo]. Claude Code's
                      `/compact` is exactly this.
  4. SHAPE inputs     cap individual tool outputs (sized to the budget here),
                      skip binaries, prefer offsets (addons/files.py).

THE ORDER OF ESCALATION (compact_if_needed)
-------------------------------------------
  a. summarize old turns into a memo      (lossy but meaningful)
  b. sliding-window trim down to keep_last (the comfortable floor)
  c. BUDGET BEATS FLOOR: drop whole call/result pairs below the floor
  d. shrink the largest tool results in place (the pair survives, its
     content is cut and marked)
The floor (`keep_last`) is a PREFERENCE; the budget is a HARD LIMIT. At 1M
tokens you never reach (c); with an 8k local model you reach it in a few
steps, and a provider that overflows either 400s or (Ollama) silently cuts
the FRONT of the prompt, which deletes the system prompt. I learned this
one the hard way: my first version refused to trim below the floor, so
small models overflowed while the budget check happily said "can't help".

PAIR SAFETY (the pairing rule from ai/transcript.py)
----------------------------------------------------
Every functionCall must keep its functionResponse right after it, and no
functionResponse may lose its call. Every removal path below drops a call
message TOGETHER with its result message.

TOKEN COUNTING NOTE
-------------------
Production uses the model's tokenizer or a countTokens endpoint. We estimate
len(text)/4 over everything that rides to the API: good enough to learn the
MECHANICS, and it keeps us dependency-free.
"""

from __future__ import annotations

import copy

from ..ai.transcript import TOOL_RESULT_MAX_CHARS, function_response_part

# Compaction framing (TASK_MARKER-style: the memo is CONTEXT, not a request).
COMPACT_INSTRUCTION = (
    "Summarize this earlier conversation into a compact memo for continuity. "
    "Include: the original goal(s), actions taken with key file:line facts, "
    "and any open items. Be terse (under 200 words). Output ONLY the memo.\n\n"
    "CONVERSATION TO SUMMARIZE:\n"
)
MEMO_PREFIX = "[earlier conversation summarized for continuity]\n"
SHRINK_MARK = "\n...[truncated by context budget]"
MIN_RESULT_CHARS = 200  # step (d) never shrinks a result below this


def estimate_tokens_for_contents(contents: list) -> int:
    """Rough token estimate: ~4 chars per token over everything that rides
    to the API: text, tool payloads, and opaque signature blobs."""
    chars = 0
    for msg in contents:
        for part in msg.get("parts", []):
            if "text" in part:
                chars += len(part["text"])
            if part.get("thoughtSignature"):
                chars += len(part["thoughtSignature"])
            if "extra" in part:
                chars += len(str(part["extra"]))
            if "functionCall" in part:
                chars += len(str(part["functionCall"]))
            if "functionResponse" in part:
                chars += len(str(part["functionResponse"]))
    return chars // 4


def history_budget(context_window: int, max_output_tokens: int,
                   fixed_overhead_tokens: int, safety: float = 0.9) -> int:
    """
    How many tokens HISTORY may use: the model's window minus the reply cap
    minus what is sent every turn anyway (system prompt + tool schemas),
    with a safety margin because our estimate is rough.
    Example: Gemini 1,048,576 - 32,768 - ~3,000 -> ~911k. An 8k local model
    with a 1k reply cap leaves ~3.6k for history: (c) and (d) matter there.
    """
    return max(1024, int((context_window - max_output_tokens - fixed_overhead_tokens) * safety))


class ContextManager:
    """
    Owns the canonical `contents` list sent to the provider each turn
    (layout: ai/transcript.py).

    Methods:
      add_user_text / add_model / add_tool_results    append helpers
      get() -> contents   tokens() -> estimate   record_usage(usage)
      compact_if_needed() -> log string           force_compact() -> /compact
      pop_last() (rollback)   load(contents) (resume a saved session)

    CHANGE NOTIFICATIONS: every change to history goes through `listener`
    (kind, data): ("append", message) for a new message, ("replace",
    contents) when history is rewritten (compaction, trim, rollback, reset).
    The Agent forwards these as "history" events; addons/sessions.py turns
    them into an append-only JSONL file. Two kinds are enough to replay
    any session exactly.
    """

    def __init__(self, max_tokens: int = 900_000, keep_last: int = 20, client=None):
        # max_tokens: budget for HISTORY (see history_budget), not the window.
        self.max_tokens = max_tokens
        # keep_last: the comfortable floor of recent messages (a preference).
        self.keep_last = keep_last
        # client: the provider used to write compaction memos. None -> trim only
        # (disposable subagent contexts run without one).
        self.client = client
        self.contents: list[dict] = []
        self.total_in = 0        # cumulative input tokens reported by the provider
        self.total_out = 0       # cumulative output tokens
        self.total_thoughts = 0  # cumulative THINKING tokens (reported even when
                                 # summaries are not requested)
        self.total_cached = 0    # cumulative input tokens served from a cache
        self.listener = None     # callable(kind, data), see the class docstring

    def _notify(self, kind: str, data) -> None:
        if self.listener is not None:
            self.listener(kind, data)

    def _append(self, message: dict) -> None:
        self.contents.append(message)
        self._notify("append", message)

    # -- append helpers ---------------------------------------------------------
    def add_user_text(self, text: str):
        self._append({"role": "user", "parts": [{"text": text}]})

    def add_model(self, text: str, calls: list[dict], model_parts: list[dict] | None = None):
        """
        Append a model turn. Prefers the verbatim `model_parts` from the codec:
        providers attach opaque reasoning state (Gemini thoughtSignature,
        Anthropic signed thinking) that must go back unchanged.
        `text`/`calls` are the fallback for hand-built messages.
        """
        if model_parts is not None:
            if model_parts:  # an empty reply stores nothing
                self._append({"role": "model", "parts": copy.deepcopy(model_parts)})
            return
        parts: list[dict] = []
        if text:
            parts.append({"text": text})
        for c in calls:
            fc: dict = {"name": c["name"], "args": c["args"]}
            if c.get("id"):
                fc["id"] = c["id"]
            part: dict = {"functionCall": fc}
            if c.get("thoughtSignature") is not None:
                part["thoughtSignature"] = c["thoughtSignature"]  # on the PART
            parts.append(part)
        if parts:
            self._append({"role": "model", "parts": parts})

    def result_cap(self) -> int:
        """Max chars for ONE tool result: about a quarter of the history
        budget (budget tokens * 4 chars / 4), never more than the global cap."""
        return max(1000, min(TOOL_RESULT_MAX_CHARS, self.max_tokens))

    def add_tool_results(self, results: list[tuple]):
        """
        results: [(tool_name, output_str) or (tool_name, output_str, call_id)]
        Packs ALL results of one turn into ONE user message, in call order:
        Gemini pairs by position; the id (when the provider gave one) lets
        OpenAI/Anthropic pair by id.
        """
        cap = self.result_cap()
        parts = [function_response_part(r[0], r[1], r[2] if len(r) > 2 else None,
                                        max_chars=cap)
                 for r in results]
        self._append({"role": "user", "parts": parts})

    # -- accounting -------------------------------------------------------------
    def record_usage(self, usage: dict):
        """Accumulate the codec-normalized usage (transcript.empty_usage keys)."""
        usage = usage or {}
        self.total_in += int(usage.get("input_tokens", 0) or 0)
        self.total_out += int(usage.get("output_tokens", 0) or 0)
        self.total_thoughts += int(usage.get("thought_tokens", 0) or 0)
        self.total_cached += int(usage.get("cached_tokens", 0) or 0)

    def tokens(self) -> int:
        return estimate_tokens_for_contents(self.contents)

    def get(self) -> list:
        return self.contents

    def reset(self):
        self.contents = []
        self._notify("replace", self.contents)

    def pop_last(self) -> None:
        """Roll back the newest message (a failed first model call)."""
        if self.contents:
            self.contents.pop()
            self._notify("replace", self.contents)

    def load(self, contents: list) -> None:
        """Adopt a saved history (resume). No notification: it is already saved."""
        self.contents = copy.deepcopy(contents)

    # -- compaction + trim ----------------------------------------------------
    def compact_if_needed(self) -> str:
        """
        Over budget -> escalate (a)..(d) until under budget (module docstring).
        Returns a log string ("" if nothing was needed). The loop calls this
        before the first step and after every tool step.
        """
        if self.tokens() <= self.max_tokens:
            return ""
        notes = []
        # (a) summarize: protect keep_last messages, or (small window, where
        # the floor itself is too big) protect the newer half.
        if self.client is not None and len(self.contents) > 3:
            keep = (self.keep_last if len(self.contents) > self.keep_last + 1
                    else max(2, len(self.contents) // 2))
            notes.append(self._summarize_old_turns(keep))
        # (b) sliding window down to the floor
        if self.tokens() > self.max_tokens:
            notes.append(self._trim_oldest())
        # (c) + (d) the budget beats the floor
        if self.tokens() > self.max_tokens:
            notes.append(self._enforce_budget())
        note = "".join(n for n in notes if n)
        if note:
            self._notify("replace", self.contents)
        return note

    def force_compact(self, keep_last: int = 6) -> str:
        """
        Manual /compact (Claude Code style): summarize now, regardless of
        budget. Protects only the most recent `keep_last` messages (the
        active exchange). No client -> trim fallback.
        """
        if self.client is None or len(self.contents) <= keep_last + 1:
            note = self._trim_oldest()
        else:
            note = self._summarize_old_turns(keep_last) or self._trim_oldest()
        if note:
            self._notify("replace", self.contents)
        return note

    def _summarize_old_turns(self, keep_last: int) -> str:
        """
        (a) Replace old turns with ONE LLM-written memo message.
        The summarize call is a fresh 1-turn generate (no tools, no loop), so
        it can't re-enter compaction (recursion guard by design).
        Returns "" on failure (the caller falls through to trimming).
        """
        try:
            k = self._split_point(keep_last)
            old, kept = self.contents[:k], self.contents[k:]
            if not old:
                return ""
            reply = self.client.generate(
                contents=[{"role": "user",
                           "parts": [{"text": COMPACT_INSTRUCTION + self._render_for_summary(old)}]}],
                # The one call that must NOT be truncated (a cut memo means
                # falling back to raw trim). Thought tokens share this cap, so
                # it is generous, but never above the provider's own cap (a
                # small local server would reject 16k).
                max_tokens=min(16384, int(getattr(self.client, "max_tokens", 16384) or 16384)),
                thinking_level="high",
            )
            self.record_usage(reply.get("usage", {}))
            memo = (reply.get("text") or "").strip()
            if not memo:
                return ""
            self.contents = [{"role": "user", "parts": [{"text": MEMO_PREFIX + memo}]}] + kept
            return (f"[context] compacted {len(old)} old turns into a memo, "
                    f"kept {len(kept)} recent; now ~{self.tokens()} tokens. ")
        except Exception:
            return ""  # silent fallback to trim

    def _split_point(self, keep_last: int) -> int:
        """Old/kept boundary, walked back so the kept region never BEGINS
        with a functionResponse whose call would be summarized away."""
        k = len(self.contents) - keep_last
        while 1 <= k < len(self.contents) and self._starts_with_function_response(self.contents[k]):
            k -= 1
        return max(k, 0)

    @staticmethod
    def _starts_with_function_response(msg: dict) -> bool:
        ps = msg.get("parts", [])
        return bool(ps) and "functionResponse" in ps[0]

    @staticmethod
    def _has_call(msg: dict) -> bool:
        return any("functionCall" in p for p in msg.get("parts", []))

    def _render_for_summary(self, old_turns: list) -> str:
        """Flat text view of old turns. Caps keep the summarize prompt small
        (one huge old read can't blow up the compaction call itself)."""
        lines = []
        for m in old_turns:
            for p in m.get("parts", []):
                if "text" in p and not p.get("thought"):
                    # thought summaries are reasoning scratch, not facts
                    lines.append(f"{m['role']}: {p['text'][:2000]}")
                if "functionCall" in p:
                    fc = p["functionCall"]
                    lines.append(f"model: [tool call] {fc.get('name')}({fc.get('args')})")
                if "functionResponse" in p:
                    fr = p["functionResponse"]
                    result = str(fr.get("response", {}).get("result", ""))
                    lines.append(f"tool result ({fr.get('name')}): {result[:500]}")
        return "\n".join(lines)

    def _trim_oldest(self) -> str:
        """
        (b) Sliding-window trim down to the keep_last floor. Never drops
        index 0 (the original task or the memo). Pair-safety is
        UNCONDITIONAL: an orphaned functionResponse left at index 1 is
        dropped even if that dips below the floor.
        """
        log = ""
        while self.tokens() > self.max_tokens and len(self.contents) > self.keep_last + 1:
            dropped = self.contents.pop(1)
            log += f"[context] trimmed 1 message (role={dropped.get('role')}). "
            if len(self.contents) > 1 and self._starts_with_function_response(self.contents[1]):
                orphan = self.contents.pop(1)
                name = orphan["parts"][0]["functionResponse"].get("name", "?")
                log += f"[context] dropped orphan functionResponse ({name}). "
        if log:
            log += f"now ~{self.tokens()} tokens (budget {self.max_tokens}). "
        return log

    def _units(self) -> list[list[int]]:
        """Group message indices into droppable UNITS: a model message that
        carries calls + the result message right after it form ONE unit."""
        units, i, n = [], 0, len(self.contents)
        while i < n:
            if (self._has_call(self.contents[i]) and i + 1 < n
                    and self._starts_with_function_response(self.contents[i + 1])):
                units.append([i, i + 1])
                i += 2
            else:
                units.append([i])
                i += 1
        return units

    def _live_request_index(self) -> int:
        """Index of the newest plain user text message (the live request)."""
        for i in range(len(self.contents) - 1, -1, -1):
            m = self.contents[i]
            if m.get("role") == "user" and not self._starts_with_function_response(m):
                return i
        return 0

    def _enforce_budget(self) -> str:
        """
        (c) Budget beats floor: drop whole units oldest-first, protecting the
        first message, the live request and the newest unit.
        (d) If still over: shrink the largest tool results in place, halving
        each time, never below MIN_RESULT_CHARS. The pair survives; the
        model sees the cut marker and can re-read with offset/limit.
        """
        log = ""
        live = self._live_request_index()
        while self.tokens() > self.max_tokens:
            units = self._units()
            protected = {0, live} | set(units[-1])
            victim = next((u for u in units if not (set(u) & protected)), None)
            if victim is None:
                break
            for idx in reversed(victim):
                self.contents.pop(idx)
            live -= len(victim) if victim[0] < live else 0
            log += f"[context] budget: dropped {len(victim)} message(s) below the floor. "
        shrunk = 0
        while self.tokens() > self.max_tokens:
            biggest = None
            for m in self.contents:
                for p in m.get("parts", []):
                    if "functionResponse" in p:
                        res = str(p["functionResponse"].get("response", {}).get("result", ""))
                        if len(res) > MIN_RESULT_CHARS + len(SHRINK_MARK) and (
                                biggest is None or len(res) > biggest[1]):
                            biggest = (p, len(res))
            if biggest is None:
                break
            part, size = biggest
            res = part["functionResponse"]["response"]["result"]
            body = res[:-len(SHRINK_MARK)] if res.endswith(SHRINK_MARK) else res
            part["functionResponse"]["response"]["result"] = \
                body[:max(MIN_RESULT_CHARS, len(body) // 2)] + SHRINK_MARK
            shrunk += 1
        if shrunk:
            log += f"[context] budget: shrank tool results {shrunk}x. "
        if self.tokens() > self.max_tokens:
            log += (f"[context] WARNING: still ~{self.tokens()} tokens over budget "
                    f"{self.max_tokens} (the live request alone is too big). ")
        elif log:
            log += f"now ~{self.tokens()} tokens. "
        return log
