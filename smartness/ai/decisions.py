"""
ai/decisions.py: a DECISION MODEL. Not every model writes text.

Gemini Decision 1 (Google, November 2026) answers closed questions only:
yes/no, one of N options, or a score. It reads the input once and returns
CALIBRATED PROBABILITIES, generating no tokens at all. That makes it a
different tool from a chat model:

  chat model       "should I allow this?" -> writes an answer -> you parse it
  decision model   "should I allow this?" -> P(yes) = 0.07, in one pass

So it's cheap (input tokens only), fast (no decoding), and it can ask many
questions about the same input in ONE call (up to 1,000), which is how the
auto-mode reviewer uses it (addons/reviewer.py): several risk questions
about one proposed action, answered together.

THE WIRE FORMAT (Gemini Developer API, v1beta; not on Vertex)
  POST https://generativelanguage.googleapis.com/v1beta/decisions
  {"model": "gemini-decision-1",
   "input": "<shared context: text, or content blocks>",
   "questions": {"<key>": {"type": "noul", "instructions": "<question>"}}}
  -> {"answers": {"<key>": {"type": "noul", "noul": 0.03, "confidence": 0.97}},
      "usage": {"total_input_tokens": ..., "total_output_tokens": 0, ...}}

"noul" is Google's name for a yes/no question; `noul` in the answer is
P(yes), kept inside 0.01..0.99, so a threshold must sit inside that range.
There is no system field: rules go into the input itself.

It is NOT a Provider (core/agent.py can't chat with it), which is why it
gets its own small class with one method instead of a codec.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .provider import ProviderError, error_text

API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-1"


class GeminiDecisions:
    name = "gemini-decisions"

    def __init__(self, api_key: str, model: str = MODEL, base_url: str | None = None,
                 timeout: int = 15):
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.url = (base_url or API_URL).rstrip("/")
        self.last_usage: dict = {}
        self.calls = 0                                   # for /usage, like Provider
        self.used = {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0,
                     "cached_tokens": 0}

    def decide(self, text: str, questions: dict[str, str]) -> dict[str, float]:
        """P(yes) for each yes/no question about `text`, by key."""
        body = {"model": self.model, "input": text,
                "questions": {k: {"type": "noul", "instructions": q} for k, q in questions.items()}}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "x-goog-api-key": self.api_key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = error_text(e.read().decode("utf-8", "replace"), 300)
            raise ProviderError(f"{self.name}: HTTP {e.code}: {detail}", status=e.code) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            raise ProviderError(f"{self.name}: {e}") from None
        self.last_usage = raw.get("usage") or {}
        self.calls += 1
        self.used["input_tokens"] += int(self.last_usage.get("total_input_tokens", 0) or 0)
        answers = raw.get("answers") or {}
        missing = [k for k in questions if "noul" not in (answers.get(k) or {})]
        if missing:
            raise ProviderError(f"{self.name}: no answer for {missing}")
        return {k: float(answers[k]["noul"]) for k in questions}
