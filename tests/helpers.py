"""
tests/helpers.py: the fakes every test file shares.

A rule I hold these to: a fake must not skip the path it is testing. The
scripted provider below replaces only the MODEL; the loop, the context
manager, the tools and the file system under test are always the real ones
(a temp directory, real Workspace, real Toolbox). My first teamwork tests
faked too much and passed while every real run failed.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

from smartness.ai.transcript import text_reply
from smartness.workspace import Workspace


def reply_text(text: str) -> dict:
    return text_reply(text)


def reply_call(name: str, args: dict, cid: str | None = None, text: str = "") -> dict:
    """A Reply carrying one tool call (and optional text)."""
    call = {"name": name, "args": args}
    fc = dict(call)
    if cid:
        call["id"] = fc["id"] = cid
    parts = ([{"text": text}] if text else []) + [{"functionCall": fc}]
    return {"text": text, "thoughts": "", "calls": [call], "finish": "STOP",
            "usage": {}, "raw": {}, "model_parts": parts}


class Scripted:
    """A provider that returns scripted Replies in order and records every
    call's keyword arguments. Past the script it answers "done"."""

    context_tokens = None   # no window: build_agent uses the default budget
    name, model, base_url, api_key = "scripted", "scripted-model", None, ""   # as a real Provider
    thinking_level, include_thoughts = None, False

    def describe(self) -> str:
        return f"provider={self.name} model={self.model}"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[dict] = []
        self.log: list = []

    def generate(self, **kw):
        self.seen.append(kw)
        nxt = self.replies.pop(0) if self.replies else reply_text("done")
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class TempWorkspace(unittest.TestCase):
    """A TestCase with a fresh, real workspace directory per test, and a
    fresh user dir (SMARTNESS_HOME) so no test reads or writes the real
    ~/.smartness: no personal AGENTS.md, skills or memory leak into tests."""

    def setUp(self):
        tmp, home = tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(home.cleanup)
        self.root = pathlib.Path(tmp.name).resolve()
        self.home = pathlib.Path(home.name).resolve()
        self.ws = Workspace(self.root)
        for var, value in (("SMARTNESS_HOME", self.home), ("SMARTNESS_SCRATCH", self.home / "scratch")):
            saved = os.environ.get(var)
            os.environ[var] = str(value)
            self.addCleanup(lambda v=var, s=saved: os.environ.pop(v, None) if s is None
                            else os.environ.__setitem__(v, s))


def assert_no_orphans(test: unittest.TestCase, contents: list) -> None:
    """The pairing rule: every functionResponse directly follows a model
    message carrying a functionCall, and the counts match."""
    for i, m in enumerate(contents):
        results = [p for p in m.get("parts", []) if "functionResponse" in p]
        if results:
            test.assertGreater(i, 0, "orphan functionResponse at index 0")
            calls = [p for p in contents[i - 1].get("parts", []) if "functionCall" in p]
            test.assertEqual(len(calls), len(results), f"unpaired results at index {i}")
        calls = [p for p in m.get("parts", []) if "functionCall" in p]
        if calls and i + 1 < len(contents):
            nxt = [p for p in contents[i + 1].get("parts", []) if "functionResponse" in p]
            test.assertEqual(len(nxt), len(calls), f"unanswered calls at index {i}")


# -- HTTP fakes (the provider calls urllib.request.urlopen via the module) ----
def patch_urlopen(**kw):
    return mock.patch.object(urllib.request, "urlopen", **kw)


def json_response(obj) -> io.BytesIO:
    return io.BytesIO(json.dumps(obj).encode())


def sse(events) -> io.BytesIO:
    """An SSE body. Each event is a dict (data line), a raw string (e.g.
    "[DONE]"), or a (name, dict) tuple for named events (Anthropic)."""
    out = []
    for e in events:
        if isinstance(e, tuple):
            out.append(f"event: {e[0]}\ndata: {json.dumps(e[1])}\n\n")
        else:
            out.append(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n")
    return io.BytesIO("".join(out).encode())


def http_error(code: int, body: bytes = b"", headers=None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, io.BytesIO(body))


USER_X = [{"role": "user", "parts": [{"text": "x"}]}]
