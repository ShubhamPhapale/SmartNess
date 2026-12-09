"""
render.py: how the loop's events LOOK in a terminal.

The loop never prints (core/agent.py); it emits events. This module turns
them into the screen you see, the way Claude Code and pi draw theirs:

  ────────────────────────────────────────────────
  ❯ why does the test fail?                       <- your line (tui.py)
  ✻ The test imports a name that was renamed...   <- thinking, dimmed
  ● read(tests/test_api.py)                       <- a tool call, as it starts
    ⎿  tests/test_api.py [42 lines]:              <- its result, shortened
       … +41 lines
  ● The test still imports `get_user`, which      <- the answer, with light
    was renamed to `fetch_user` in **api.py:12**.    markdown (bold, code, lists)
    4.2s · 9.3k in · 210 out                      <- one quiet footer per task

THREE TRICKS WORTH KNOWING
--------------------------
1. Stream first, style later. Waiting for a whole line before showing it
   feels slow, so raw text is printed the moment it arrives; when the line
   ends it is redrawn with its markdown styling (cursor up over the rows it
   wrapped into, clear, print the styled version).
2. Summarize, don't dump. A tool result can be thousands of lines; the
   screen shows two of them and a count. The model still sees the whole
   result, and /log shows the exact JSON.
3. Plain when not a terminal. Piped or captured output (--once in a
   script, the tests) gets the same structure with no escape codes and no
   rewriting, so it stays greppable.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import sys
import time

from .core import EVENTS, Agent

RESULT_LINES = 2          # lines of each tool result shown under the call
ARG_CHARS = 70            # how much of a tool's main argument the call line shows
SALIENT_ARGS = ("command", "path", "pattern", "query", "url", "task", "name", "action")


class Style:
    """ANSI SGR codes, or nothing at all when output is not a terminal."""

    def __init__(self, color: bool):
        self.color = color

    def _sgr(self, code: str, s: str) -> str:
        return f"\x1b[{code}m{s}\x1b[0m" if self.color and s else s

    def bold(self, s): return self._sgr("1", s)
    def dim(self, s): return self._sgr("2", s)
    def italic(self, s): return self._sgr("3", s)
    def red(self, s): return self._sgr("31", s)
    def green(self, s): return self._sgr("32", s)
    def yellow(self, s): return self._sgr("33", s)
    def cyan(self, s): return self._sgr("36", s)


def width() -> int:
    return max(40, shutil.get_terminal_size().columns)


def compact(n: int) -> str:
    """9321 -> 9.3k: numbers you can read at a glance."""
    for unit, size in (("M", 1_000_000), ("k", 1_000)):
        if n >= size:
            return f"{n / size:.1f}".rstrip("0").rstrip(".") + unit
    return str(n)


def short_args(args: dict) -> str:
    """The one argument that says what a call does: bash's command, read's
    path, a search's query. Chosen by argument name, never by tool name, so
    an extension's tools read just as well."""
    if not isinstance(args, dict) or not args:
        return ""
    picked = [str(args[k]) for k in SALIENT_ARGS if isinstance(args.get(k), (str, int)) and args[k] != ""]
    text = ", ".join(picked[:2]) if picked else json.dumps(args, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= ARG_CHARS else text[:ARG_CHARS - 1] + "…"


def banner(style: Style, version: str, provider, mode: str, root: pathlib.Path) -> str:
    """The welcome box. In a pipe, one plain line instead."""
    home = pathlib.Path.home()
    where = "~/" + str(root.relative_to(home)) if root.is_relative_to(home) and root != home else str(root)
    if root == home:
        where = "~"
    if not style.color:
        return f"SmartNess {version} · {provider.model} · {mode} mode · {where}"
    rows = [f"{style.cyan('✻')} {style.bold('SmartNess')} {style.dim(version)}",
            f"  {provider.model} {style.dim('·')} {mode} mode",
            f"  {style.dim(where)}"]
    inner = min(width() - 4, max(len(_visible(r)) for r in rows) + 2)
    line = "─" * (inner + 2)
    box = [style.dim(f"╭{line}╮")]
    box += [style.dim("│ ") + r + " " * (inner - len(_visible(r))) + style.dim(" │") for r in rows]
    box += [style.dim(f"╰{line}╯")]
    tips = style.dim("  /help commands · shift+tab mode · ctrl-c interrupt · ctrl-d exit")
    text = "\n".join(box) + "\n" + tips
    if root == home:
        text += "\n" + style.yellow("  ⚠ You're in your home folder: the agent can read and change "
                                    "everything here. Prefer starting it inside a project folder.")
    return text


def _visible(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


class Markdown:
    """Light markdown for a terminal: **bold**, `code`, # headings, bullets
    and ``` code blocks. Plain text passes through untouched."""

    def __init__(self, style: Style):
        self.style = style
        self.in_code = False

    def line(self, text: str) -> str:
        s = self.style
        if not s.color:
            return text
        if text.lstrip().startswith("```"):
            self.in_code = not self.in_code
            return s.dim(text)
        if self.in_code:
            return s.cyan(text)
        m = re.match(r"(#{1,6})\s+(.*)", text)
        if m:
            return s.bold(m.group(2))
        text = re.sub(r"^(\s*)[-*]\s+", r"\1• ", text)
        text = re.sub(r"`([^`]+)`", lambda m: s.cyan(m.group(1)), text)
        return re.sub(r"\*\*([^*]+)\*\*", lambda m: s.bold(m.group(1)), text)


class Renderer:
    """Draws the loop's events (core/hooks.py lists them). Every event first
    stops the spinner, so output never mixes with a spinner frame."""

    def __init__(self, agent: Agent, color: bool, spinner=None, out=None):
        self.agent, self.spinner = agent, spinner
        self.out = out   # None = whatever sys.stdout is at the moment of writing
        self.s = Style(color)
        self.md = Markdown(self.s)
        self.answer_open = False   # streaming an answer: `cur` holds its unfinished line
        self.thought_open = False
        self.cur = ""
        self.first_line = True
        for event in ("run_start", "turn_start", "text_delta", "thought_delta", "reply",
                      "tool_start", "tool_end", "notice", "run_end"):
            agent.hooks.on(event, lambda *a, _h=getattr(self, event), **k: (self._stop(), _h(*a, **k)))

    def _w(self, text: str) -> None:
        out = self.out or sys.stdout
        out.write(text)
        out.flush()

    def _stop(self) -> None:
        if self.spinner:
            self.spinner.stop()

    # -- events ----------------------------------------------------------------
    def run_start(self, task: str) -> None:
        c = self.agent.ctx
        self.t0, self.in0, self.out0 = time.monotonic(), c.total_in, c.total_out

    def turn_start(self, step: int) -> None:
        self.thought_buf, self.thought_mode, self.heads = "", None, 0
        self.thoughts_shown = False
        if self.spinner:
            self.spinner.start("Thinking")

    def thought_delta(self, step: int, delta: str) -> None:
        """
        Two kinds of reasoning arrive here. Gemini sends SUMMARIES made of
        headed paragraphs ("**Checking the loop**\n\nI am ..."): I show only
        the headings, one quiet line each, the way Claude Code shows one
        line per thinking step (/log keeps every word). Open models
        (reasoning_content, <think>) send raw reasoning with no headings:
        that streams dimmed, as it comes.
        """
        self.thoughts_shown = True
        self.thought_buf += delta
        if self.thought_mode is None:
            lead = self.thought_buf.lstrip()
            if lead in ("", "*"):
                return                         # too early to tell which kind
            self.thought_mode = "headings" if lead.startswith("**") else "stream"
            if self.thought_mode == "stream":
                delta = self.thought_buf
        if self.thought_mode == "stream":
            self._stream_thought(delta)
            return
        heads = re.findall(r"\*\*([^*\n]+)\*\*", self.thought_buf)
        for head in heads[self.heads:]:
            self._w(self.s.dim(self.s.italic("✻ " + head.strip())) + "\n")
        self.heads = len(heads)
        if self.spinner:                       # still thinking: keep the spinner going
            self.spinner.start("Thinking")

    def _stream_thought(self, delta: str) -> None:
        # A line break is written only when more thought follows it, so a
        # trailing "\n\n" in its own chunk can't leave a blank line behind.
        text = re.sub(r"\n\s*\n+", "\n", delta)
        if not self.thought_open:
            self.thought_open, self.thought_nl = True, False
            text = text.lstrip()
            self._w(self.s.dim("✻ "))
        core = text.rstrip()
        if core:
            self._w(("\n  " if self.thought_nl else "") +
                    self.s.dim(self.s.italic(core.replace("\n", "\n  "))))
            self.thought_nl = "\n" in text[len(core):]
        else:
            self.thought_nl = self.thought_nl or "\n" in text

    def text_delta(self, step: int, delta: str) -> None:
        if not self.answer_open:
            self._close_thought()
            self.answer_open, self.first_line, self.cur = True, True, ""
            self._w(self._bullet())
        pieces = delta.split("\n")
        for i, piece in enumerate(pieces):
            if i:                          # a line ended: redraw it styled
                self._finish_line()
                self._w("  ")
            self._w(piece)
            self.cur += piece

    def reply(self, step: int, reply: dict, streamed: bool) -> None:
        self._close_thought()
        if self.answer_open:
            self._finish_line(last=True)
            self.answer_open = False
            return
        thoughts = reply.get("thoughts", "").strip()
        if thoughts and not getattr(self, "thoughts_shown", False):   # not streamed: show now
            heads = re.findall(r"\*\*([^*\n]+)\*\*", thoughts) if thoughts.startswith("**") else []
            for line in heads or [thoughts.replace("\n", "\n  ")]:
                self._w(self.s.dim(self.s.italic("✻ " + line.strip())) + "\n")
        if reply.get("text"):
            lines = reply["text"].strip("\n").split("\n")
            body = "\n  ".join(self.md.line(l) for l in lines)
            self._w(f"{self._bullet()}{body}\n")

    def tool_start(self, step: int, name: str, args: dict) -> None:
        detail = short_args(args)
        self._w(f"{self.s.cyan('●')} {self.s.bold(name)}{self.s.dim('(' + detail + ')') if detail else ''}\n")
        if self.spinner:
            self.spinner.start("Running")

    def tool_end(self, step: int, name: str, args: dict, result: str) -> None:
        error = result.lstrip().startswith(("ERROR", "DENIED", "refused"))
        lines = [l for l in result.strip().splitlines() if l.strip()] or ["(no output)"]
        shown = [self._clip(l) for l in lines[:RESULT_LINES]]
        if len(lines) > RESULT_LINES:
            more = len(lines) - RESULT_LINES
            shown.append(f"… +{more} line{'s' if more > 1 else ''}")
        paint = self.s.red if error else self.s.dim
        self._w("".join(f"  {self.s.dim('⎿') if i == 0 else ' '}  {paint(l)}\n" for i, l in enumerate(shown)))

    def notice(self, kind: str, message: str) -> None:
        if kind in ("guard", "provider", "stop"):     # something went wrong: say it in yellow
            self._w(self.s.yellow(f"  ⚠ {message}") + "\n")
        else:                                         # routine (context trimmed, ...): quiet
            self._w(self.s.dim(f"  {message}") + "\n")

    def run_end(self, answer: str) -> None:
        c = self.agent.ctx
        took = time.monotonic() - getattr(self, "t0", time.monotonic())
        self._w(self.s.dim(f"  {took:.1f}s · {compact(c.total_in - getattr(self, 'in0', 0))} in · "
                           f"{compact(c.total_out - getattr(self, 'out0', 0))} out") + "\n")

    # -- helpers ---------------------------------------------------------------
    def _bullet(self) -> str:
        return f"{self.s.bold('●')} "

    def _clip(self, line: str) -> str:
        room = width() - 8
        return line if len(line) <= room else line[:room - 1] + "…"

    def _close_thought(self) -> None:
        if self.thought_open:
            self.thought_open = False
            self._w("\n")

    def _finish_line(self, last: bool = False) -> None:
        """Redraw the line just streamed, now styled (see trick 1)."""
        if self.s.color:
            rows = (2 + len(self.cur) - 1) // width() if self.cur else 0
            self._w((f"\x1b[{rows}A" if rows else "") + "\r\x1b[J" +
                    (self._bullet() if self.first_line else "  ") + self.md.line(self.cur))
        self._w("\n")
        self.cur, self.first_line = "", False


class JsonRenderer:
    """--json: every event as one JSON line on stdout. A program can drive
    SmartNess with nothing but a pipe, and see exactly what a front end sees."""

    def __init__(self, agent: Agent):
        for event in EVENTS:
            agent.hooks.on(event, lambda _e=event, **data: self.write(_e, data))

    @staticmethod
    def write(event: str, data: dict) -> None:
        print(json.dumps({"type": event, **data}, default=str, ensure_ascii=False), flush=True)
