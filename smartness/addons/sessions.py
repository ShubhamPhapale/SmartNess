"""
addons/sessions.py: SESSIONS. Every conversation saved, append-only, as JSONL.

HOW REAL HARNESSES DO IT
------------------------
Claude Code writes ~/.claude/projects/<project>/<session-id>.jsonl, pi writes
~/.pi/agent/sessions/<project>/<timestamp>_<id>.jsonl, Codex writes rollout
JSONL files. Same idea everywhere: ONE JSON OBJECT PER LINE, appended as the
conversation happens. Why JSONL and not one JSON document:
  - appending a line is cheap and crash-safe: a killed process loses at most
    the line being written, never the whole file;
  - it streams: `tail -f` a session, grep it, replay it line by line;
  - history is never rewritten in place, so the file IS the audit log.

THE FORMAT (three entry types are enough to replay anything exactly)
--------------------------------------------------------------------
  {"type": "session", "version": 1, "id", "cwd", "created", "provider", "model"}
  {"type": "message", "ts", "message": <canonical message>}    one appended message
  {"type": "snapshot", "ts", "contents": [<all messages>]}      history was rewritten
                                                                 (compaction, rollback, /reset)
Replay = start empty; a message appends, a snapshot replaces. Opaque
provider state (thought signatures, signed thinking) is stored verbatim,
which is what makes a resumed tool-using session valid on the wire.

The add-on only LISTENS: the loop emits "history" events (core/agent.py),
this writes them down.

SEARCHING THE PAST: the agent gets a `recall` tool, so "what did we decide
about the cache last week?" works: it searches this project's saved
sessions for the words and returns short snippets with the session id (a
plain word search: no embeddings, no index, fast enough for thousands of
sessions). You get the same search as `/sessions <words>`. Only THIS
project's sessions are searched: one project's conversations never leak
into another's. Resuming swaps a saved history into the live
ContextManager and keeps appending to the same file.

Sessions live in the user dir, not the repo: they contain whatever the
tools printed, which can include file contents you'd never commit.
"""

from __future__ import annotations

import json
import pathlib
import time
import uuid

from ..core import READ, UI, Addon, Agent, Command, Tool, params, string
from ..resources import project_key, user_dir
from ..workspace import Workspace

LIST_LIMIT = 10
RECALL_LIMIT = 8      # snippets one recall returns
SNIPPET_CHARS = 240


def sessions_dir(root: pathlib.Path) -> pathlib.Path:
    return user_dir() / "sessions" / project_key(root)


def replay(path: pathlib.Path) -> list[dict]:
    """A session file -> its final canonical history."""
    contents: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue   # a torn last line from a crash: everything before it is intact
        if entry.get("type") == "message":
            contents.append(entry["message"])
        elif entry.get("type") == "snapshot":
            contents = entry["contents"]
    return contents


def message_texts(path: pathlib.Path):
    """(role, text) for every user/model text in a session file, in order."""
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            msg = json.loads(line).get("message") or {}
        except ValueError:
            continue
        for part in msg.get("parts") or []:
            if part.get("text") and not part.get("thought"):
                yield msg.get("role", "?"), part["text"]


def snippet(text: str, word: str) -> str:
    i = max(0, text.lower().find(word) - SNIPPET_CHARS // 3)
    cut = " ".join(text[i:i + SNIPPET_CHARS].split())
    return ("…" if i else "") + cut + ("…" if i + SNIPPET_CHARS < len(text) else "")


def first_prompt(path: pathlib.Path) -> str:
    """The first user text in a session, for /sessions listings."""
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        msg = entry.get("message") or {}
        if msg.get("role") == "user" and "text" in (msg.get("parts") or [{}])[0]:
            return msg["parts"][0]["text"]
    return "(empty)"


class Sessions(Addon):
    name = "sessions"
    delegable = False

    def __init__(self, workspace: Workspace, ui: UI | None = None):
        self.ui = ui or UI()
        self.dir = sessions_dir(workspace.root)
        self.cwd = str(workspace.root)
        self.id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.path = self.dir / f"{self.id}.jsonl"
        self.agent: Agent | None = None
        self._tools = [Tool(
            "recall", "Search this project's PAST conversations (saved sessions) for words. "
                      "Use it when the user refers to something discussed before. Returns "
                      "snippets with session ids, newest first.",
            params({"query": string("words to look for (all must appear in one message)")},
                   ["query"]),
            self.recall, READ)]

    def tools(self) -> list[Tool]:
        return self._tools

    def attach(self, agent: Agent) -> None:
        self.agent = agent
        agent.hooks.on("history", self._record)

    def commands(self) -> dict[str, Command]:
        return {"/sessions": Command("List earlier conversations, or add words to search them",
                                     self._list),
                "/resume": Command("Pick up an earlier conversation where you left off",
                                   self._resume_command, self._resume_options)}

    def _resume_options(self, arg: str) -> list[tuple[str, str]]:
        return [(str(i), f"{f.stem}  {first_prompt(f)[:60]}")
                for i, f in enumerate(self.saved()[:LIST_LIMIT], 1)]

    # -- writing -----------------------------------------------------------
    def _write(self, entry: dict) -> None:
        if not self.path.exists():   # created lazily: no file for an empty session
            self.dir.mkdir(parents=True, exist_ok=True)
            p = self.agent.provider if self.agent else None
            header = {"type": "session", "version": 1, "id": self.id, "cwd": self.cwd,
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "provider": getattr(p, "name", ""), "model": getattr(p, "model", "")}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _record(self, kind: str, data) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        if kind == "append":
            self._write({"type": "message", "ts": ts, "message": data})
        else:
            self._write({"type": "snapshot", "ts": ts, "contents": data})

    # -- reading -----------------------------------------------------------
    def saved(self) -> list[pathlib.Path]:
        """This project's sessions, newest first, excluding the live one."""
        if not self.dir.is_dir():
            return []
        files = sorted(self.dir.glob("*.jsonl"), reverse=True)
        return [f for f in files if f != self.path]

    def resume(self, path: pathlib.Path) -> int:
        """Load `path` into the live agent and keep appending to it."""
        self.agent.ctx.load(replay(path))
        self.path, self.id = path, path.stem
        return len(self.agent.ctx.contents)

    def resume_latest(self) -> pathlib.Path | None:
        saved = self.saved()
        if saved:
            self.resume(saved[0])
            return saved[0]
        return None

    def search(self, query: str) -> list[tuple[int, pathlib.Path, str, str]]:
        """(number for /resume, file, role, snippet) for messages containing
        every word of `query`, newest session first."""
        words = query.lower().split()
        hits = []
        for n, f in enumerate(self.saved(), 1):
            for role, text in message_texts(f):
                if words and all(w in text.lower() for w in words):
                    hits.append((n, f, role, snippet(text, words[0])))
        return hits

    def recall(self, args: dict) -> str:
        hits = self.search(str(args.get("query", "")))
        if not hits:
            return f"(no past conversation in this project mentions {args.get('query')!r})"
        lines = [f"[{f.stem}] {'user' if role == 'user' else 'assistant'}: {text}"
                 for _, f, role, text in hits[:RECALL_LIMIT]]
        more = len(hits) - RECALL_LIMIT
        return "\n".join(lines) + (f"\n…and {more} more matches" if more > 0 else "")

    def _list(self, arg: str) -> None:
        if arg.strip():
            hits = self.search(arg)
            if not hits:
                self.ui.say(f"(no session mentions {arg.strip()!r})")
            for n, f, role, text in hits[:LIST_LIMIT * 2]:
                self.ui.say(f"{n:2d}. {f.stem}  {role}: {text[:90]}")
            if hits:
                self.ui.say("(/resume N continues one)")
            return
        saved = self.saved()[:LIST_LIMIT]
        if not saved:
            self.ui.say("(no saved sessions for this project yet)")
        for i, f in enumerate(saved, 1):
            self.ui.say(f"{i:2d}. {f.stem}  {first_prompt(f)[:70]!r}")

    def _resume_command(self, arg: str) -> None:
        saved = self.saved()
        n = int(arg) if arg.strip().isdigit() else 1
        if not 1 <= n <= len(saved):
            self.ui.say(f"(no session {n}; /sessions lists {len(saved)})")
            return
        count = self.resume(saved[n - 1])
        self.ui.say(f"[resumed {saved[n - 1].stem}: {count} messages]")
