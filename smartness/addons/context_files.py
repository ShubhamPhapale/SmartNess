"""
addons/context_files.py: AGENTS.md. Standing instructions the user writes once.

THE CONVENTION (Codex, Cursor, pi, Claude Code with CLAUDE.md)
--------------------------------------------------------------
A plain markdown file of instructions ("run tests with pytest -q", "never
touch the migrations folder") that the harness puts into the system prompt
of EVERY session, so the user never repeats them. Where they are found:

  ~/.smartness/AGENTS.md            personal, every project
  /AGENTS.md ... <project>/AGENTS.md every directory from the filesystem
                                     root down to the workspace, in that
                                     order (a monorepo's root rules, then
                                     the package's own)
In each directory AGENTS.md wins and CLAUDE.md is the fallback, so a repo
set up for Claude Code works here unchanged.

NESTED FILES, LOADED WHEN THEY BECOME RELEVANT
----------------------------------------------
A big repo has rules for one corner: src/payments/AGENTS.md ("amounts are
integer cents"). Loading every nested file at startup would spend context on
folders the task never touches, and adding them to the system prompt later
would change it mid-session and break the prompt cache. So, like Claude Code
and Codex, I load them LAZILY: the first time a tool is called with a `path`
inside such a folder, that folder's file (and any between it and the root)
is attached to that tool's RESULT. History stays append-only, the system
prompt stays fixed, and the instructions arrive exactly when they apply.
The add-on keys off the `path` argument, never a tool name, so any tool
(an extension's too) that takes a path gets this for free.

ORDER IS THE CONFLICT RULE: general first, specific last. Models weigh what
comes later, and the prompt says so, so a project rule beats a personal one.

HOW THIS DIFFERS FROM MEMORY (addons/memory.py)
-----------------------------------------------
AGENTS.md is written by the USER and is meant as instructions. Memory is
written by the AGENT, so it is framed as notes and never as orders. Same
mechanism (a file in the prompt), different trust level.

The files are read ONCE, when the agent is built: the system prompt must
stay byte-identical for the whole session, or prompt caching breaks
(see ai/provider.py, PROMPT CACHING).
"""

from __future__ import annotations

import pathlib

from ..core import Addon, Agent, Tool
from ..resources import user_dir
from ..workspace import Workspace

CONTEXT_FILE_NAMES = ("AGENTS.md", "CLAUDE.md")   # first match per directory wins
MAX_FILE_CHARS = 20_000


def context_file_in(directory: pathlib.Path) -> pathlib.Path | None:
    for name in CONTEXT_FILE_NAMES:
        if (directory / name).is_file():
            return directory / name
    return None


def read_capped(path: pathlib.Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS] + f"\n...[truncated at {MAX_FILE_CHARS} chars]"
    return text


def find_context_files(root: pathlib.Path) -> list[pathlib.Path]:
    """The global file, then one file per directory from / down to `root`."""
    found = []
    personal = user_dir() / "AGENTS.md"
    if personal.is_file():
        found.append(personal)
    root = pathlib.Path(root).resolve()
    for directory in [*reversed(root.parents), root]:
        f = context_file_in(directory)
        if f:
            found.append(f)
    return found


class ContextFiles(Addon):
    name = "context_files"

    def __init__(self, workspace: Workspace):
        self.root = workspace.root
        self.files = find_context_files(workspace.root)
        self.nested_loaded: set[pathlib.Path] = set()   # once per session each

    def attach(self, agent: Agent) -> None:
        agent.hooks.on("tool_result", self._attach_nested)

    def prompt(self) -> str:
        sections = []
        for path in self.files:
            text = read_capped(path)
            if text:
                sections.append(f"## {path}\n{text}")
        if not sections:
            return ""
        return ("PROJECT INSTRUCTIONS\n"
                "The user wrote these AGENTS.md files: follow them. They go from general to "
                "specific, and on a conflict the later one wins. What the user says in this "
                "conversation wins over all of them.\n\n"
                + "\n\n".join(sections))

    def _attach_nested(self, result: str, tool: Tool, args: dict) -> str:
        """TRANSFORM tool_result: prepend AGENTS.md files of subfolders the
        call touched for the first time (prepended, so a long result's
        truncation can never cut them off)."""
        target = args.get("path")
        if not isinstance(target, str) or not target:
            return result
        p = (self.root / target).resolve()
        if not p.is_relative_to(self.root) or p == self.root:
            return result
        folder = p if p.is_dir() else p.parent
        chain = [d for d in [folder, *folder.parents] if d.is_relative_to(self.root) and d != self.root]
        notes = []
        for d in reversed(chain):                      # general to specific
            f = context_file_in(d)
            if f is None or f in self.nested_loaded:
                continue
            self.nested_loaded.add(f)
            text = read_capped(f)
            if text:
                rel = d.relative_to(self.root).as_posix()
                notes.append(f"[{rel}/{f.name}: instructions for files under {rel}/, "
                             f"follow them]\n{text}")
        return "\n\n".join(notes + [result]) if notes else result
