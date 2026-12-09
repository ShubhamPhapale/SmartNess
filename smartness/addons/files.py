"""
addons/files.py: FILES. read, write, edit, glob, grep, search. Stdlib only.

The tools a coding agent lives in. Every one goes through the Workspace
jail (smartness/workspace.py), so no tool can skip a safety check.

THE TOOLS, AND THE IDEA EACH ONE TEACHES
----------------------------------------
  read    line-numbered, paged with offset/limit: the model cites file:line,
          and one huge file can't flood the context window
  write   whole-file create/overwrite (parent dirs created)
  edit    exact-string replacement that must match ONCE: surgical, and an
          ambiguous edit fails loudly instead of changing the wrong spot
          (the same contract Claude Code's Edit tool uses)
  glob    find files by pattern
  grep    regex over file contents, skipping secrets, binaries and huge files
  search  a REPO MAP (Aider's idea): every file with its top-level defs and
          line numbers. In a big repo the model can't grep everything; the
          map tells it WHAT is worth reading. Context selection beats
          context size. I use `ast` as a stdlib stand-in for tree-sitter.

`read_only=True` keeps only read/glob/grep/search: the read-only teamwork
roles use it, and so would any locked-down recipe (see presets.py).
"""

from __future__ import annotations

import ast
import fnmatch
import os
import pathlib
import re

from ..core import READ, WRITE, Addon, Tool, integer, params, string
from ..policy import secret_reason
from ..workspace import Workspace, is_binary

READ_DEFAULT_LIMIT = 200
GLOB_MAX = 100
GREP_MAX_HITS = 50
GREP_MAX_FILE_BYTES = 200_000
MAP_MAX_CHARS = 6000
SKIP_DIRS = {"__pycache__", "node_modules"}


class Files(Addon):
    name = "files"

    def __init__(self, workspace: Workspace, read_only: bool = False):
        self.ws = workspace
        self.read_only = read_only
        tools = [
            Tool("read", "Read a file with line numbers. Use offset/limit to page through large files.",
                 params({"path": string("Workspace-relative file path"),
                       "offset": integer("1-based start line"),
                       "limit": integer("Max lines to return")}, ["path"]), self.read, READ),
            Tool("glob", f"Find files by glob pattern, e.g. '**/*.py'. Max {GLOB_MAX} results.",
                 params({"pattern": string()}, ["pattern"]), self.glob, READ),
            Tool("grep", "Regex-search file contents. Returns file:line: text hits.",
                 params({"pattern": string("Regex"), "include": string("Filename glob, e.g. '*.py'"),
                       "path": string("Subdirectory to search")}, ["pattern"]), self.grep, READ),
            Tool("search", "Repo map: lists workspace files with their defs/classes and line "
                           "numbers. Use FIRST in big repos to see what's worth reading, then "
                           "read precisely.",
                 params({"query": string("Optional filter for file/symbol names")}, []), self.search, READ),
        ]
        if not read_only:
            tools[1:1] = [
                Tool("write", "Create or overwrite a whole file. Parent dirs are created.",
                     params({"path": string(), "content": string("Full file content")}, ["path", "content"]),
                     self.write, WRITE),
                Tool("edit", "Surgical exact-string replacement inside a file. old_string must "
                             "match exactly once.",
                     params({"path": string(), "old_string": string(), "new_string": string()},
                          ["path", "old_string", "new_string"]), self.edit, WRITE),
            ]
        self._tools = tools

    def tools(self) -> list[Tool]:
        return self._tools

    def prompt(self) -> str:
        lines = ["FILES",
                 "- Paths are relative to the workspace root. Find before you assume: in a big",
                 "  code project start with search (a map of the code), then glob or grep, then",
                 "  read just the part you need with offset and limit."]
        if not self.read_only:
            lines += [
                "- Read a file before changing it. For an existing file, prefer edit (one exact",
                "  replacement) over write (the whole file again).",
                "- Match what's there: the structure, naming and style of the surrounding code",
                "  or text. Add comments only where the code around them has some or the logic",
                "  isn't obvious.",
                "- Keep changes focused: fix the cause, not the symptom. Don't tidy or fix",
                "  unrelated things (mention them instead), and don't create files the task",
                "  doesn't need.",
                "- Never make a test pass by special-casing its inputs. If a test looks wrong,",
                "  say so."]
        lines.append("- Secret files (.env, keys) are off-limits by policy.")
        return "\n".join(lines)

    # -- executors: args dict -> string for the model ------------------------
    def read(self, args: dict) -> str:
        try:
            p = self.ws.path(args.get("path", ""))
            if not p.is_file():
                return f"ERROR: file not found: {args.get('path')!r}"
            self.ws.check_secret(p)
            if is_binary(p):
                return f"ERROR: {args.get('path')!r} is a binary file ({p.stat().st_size} bytes); not shown"
            offset = int(args.get("offset", 1) or 1)
            limit = int(args.get("limit", READ_DEFAULT_LIMIT) or READ_DEFAULT_LIMIT)
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, offset) - 1
            chunk = lines[start:start + limit]
            numbered = "\n".join(f"{start + i + 1:4d}: {line}" for i, line in enumerate(chunk))
            more = (f"\n... ({len(lines)} total lines, showing {start + 1}-{start + len(chunk)})"
                    if start + len(chunk) < len(lines) else "")
            return f"{self.ws.rel(p)} [{len(lines)} lines]:\n{numbered}{more}"
        except Exception as e:
            return f"ERROR read: {e}"

    def write(self, args: dict) -> str:
        try:
            if not args.get("path"):
                return "ERROR: 'path' is required"
            p = self.ws.path(args["path"])
            self.ws.check_secret(p)
            self.ws.check_writable(p)
            content = args.get("content", "")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"OK: wrote {len(content)} chars to {self.ws.rel(p)}"
        except Exception as e:
            return f"ERROR write: {e}"

    def edit(self, args: dict) -> str:
        try:
            p = self.ws.path(args.get("path", ""))
            old, new = args.get("old_string", ""), args.get("new_string", "")
            if not p.is_file():
                return f"ERROR: file not found: {args.get('path')!r}"
            self.ws.check_secret(p)
            self.ws.check_writable(p)
            if is_binary(p):
                return "ERROR: refusing to edit a binary file (it would be corrupted)"
            if old == "":
                return "ERROR: old_string must not be empty"
            text = p.read_text(encoding="utf-8")   # strict: never rewrite mojibake
            count = text.count(old)
            if count == 0:
                return "ERROR: old_string not found (check exact whitespace)"
            if count > 1:
                return f"ERROR: old_string matched {count} times; include more context"
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
            return f"OK: edited {self.ws.rel(p)} (1 replacement)"
        except UnicodeDecodeError:
            return "ERROR edit: file is not valid UTF-8 text; refusing to rewrite it"
        except Exception as e:
            return f"ERROR edit: {e}"

    def glob(self, args: dict) -> str:
        try:
            pattern = args.get("pattern", "")
            if not pattern:
                return "ERROR: 'pattern' is required"
            matches = []
            for p in sorted(self.ws.root.glob(pattern)):   # pathlib handles **
                if p.is_file() and self.ws.contains(p):    # links outside: skipped
                    matches.append(self.ws.rel(p))
                    if len(matches) >= GLOB_MAX:
                        break
            if not matches:
                return f"(no matches for {pattern!r})"
            return "\n".join(sorted(matches)) + f"\n[{len(matches)} match(es)]"
        except Exception as e:
            return f"ERROR glob: {e}"

    def grep(self, args: dict) -> str:
        try:
            pattern, include = args.get("pattern", ""), args.get("include", "*")
            if not pattern:
                return "ERROR: 'pattern' is required"
            rx = re.compile(pattern)
            sub = args.get("path", ".") or "."
            hits: list[str] = []
            for root, dirs, files in os.walk(self.ws.path(sub)):
                dirs[:] = [d for d in dirs if not d.startswith(".")]  # like real harnesses
                for f in files:
                    fp = pathlib.Path(root) / f
                    if not fnmatch.fnmatch(f, include) or not self.ws.contains(fp):
                        continue
                    rel = self.ws.rel(fp)
                    try:
                        if (secret_reason(rel) or fp.stat().st_size > GREP_MAX_FILE_BYTES
                                or is_binary(fp)):
                            continue
                        text = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    for i, line in enumerate(text.splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{rel}:{i}: {line[:300]}")
                            if len(hits) >= GREP_MAX_HITS:
                                return "\n".join(hits) + f"\n...[truncated at {GREP_MAX_HITS} hits]"
            return "\n".join(hits) if hits else f"(no matches for /{pattern}/ in {include})"
        except re.error as e:
            return f"ERROR: bad regex: {e}"
        except Exception as e:
            return f"ERROR grep: {e}"

    def search(self, args: dict) -> str:
        try:
            query = (args.get("query") or "").strip().lower()
            lines: list[str] = []
            for root, dirs, files in os.walk(self.ws.root):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
                for f in sorted(files):
                    fp = pathlib.Path(root) / f
                    entry = _map_entry(fp, self.ws.rel(fp))
                    if entry is None or (query and query not in entry.lower()):
                        continue   # the query filters the map (selection, not search)
                    lines.append(entry)
                    if sum(len(x) for x in lines) > MAP_MAX_CHARS:
                        lines.append("...[repo map truncated; narrow it with query]")
                        return "\n".join(lines)
            if not lines:
                return "(nothing in the workspace matches)"
            header = f"[repo map: {len(lines)} file(s)" + (f", filtered by {query!r}" if query else "") + "]"
            return header + "\n" + "\n".join(lines)
        except Exception as e:
            return f"ERROR search: {e}"


def _map_entry(fp: pathlib.Path, rel: str) -> str | None:
    """One repo-map line: python files list their defs, others their size."""
    if fp.suffix == ".py":
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
            syms = [(n.name, n.lineno) for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        except (SyntaxError, ValueError, OSError):
            syms = []
        return f"{rel} [{len(syms)} defs] " + ", ".join(f"{n}:{ln}" for n, ln in syms[:15])
    try:
        with fp.open("rb") as fh:
            return f"{rel} [{sum(1 for _ in fh)} lines]"
    except OSError:
        return None
