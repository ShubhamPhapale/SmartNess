"""
resources.py: WHERE a user customizes the harness, and how those files are read.

Real harnesses are made your own with plain files, not code changes. I use
the same layout pi (~/.pi/agent/) and Claude Code (~/.claude/) use: one
USER directory for everything personal, and an optional PROJECT directory
inside the repo for things that belong to that project.

  ~/.smartness/                      (override with SMARTNESS_HOME)
    .env                              your keys and model settings (config.py)
    AGENTS.md                         instructions for every project
    skills/<name>/SKILL.md            skills: loaded on demand
    prompts/<name>.md                 prompt templates: /name in the REPL
    extensions/<name>.py              your own add-ons, loaded at startup
    sessions/<project>/<id>.jsonl     every conversation, append-only
    memory/<project>/                 long-term memory: an index + one file per fact
    teams/<project>/                  what /team builds (addons/teamwork.py)

  <project>/.smartness/              the same skills/, prompts/, extensions/
  <project>/AGENTS.md or CLAUDE.md    project instructions (any parent dir too;
                                      subfolders' files load when first touched)
  <system temp>/smartness-<uid>/      per-session scratchpads (SMARTNESS_SCRATCH)

This module only FINDS and PARSES these files. What each kind means lives
in its add-on (addons/context_files.py, skills.py, templates.py, sessions.py,
memory.py, scratchpad.py) and in extensions.py.
"""

from __future__ import annotations

import os
import pathlib
import re


def user_dir() -> pathlib.Path:
    """~/.smartness, or SMARTNESS_HOME (tests point this at a temp dir)."""
    return pathlib.Path(os.environ.get("SMARTNESS_HOME") or pathlib.Path.home() / ".smartness")


def project_dir(root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(root) / ".smartness"


def resource_dirs(root: pathlib.Path, kind: str) -> list[pathlib.Path]:
    """[user dir, project dir] for one kind. Later entries win on name clashes,
    so a project can override a personal skill or template of the same name."""
    return [user_dir() / kind, project_dir(root) / kind]


def project_key(root: pathlib.Path) -> str:
    """A filesystem-safe folder name for one project (Claude Code does the
    same: /Users/me/app -> -Users-me-app)."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", str(pathlib.Path(root).resolve()))


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """
    `---\\nkey: value\\n---\\nbody` -> ({key: value}, body). The tiny YAML
    subset every skill/template format uses: one `key: value` per line.
    No frontmatter -> ({}, text).
    """
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta = {}
    for line in text[3:end].strip().splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[end + 4:].lstrip("\n")
