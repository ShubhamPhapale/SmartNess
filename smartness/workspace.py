"""
workspace.py: the JAIL every file-touching add-on is built on.

One object answers the three questions every file tool must ask before
touching a path, so no tool can forget one of them:

  1. Is it INSIDE the workspace?      resolve() follows symlinks, so `..`
                                      and links pointing outside are caught.
                                      (Or inside an EXTRA ROOT: see below.)
  2. Is it a SECRET?                  .env, keys, ~/.ssh ... (policy.py)
  3. May THIS agent WRITE it?         ownership: a teamwork worker may only
                                      write the files assigned to it.

WHY AN OBJECT AND NOT A GLOBAL
------------------------------
My first version kept the root in a module global and monkeypatched it for
tests and sandboxes. Every subagent shared it, so jailing a teamwork
worker to its project directory meant rebinding functions after the fact,
and one tool (`read`) quietly kept using the global: every sandboxed read
failed. Now the root is a constructor argument. A sandbox is just another
Workspace, a worker is a Workspace with `writable` set, and there is no
global to forget.

EXTRA ROOTS: one jail, more than one room
-----------------------------------------
Some folders outside the project are legitimately the agent's, like the
session scratchpad (addons/scratchpad.py). add_root() lets the file tools
reach them by ABSOLUTE path; relative paths still always mean the project.
They are private to the session, so ownership (check 3) never restricts
them, but the secret check still applies everywhere.

`Workspace` is not an add-on. It is a shared resource the Files, Shell and
Memory add-ons each receive (Dependency Inversion: they depend on this
small interface, not on each other).
"""

from __future__ import annotations

import os
import pathlib
import posixpath

from . import policy


class Workspace:
    def __init__(self, root: str | os.PathLike, writable=None):
        self.root = pathlib.Path(root).resolve()
        # None = everything is writable. Otherwise a set of workspace-relative
        # files/directories; "." means the whole workspace.
        self.writable = None if writable is None else {normalize(w) for w in writable}
        self.extra_roots: list[pathlib.Path] = []

    @classmethod
    def from_env(cls) -> "Workspace":
        """AGENT_WORKSPACE if set, else the current directory."""
        return cls(os.environ.get("AGENT_WORKSPACE") or os.getcwd())

    def with_writable(self, writable) -> "Workspace":
        """Same root, restricted writes (a teamwork worker's view)."""
        ws = Workspace(self.root, writable)
        ws.extra_roots = self.extra_roots
        return ws

    def add_root(self, path: str | os.PathLike) -> pathlib.Path:
        """Admit one more directory into the jail (absolute paths only)."""
        p = pathlib.Path(path).resolve()
        if p not in self.extra_roots:
            self.extra_roots.append(p)
        return p

    # -- the three checks --------------------------------------------------
    def path(self, rel: str) -> pathlib.Path:
        """Resolve `rel` inside the jail, or raise ValueError."""
        p = (self.root / (rel or "")).resolve()   # an absolute `rel` replaces the root
        if not (p.is_relative_to(self.root) or any(p.is_relative_to(r) for r in self.extra_roots)):
            raise ValueError(f"path escapes the workspace: {rel!r} (root={self.root})")
        return p

    def check_secret(self, p: pathlib.Path) -> None:
        why = policy.secret_reason(self.rel(p))
        if why:
            raise ValueError(f"refused by policy: {why}. Secret files are never read or "
                             f"written by tools (policy.py:SECRET_FILE_PATTERNS)")

    def check_writable(self, p: pathlib.Path) -> None:
        if self.writable is None or not self.in_project(p):   # extra roots: always private
            return
        rel = self.rel(p)
        if not any(o == "." or rel == o or rel.startswith(o + "/") for o in self.writable):
            raise ValueError(f"file ownership: {rel!r} is not assigned to this agent. "
                             f"Writable: {sorted(self.writable)}")

    # -- helpers -------------------------------------------------------------
    def rel(self, p: pathlib.Path) -> str:
        """How a path is shown: relative inside the project, absolute in an extra root."""
        p = p.resolve()
        return (p.relative_to(self.root).as_posix() or ".") if self.in_project(p) else p.as_posix()

    def contains(self, p: pathlib.Path) -> bool:
        """Inside the jail: the project or an extra root."""
        p = p.resolve()
        return p.is_relative_to(self.root) or any(p.is_relative_to(r) for r in self.extra_roots)

    def in_project(self, p: pathlib.Path) -> bool:
        return p.resolve().is_relative_to(self.root)


def normalize(entry: str) -> str:
    """A workspace-relative entry in canonical form: './src/' -> 'src',
    '' or '.' -> '.' (which means the whole workspace)."""
    n = posixpath.normpath((entry or ".").replace("\\", "/")).rstrip("/")
    return n or "."


def is_binary(p: pathlib.Path) -> bool:
    """A NUL byte in the first 8 KB means binary. Showing it as text is
    garbage for the model; EDITING it silently corrupts the file."""
    try:
        with p.open("rb") as f:
            return b"\x00" in f.read(8192)
    except OSError:
        return False
