"""
extensions.py: YOUR OWN ADD-ONS, loaded at startup without touching this repo.

This is the pi idea ("adapt the harness to your workflow, not the other way
around") in its smallest form. Drop a Python file into ~/.smartness/extensions/:

  # ~/.smartness/extensions/todo.py
  from smartness.core import Addon, Tool, WRITE, params, string

  class Todo(Addon):
      name = "todo"
      def tools(self):
          return [Tool("todo_add", "Append a line to TODO.md", params(...), self.add, WRITE)]
      ...

  def setup(workspace, ui):          # the one required function
      return Todo()                  # an Addon, or a list of them

(the README has this example complete; a test runs it) and every preset
gets it: its tools, prompt section, /commands and hooks,
with approvals, plan mode and subagents working for it automatically (that
is what declaring an honest effect buys). Sub-agents, plan mode and agent
teams in this repo are written exactly this way; they just ship built in.

WHY ONLY THE USER DIRECTORY (and never <project>/.smartness/extensions)
-----------------------------------------------------------------------
An extension is code that runs with your permissions the moment the harness
starts. If a project could ship one, cloning a stranger's repo and running
`smartness` in it would execute their code before you typed anything. So
projects may ship DATA (skills, prompt templates, AGENTS.md), which the model
reads under the usual guards, and only YOU install CODE.

A broken extension is reported and skipped: one bad file must not stop the
harness from starting.
"""

from __future__ import annotations

import importlib.util

from .core import UI, Addon
from .resources import user_dir
from .workspace import Workspace


def load_extensions(workspace: Workspace, ui: UI) -> list[Addon]:
    addons: list[Addon] = []
    folder = user_dir() / "extensions"
    for path in sorted(folder.glob("*.py")) if folder.is_dir() else []:
        try:
            spec = importlib.util.spec_from_file_location(f"smartness_ext_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            made = module.setup(workspace, ui)
            made = made if isinstance(made, list) else [made]
            if not all(isinstance(a, Addon) for a in made):
                raise TypeError("setup() must return an Addon or a list of Addons")
            addons.extend(made)
        except Exception as e:
            ui.say(f"[extension] skipped {path.name}: {type(e).__name__}: {e}")
    return addons
