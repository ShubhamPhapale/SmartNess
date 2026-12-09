"""
presets.py: LAYER 4, harnesses. A harness is a recipe: identity + add-ons.

ONE UNIVERSAL HARNESS, NOT ONE PER TASK
--------------------------------------
I first had a "coding", a "research" and an "assistant" preset. They were a
mistake: each was the same agent with a few tools taken away and a different
first sentence. A universal agent doesn't need to be told what kind of task
it is doing, because everything that would specialize it is already decided
somewhere better:
  which tool to use        the model, every step, from the task itself
  know-how for a task      skills: loaded when a task matches (skills.py)
  rules for this folder    AGENTS.md: a repo's rules, a notes folder's rules
  what it may do           the mode you pick: plan = read-only, default asks
And guessing a "task type" up front would be worse: one more model call, and
a wrong guess would silently change what the agent is allowed to do.
Permissions come from you, never from a classifier. (The auto-mode reviewer
is a model too, but it can only take permission away: addons/reviewer.py.)

So `universal` is the harness. The CLI builds it by default.

WHAT A NEW RECIPE IS FOR: a different PROGRAM on the same core
--------------------------------------------------------------
A recipe here is for when the capabilities themselves differ, usually when
SmartNess is embedded in something else (this is the SDK):

  def computer_use(provider, ui, workspace, mode="default", **kw):
      return build_agent(provider,
                         [Screen(), *personal(workspace, ui), Modes(ui, mode)],
                         COMPUTER_USE_IDENTITY, **kw)

  def docs_helper(provider, ui, workspace, **kw):        # a read-only bot in
      return build_agent(provider,                       # some other app: the
                         [Files(workspace, read_only=True)],  # narrow tool set
                         DOCS_IDENTITY, **kw)            # IS the point

Screen would be a new add-on whose tools (screenshot, click, type) declare
effect EXEC. Plan mode, approvals, the context budget, subagents, sessions,
streaming, the wire log and every provider then work for it with zero
changes, because none of them know what a "screen" is. (It could start as a
file in ~/.smartness/extensions; see extensions.py.)

Every recipe has the same signature, so the CLI and the evals can build any
of them by name: recipe(provider, ui, workspace, mode=..., **build_options).
"""

from __future__ import annotations

from .core import UI, Agent, build_agent
from .addons import (ContextFiles, Delegate, Files, Memory, Modes, Reviewer, Scratchpad,
                     Sessions, Shell, Skills, Teamwork, Templates, Web)
from .extensions import load_extensions
from .workspace import Workspace

# Who the agent is, and nothing else: one short paragraph, as in pi. How it
# behaves is the core prompt's job (core/addon.py), and how to use each tool
# is its add-on's, so a new recipe changes this and only this.
UNIVERSAL_IDENTITY = """\
You are SmartNess, an AI agent working in the user's folder (the workspace)
through tools. The folder may hold code, notes, documents or anything else:
read it to find out which. Help with whatever the user asks, from building
and fixing software to research, writing and organizing files."""


def personal(workspace: Workspace, ui: UI) -> list:
    """What makes ANY harness yours: AGENTS.md, skills, prompt templates,
    long-term memory, saved sessions and a scratchpad. Reuse it in every recipe."""
    return [ContextFiles(workspace), Skills(workspace, ui), Templates(workspace),
            Memory(workspace, ui), Sessions(workspace, ui), Scratchpad(workspace)]


def universal(provider, ui: UI, workspace: Workspace, mode: str = "default", **kw) -> Agent:
    """The harness: every capability, shaped by your files and your mode."""
    modes = Modes(ui, mode)
    return build_agent(provider, [
        Files(workspace), Shell(workspace), Web(), *personal(workspace, ui),
        Delegate(), Teamwork(ui), modes,
        Reviewer(ui, active=lambda: modes.mode == "auto", workspace=workspace),  # vetoes after modes
        *load_extensions(workspace, ui),
    ], UNIVERSAL_IDENTITY, **kw)


PRESETS = {"universal": universal}
