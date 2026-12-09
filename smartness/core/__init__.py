"""
smartness/core: LAYER 2, the agent itself. Depends only on smartness/ai.

  hooks.py    how add-ons plug in: watch / veto / transform
  tool.py     what a tool is (schema + run + effect) and the Toolbox
  context.py  token budget, compaction, pair-safe trimming
  agent.py    THE LOOP
  addon.py    the add-on contract, the UI port, build_agent()

Nothing in here prints, reads stdin, touches files or knows a vendor.
"""

from .addon import CORE_PROMPT, UI, Addon, Command, build_agent, compose_prompt, context_for
from .agent import TASK_MARKER, Agent
from .context import ContextManager, estimate_tokens_for_contents, history_budget
from .hooks import EVENTS, Hooks
from .tool import EFFECTS, EXEC, NETWORK, PERSIST, READ, WRITE, Tool, Toolbox, integer, params, string

__all__ = ["Agent", "TASK_MARKER", "ContextManager", "estimate_tokens_for_contents",
           "history_budget", "Hooks", "EVENTS", "Tool", "Toolbox", "EFFECTS", "READ", "WRITE",
           "EXEC", "NETWORK", "PERSIST", "string", "integer", "params", "Addon", "Command", "UI", "CORE_PROMPT",
           "build_agent", "compose_prompt", "context_for"]
