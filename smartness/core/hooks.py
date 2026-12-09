"""
core/hooks.py: how add-ons plug into the loop WITHOUT editing it.

THE PROBLEM
-----------
Every feature I wanted (a terminal trace, approvals, plan mode, a team
progress log, a future web UI) needed something from the agent loop. If
each one is an `if` inside core/agent.py, the loop grows forever and every
new harness (computer use, an embedded helper) has to fork it.

THE FIX: the loop announces what happens, and add-ons subscribe. Three
kinds of hook cover everything I needed, each with a different contract:

  WATCH      emit(hook, **data)          every handler runs; returns nothing
             e.g. "tool_end" -> the terminal prints the result
  VETO       first(hook, *args)          handlers run in order; the first
                                         non-None answer wins and stops the rest
             e.g. "before_tool" -> plan mode answers "not allowed", or the
                  approval prompt answers "DENIED by user"
  TRANSFORM  reduce(hook, value, *args)  each handler receives the previous
                                         handler's output (a pipeline)
             e.g. "tools" -> plan mode hides every tool that is not read-only
                  "system" -> plan mode appends its instructions
                  "tool_result" (result, tool, args) -> context files attach
                  a subfolder's AGENTS.md to the first result that touches it

This is the Open/Closed principle in practice: the loop is closed for
modification, open for extension. It is also Dependency Inversion: the
loop depends on "something may be listening", never on a terminal.

EVENTS THE LOOP EMITS (core/agent.py), in order
-----------------------------------------------
  run_start(task)                       a new user task begins
  turn_start(step)                      about to call the model
  text_delta(step, delta)               streamed answer text
  thought_delta(step, delta)            streamed reasoning summary
  reply(step, reply, streamed)          the full Reply arrived
  tool_start(step, name, args)          about to run a tool
  tool_end(step, name, args, result)    the tool returned (or was refused)
  notice(kind, message)                 context, guard, provider and stop notes
  history(kind, data)                   history changed: "append" a message, or
                                        "replace" all of it (compaction, rollback)
  run_end(answer)                       the task finished
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable


# Every WATCH event the loop emits (front ends like --json subscribe to all).
EVENTS = ("run_start", "turn_start", "text_delta", "thought_delta", "reply",
          "tool_start", "tool_end", "notice", "history", "run_end")


class Hooks:
    """A tiny event bus with the three contracts above."""

    def __init__(self):
        self._handlers: dict[str, list[Callable]] = defaultdict(list)

    # The hook name is positional-only (the `/`): event data may itself
    # contain a `name` key (tool_start(name=...)), and must never collide.
    def on(self, hook: str, fn: Callable, /) -> Callable:
        """Subscribe `fn` to `hook`. Returns `fn`, so it works as a decorator."""
        self._handlers[hook].append(fn)
        return fn

    def off(self, hook: str, fn: Callable, /) -> None:
        """Unsubscribe (used by tests and by add-ons with a limited lifetime)."""
        if fn in self._handlers.get(hook, []):
            self._handlers[hook].remove(fn)

    def emit(self, hook: str, /, **data: Any) -> None:
        """WATCH: notify everyone. A broken observer must never break the
        agent, so observer exceptions are swallowed here, on purpose."""
        for fn in list(self._handlers.get(hook, [])):
            try:
                fn(**data)
            except Exception:
                pass

    def first(self, hook: str, /, *args: Any) -> Any:
        """VETO: the first non-None answer wins. Exceptions propagate: a
        gate that crashes must not silently let a call through."""
        for fn in list(self._handlers.get(hook, [])):
            answer = fn(*args)
            if answer is not None:
                return answer
        return None

    def reduce(self, hook: str, value: Any, /, *args: Any) -> Any:
        """TRANSFORM: pipe `value` through every handler in order."""
        for fn in list(self._handlers.get(hook, [])):
            value = fn(value, *args)
        return value
