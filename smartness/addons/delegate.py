"""
addons/delegate.py: SUBAGENTS. A tool whose executor runs ANOTHER agent loop.

THE CONCEPT (how Claude Code's Task tool and Cursor's subagents work)
---------------------------------------------------------------------
A "handoff" is not a new primitive. It is an ordinary tool whose run():
  1. builds a CHILD Agent with a fresh context,
  2. gives it a narrow prompt and read-only tools,
  3. runs the child loop to completion,
  4. returns ONLY the child's final summary as the tool result.

WHY IT MATTERS: context pollution, solved by design
---------------------------------------------------
Without a handoff, every file the agent reads stays in the parent's
history forever. With one, the child's 10k tokens of reading live and die
in the child's disposable context; the parent receives a 200-token summary.

SAFETY (mechanism, not prompt)
------------------------------
* READ-ONLY by effect: the child gets only the parent's tools whose effect
  is READ, so it can look but never change anything.
* NO RECURSION: this add-on is not `delegable`, so `delegate` is never in
  the child's toolbox. The loop cannot call itself endlessly.
* PAIRING: a child failure becomes an error RESULT, never an exception
  that would leave the parent's call unanswered.
"""

from __future__ import annotations

from ..core import READ, Addon, Agent, Tool, Toolbox, context_for, params, string

DELEGATION_SUFFIX = (
    "\n\nDELEGATION MODE\n"
    "- You are a READ-ONLY sub-agent with a fresh context.\n"
    "- Your final answer is returned to the parent agent as a tool result.\n"
    "- Be terse: a tight summary with file:line refs, under 150 words."
)


class Delegate(Addon):
    name = "delegate"
    delegable = False   # the recursion guard, declared rather than coded

    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps
        self.parent: Agent | None = None
        self._tools = [Tool(
            "delegate", "Hand off a self-contained sub-task to a read-only sub-agent with its "
                        "own fresh context. Use for exploration ('go read X and report back'). "
                        "Returns the sub-agent's final summary with file:line refs.",
            params({"task": string("Complete, self-contained sub-task")}, ["task"]),
            self.delegate, READ)]

    def tools(self) -> list[Tool]:
        return self._tools

    def attach(self, agent: Agent) -> None:
        self.parent = agent

    def child_toolbox(self) -> Toolbox:
        """The parent's read-only tools, from add-ons that allow borrowing."""
        return Toolbox(t for a in self.parent.addons if a.delegable
                       for t in a.tools() if t.read_only)

    def delegate(self, args: dict) -> str:
        task = (args.get("task") or "").strip()
        if not task:
            return "ERROR: 'task' is required"
        if self.parent is None:
            return "ERROR delegate: not attached to an agent"
        tools = self.child_toolbox()
        system = self.parent.system_text + DELEGATION_SUFFIX
        child = Agent(self.parent.provider, tools, system,
                      context=context_for(self.parent.provider, system, tools, compact=False),
                      max_steps=self.max_steps)
        try:
            return child.run(task)
        except Exception as e:
            return f"ERROR delegate: {e}"
