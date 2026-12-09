"""
addons/modes.py: PERMISSION MODES. Claude Code's Shift+Tab cycle, as hooks.

  default       ask before every tool whose effect is gated (policy.GATED_EFFECTS:
                write, exec, network, persist)
  accept-edits  file edits go through without asking; commands, network and
                memory still ask (the files are yours to review, in an editor
                or `git diff`, while a command's effects may not be undoable)
  plan          read-only research; the model proposes a plan, then asks to leave
  auto          never ask (with the reviewer, addons/reviewer.py, vetting risky calls)

The cycle goes from gentle to bold and back: default -> accept-edits ->
plan -> auto -> default. One Shift+Tab too many lands on something safer
than auto, never the other way round.

WHAT THIS TEACHES
-----------------
1. A MODE IS A SET OF HOOKS, not a fork of the loop. Three handlers do it
   all (core/hooks.py):
     "tools"        TRANSFORM  plan mode shows only read-only tools
     "system"       TRANSFORM  plan mode appends its instructions
     "before_tool"  VETO       default mode asks; plan mode refuses writes
   History survives every switch, because nothing is rebuilt.
2. MECHANISM, NOT PROMPT. A hidden tool is refused by the loop even if the
   model calls it anyway, and the veto refuses it a second time. The
   prompt only explains; it never enforces.
3. THE AGENT REQUESTS, THE USER DECIDES (Claude Code's ExitPlanMode). The
   model calls `exit_plan` when its plan is ready; only the user's "y"
   switches to execution. An agent can never raise its own permissions.
4. EFFECTS, NOT NAMES. Plan mode never lists tool names: whatever is
   read-only is allowed. A tool added next year needs no change here.
"""

from __future__ import annotations

from .. import policy
from ..core import READ, UI, WRITE, Addon, Command, Tool, params

MODES = {
    "default": "ask before tools that change files, run commands, use the network or write memory",
    "accept-edits": "file edits without asking; commands, network and memory still ask",
    "plan": "read-only: explore and plan, no changes",
    "auto": "auto-accept every tool call (no prompts)",
}
ORDER = list(MODES)

PLAN_SUFFIX = (
    "\n\nPLAN MODE\n"
    "- You are in plan mode: your tools are restricted to read-only research.\n"
    "- Explore, then present a concrete plan: what to change, steps in order.\n"
    "- When the plan is ready, call exit_plan; the user approves switching to execution.\n"
    "- Do not change anything until the mode is switched."
)


class Modes(Addon):
    name = "modes"
    delegable = False   # exit_plan controls THIS session; a subagent must never call it

    def __init__(self, ui: UI, mode: str = "default"):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose one of {ORDER}")
        self.ui = ui
        self.mode = mode
        self._tools = [Tool(
            "exit_plan", "Call this when your plan is ready for execution. The user approves "
                         "switching to execution mode.",
            params({}), self._exit_plan, READ)]

    def tools(self) -> list[Tool]:
        return self._tools

    def commands(self) -> dict[str, Command]:
        return {"/mode": Command("Choose how much SmartNess may do without asking",
                                 self._command, self._options)}

    def _options(self, arg: str) -> list[tuple[str, str]]:
        return [(m, ("current · " if m == self.mode else "") + MODES[m]) for m in ORDER]

    def attach(self, agent) -> None:
        agent.hooks.on("tools", self._visible)
        agent.hooks.on("system", self._system)
        agent.hooks.on("before_tool", self._gate)

    # -- switching ---------------------------------------------------------
    def set(self, mode: str, announce: bool = True) -> None:
        """announce=False when the front end shows the mode itself (the
        REPL's footer), so a Shift+Tab doesn't also print a line."""
        if mode not in MODES:
            self.ui.say(f"(unknown mode {mode!r}; choose one of {', '.join(ORDER)})")
            return
        self.mode = mode
        if announce:
            self.ui.say(f"[mode] {mode}: {MODES[mode]}")

    def cycle(self, announce: bool = True) -> str:
        self.set(ORDER[(ORDER.index(self.mode) + 1) % len(ORDER)], announce)
        return self.mode

    def _command(self, arg: str) -> None:
        self.set(arg.strip()) if arg.strip() else self.cycle()

    # -- the three hooks ---------------------------------------------------
    def _visible(self, tools: list[Tool], agent) -> list[Tool]:
        if self.mode == "plan":
            return [t for t in tools if t.read_only]
        return [t for t in tools if t is not self._tools[0]]   # exit_plan: plan mode only

    def _system(self, text: str, agent) -> str:
        return text + PLAN_SUFFIX if self.mode == "plan" else text

    def _gate(self, tool: Tool, args: dict) -> str | None:
        if self.mode == "plan" and not tool.read_only:
            return f"ERROR: {tool.name} is not allowed in plan mode (read-only)."
        if self.mode == "auto" or self.mode == "plan":   # plan: a read-only call, allowed
            return None
        if self.mode == "accept-edits" and tool.effect_of(args) == WRITE:
            return None
        why = policy.approval_reason(tool, args)
        if why and not self.ui.confirm(f"{tool.name}({str(args)[:150]}): {why}. Allow?"):
            return f"DENIED by user: {tool.name} was not run."
        return None

    def _exit_plan(self, args: dict) -> str:
        if self.mode != "plan":
            return "Not in plan mode; nothing to exit."
        if self.ui.confirm("The plan is ready. Switch to execution (default mode)?"):
            self.set("default")
            return "OK: switched to default (execution) mode. Execute the plan now."
        return "The user declined; keep refining the plan."
