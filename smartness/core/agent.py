"""
core/agent.py: THE AGENT LOOP. The few lines that make it an "agent".

PSEUDOCODE (this is all Claude Code / Cursor / pi do at their core):
  history = [user_task]
  for step in range(max_steps):
      reply = model(history, system_prompt, tool_schemas)   # text + tool calls
      if no tool calls: break                               # the final answer
      results = [run(tool, args) for each call]
      history += [reply, results]

That's it. Everything else is a variation I built on top WITHOUT editing
this file:
  - subagents  = a tool whose executor runs ANOTHER Agent (addons/delegate.py)
  - planning   = the same loop with fewer visible tools (addons/modes.py)
  - a team     = many Agents coordinated by plain Python (addons/teamwork.py)
  - a terminal = an observer of this loop's events (smartness/cli.py)

WHAT THIS FILE DEPENDS ON (and what it doesn't)
-----------------------------------------------
Only abstractions: a provider with generate() (ai/provider.py), a Toolbox
(core/tool.py), a ContextManager (core/context.py) and Hooks
(core/hooks.py). It never prints, never asks the user anything, never
imports an add-on. That is why the same loop runs the universal agent,
every read-only subagent, every teamwork role and every eval.

THE RULES THE LOOP ENFORCES (each one broke a real session before I added it)
-----------------------------------------------------------------------------
  1. PAIRING: every tool call gets exactly one result, on EVERY path: tool
     refused, args invalid, tool crashed, Ctrl-C mid-tool.
  2. TASK MARKER: the newest user message is annotated in the OUTGOING copy
     only, so the model answers the live request, not an old one.
  3. FINAL ANSWER STORED: the model's last reply goes into history, so the
     next task doesn't read the session as unfinished.
  4. ROLLBACK: if the very first model call fails (even on Ctrl-C), the user
     message is removed, so a retry doesn't leave two unanswered requests.
  5. STOP CONDITIONS: no tool calls (done), max_steps (cost cap), and a loop
     guard: the same tool+args 3 times within the last 6 calls. A sliding
     window, not "3 in a row", so A-B-A-B-A oscillation is caught too.
"""

from __future__ import annotations

from .context import ContextManager
from .hooks import Hooks
from .tool import Tool, Toolbox

# Annotated onto the newest user message in the OUTGOING payload only. The
# standard trick (Claude Code wraps turns in <system-reminder>, Cursor adds
# turn metadata): stored history stays plain, so nothing stale persists.
TASK_MARKER = ("Current user request (respond to only this; earlier turns "
               "are completed history):\n")

LOOP_WINDOW = 6     # how many recent calls the loop guard remembers
LOOP_REPEATS = 3    # identical calls within the window that count as stuck


class Agent:
    def __init__(self, provider, toolbox: Toolbox | None = None, system_text: str = "",
                 context: ContextManager | None = None, hooks: Hooks | None = None,
                 max_steps: int = 50, stream: bool = False):
        self.provider = provider
        self.toolbox = toolbox if toolbox is not None else Toolbox()
        self.system_text = system_text
        self.ctx = context if context is not None else ContextManager()
        self.hooks = hooks if hooks is not None else Hooks()
        self.max_steps = max_steps
        # Streaming is pure UX: the Reply is identical either way.
        self.stream = stream
        # Filled by core/addon.py:build_agent. The loop itself never reads it;
        # it is here so a front end can find an add-on (agent.addon(Modes)).
        self.addons: list = []
        self._recent_calls: list[tuple[str, str]] = []
        self._stop_reason: str | None = None   # set by stop(), read by the loop
        # Every history change becomes a "history" event (sessions persist it).
        self.ctx.listener = lambda kind, data: self.hooks.emit("history", kind=kind, data=data)

    # -- what the model sees this turn (add-ons may transform both) ---------
    def visible_tools(self) -> list[Tool]:
        return self.hooks.reduce("tools", list(self.toolbox), self)

    def system_prompt(self) -> str:
        return self.hooks.reduce("system", self.system_text, self)

    def addon(self, cls):
        """The attached add-on of type `cls`, or None."""
        return next((a for a in self.addons if isinstance(a, cls)), None)

    # -- the loop ------------------------------------------------------------
    def run(self, task: str) -> str:
        """Run ONE user task to completion and return the final answer.
        History persists in self.ctx across calls (a multi-turn session)."""
        self.hooks.emit("run_start", task=task)
        self._stop_reason = None
        self.ctx.add_user_text(task)
        self._recent_calls.clear()  # the loop guard is per task, not per session
        self._notice("context", self.ctx.compact_if_needed())

        final_text = ""
        for step in range(1, self.max_steps + 1):
            self.hooks.emit("turn_start", step=step)
            tools = self.visible_tools()
            reply, streamed = self._ask_model(step, tools)
            self.ctx.record_usage(reply.get("usage") or {})
            if reply.get("notice"):
                self._notice("provider", reply["notice"])
            self.hooks.emit("reply", step=step, reply=reply, streamed=streamed)
            if reply.get("text"):
                final_text = reply["text"]   # thoughts are NEVER the answer

            # Done: no tool calls. Rule 3: store the final answer.
            if not reply["calls"]:
                self.ctx.add_model(reply["text"], [], model_parts=reply.get("model_parts"))
                if not reply["text"]:
                    self._notice("empty", f"empty reply (finish={reply.get('finish')})")
                break

            # Rule 5: the loop guard. Store TEXT ONLY when it fires: the
            # calls would be left without results and break rule 1.
            if self._looping(reply["calls"]):
                self.ctx.add_model(reply["text"], [])
                break

            # Execute every call, then feed all results back in ONE message.
            self.ctx.add_model(reply["text"], reply["calls"], model_parts=reply.get("model_parts"))
            visible = {t.name: t for t in tools}
            results: list[tuple] = []
            for i, call in enumerate(reply["calls"]):
                args = call.get("args") or {}
                self.hooks.emit("tool_start", step=step, name=call["name"], args=args)
                try:
                    out = self._execute(call, visible)
                except BaseException as e:
                    # Rule 1 under Ctrl-C: this call AND every call after it
                    # still get a result before the interrupt propagates.
                    for rest in reply["calls"][i:]:
                        results.append((rest["name"], f"ERROR {rest['name']}: not completed "
                                                      f"({type(e).__name__})", rest.get("id")))
                    self.ctx.add_tool_results(results)
                    raise
                self.hooks.emit("tool_end", step=step, name=call["name"], args=args, result=out)
                results.append((call["name"], out, call.get("id")))
            self.ctx.add_tool_results(results)
            self._notice("context", self.ctx.compact_if_needed())
            if self._stop_reason:      # an add-on asked to stop (results are stored: rule 1 holds)
                self._notice("stop", self._stop_reason)
                break
        else:
            self._notice("stop", f"hit max_steps={self.max_steps}. Narrow the task "
                                 f"or raise the step limit.")

        self.hooks.emit("run_end", answer=final_text)
        return final_text or "(no final text; see the tool trace above)"

    def stop(self, reason: str) -> None:
        """Ask the loop to end this task once the current step's results are
        stored. For add-ons that need a human to decide: the auto-mode
        reviewer after repeated blocks, a budget, a watchdog."""
        self._stop_reason = reason

    # -- steps -------------------------------------------------------------------
    def _ask_model(self, step: int, tools: list[Tool]) -> tuple[dict, bool]:
        """One model call. Returns (reply, whether answer text was streamed)."""
        contents = self.ctx.get()
        if step == 1 and contents and contents[-1].get("role") == "user":
            # Rule 2: annotate a THROWAWAY copy of the fresh request only.
            # Later steps end with tool results, whose pairing shows what's live.
            first = contents[-1]["parts"][0].get("text", "")
            contents = contents[:-1] + [{"role": "user",
                                         "parts": [{"text": TASK_MARKER + first}]}]
        streamed = {"text": False}

        def on_text(delta: str):
            if delta:  # signature-only chunks carry no text
                streamed["text"] = True
                self.hooks.emit("text_delta", step=step, delta=delta)

        def on_thought(delta: str):
            if delta:
                self.hooks.emit("thought_delta", step=step, delta=delta)

        try:
            reply = self.provider.generate(
                contents=contents, system_text=self.system_prompt(),
                tool_schemas=[t.schema() for t in tools], stream=self.stream,
                on_text=on_text if self.stream else None,
                on_thought=on_thought if self.stream else None)
        except BaseException:
            # Rule 4. BaseException, not Exception: Ctrl-C must roll back too.
            # After step 1 history stays: results must stay paired with calls.
            if step == 1 and self.ctx.contents and self.ctx.contents[-1].get("role") == "user":
                self.ctx.pop_last()
            raise
        return reply, streamed["text"]

    def _execute(self, call: dict, visible: dict[str, Tool]) -> str:
        """Run one call. Every refusal is a RESULT the model can learn from."""
        name, args = call["name"], call.get("args") or {}
        # Small open models sometimes write invalid JSON arguments; the codec
        # flags it, and we answer with an error instead of crashing.
        if call.get("args_error") is not None:
            return (f"ERROR: your arguments for {name} were not valid JSON: "
                    f"{call['args_error'][:200]!r}. Retry with a valid JSON object.")
        tool = visible.get(name)
        if tool is None:
            # Mechanism, not prompt: a hidden tool is refused even if the
            # model hallucinates a call to it.
            # The history may show the tool in use from before a mode switch,
            # so say plainly that it is OFF NOW, or a small model retries it.
            if self.toolbox.get(name):
                return (f"ERROR: {name!r} is switched off in the current mode (the user "
                        f"chose it). Do not call it again; use only {sorted(visible)}, or "
                        f"tell the user what you would run and why.")
            return f"ERROR: there is no tool {name!r}. Available: {sorted(visible)}"
        veto = self.hooks.first("before_tool", tool, args)
        if veto is not None:
            return veto
        # Add-ons may add to what the model sees (never to what the tool did).
        return self.hooks.reduce("tool_result", self.toolbox.run(name, args), tool, args)

    def _looping(self, calls: list[dict]) -> bool:
        hit = False
        for c in calls:
            key = (c["name"], str(sorted((c.get("args") or {}).items())))
            self._recent_calls = (self._recent_calls + [key])[-LOOP_WINDOW:]
            if self._recent_calls.count(key) >= LOOP_REPEATS:
                self._notice("guard", f"{c['name']} with the same args {LOOP_REPEATS}x in the "
                                      f"last {LOOP_WINDOW} calls; stopping to avoid a loop.")
                hit = True
        return hit

    def _notice(self, kind: str, message: str) -> None:
        if message and message.strip():
            self.hooks.emit("notice", kind=kind, message=message.strip())
