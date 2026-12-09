"""
cli.py: the TERMINAL front end. A REPL like `claude`, built only from the
public pieces: config -> provider, a preset -> agent, hooks -> screen.

THE THREE JOBS OF A FRONT END (and nothing else)
------------------------------------------------
1. RENDER    subscribe to the loop's events and draw them (render.py).
             The loop never prints; a web UI would subscribe to the same
             events and draw HTML instead.
2. ASK       implement the UI port (TerminalUI): say / ask / confirm, so
             add-ons like Modes and Teamwork can reach a human.
3. DISPATCH  read a line: a slash command goes to a built-in or to an
             add-on's command; anything else is a task for agent.run().

Slash commands: /help /tools /context /clear /compact /model /init /export
/request /response /log [N] /quit, plus whatever the add-ons contribute
(/mode, /memory, /skills, /sessions, /resume, /team, one per prompt
template). Shift+Tab cycles the permission mode, like Claude Code. The
input line itself (editing, history, paste, the /command menu) is tui.py.

FOUR WAYS TO DRIVE THE SAME AGENT (pi has the same set)
-------------------------------------------------------
  smart                             interactive REPL
  smart --once "task"               print mode: one task, the trace, exit
  smart --once "task" --json        JSON mode: every event as one JSON line,
                                    for scripts and other programs
  from smartness.presets import universal   the SDK: build an agent in Python,
                                    subscribe to agent.hooks, call agent.run()
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import threading
import time

from . import __version__
from .ai import PROVIDERS, GeminiDecisions
from .config import THINKING_LEVELS, ConfigError, env_first, load_dotenv, load_profiles, make_client
from .core import TASK_MARKER, UI, Agent, Command, context_for
from .addons import Modes, Reviewer, Sessions
from .addons.modes import ORDER as MODE_ORDER
from .presets import PRESETS
from .render import JsonRenderer, Renderer, Style, banner, compact
from .resources import user_dir
from .tui import ANSI, Bottom, LineEditor, RunKeys, Spinner
from .workspace import Workspace

PREVIEW_CHARS = 8000      # /request, /response, /log N print this much
EXPORT_RESULT_CHARS = 2000  # /export keeps this much of each tool result

INIT_PROMPT = """\
Study this folder and write AGENTS.md at its root (or improve it, if it
exists): the instructions a future agent session needs to work here well.
Explore first: list the files, read the README and any build, package or
test configuration. Then write a concise file (under about 60 lines) with:
what this folder is; the exact commands to build, run and test it, if any;
where things live; the conventions you saw (style, naming, patterns); and
anything surprising or easy to get wrong. Only what you verified: no
generic advice, no secrets."""


class TerminalUI(UI):
    """The UI port on stdin/stdout. Enter accepts the suggested default.
    Asking stops the spinner first: an approval prompt must never be drawn over."""

    def __init__(self, spinner: Spinner | None = None, color: bool = False,
                 keys: RunKeys | None = None):
        self.spinner, self.keys = spinner, keys
        self.s = Style(color)

    def _input(self, prompt: str) -> str:
        """input(), with the run's key reader paused so it can't steal the answer."""
        if self.keys is None:
            return input(prompt)
        with self.keys.paused():
            return input(prompt)

    def say(self, text: str) -> None:
        self._quiet_spinner()
        print(text, flush=True)

    def _quiet_spinner(self) -> None:
        if self.spinner:
            self.spinner.stop()

    def ask(self, question: str, default: str = "") -> str:
        self._quiet_spinner()
        suffix = f" [{default}]" if default else ""
        try:
            answer = self._input(f"{self.s.yellow('?')} {question}{self.s.dim(suffix)}: ").strip()
        except (EOFError, KeyboardInterrupt):
            return default
        return answer or default

    def confirm(self, question: str) -> bool:
        self._quiet_spinner()
        try:
            answer = self._input(f"  {self.s.yellow('?')} {question} {self.s.dim('(y/N)')} ")
            return answer.strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            print(self.s.dim("no"))   # nobody to answer (a script): no, on its own line
            return False


class Repl:
    """The interactive session: built-in commands + add-on commands."""

    ALIASES = {"/reset": "/clear", "/exit": "/quit"}   # accepted, not listed

    def __init__(self, agent: Agent, workspace: Workspace, quiet: bool = False,
                 spinner: Spinner | None = None, status: bool = False,
                 keys: RunKeys | None = None):
        self.agent, self.ws, self.quiet = agent, workspace, quiet
        self.spinner, self.status, self.keys = spinner, status, keys
        self.pending = ""   # typed while the agent worked: pre-fills the next prompt
        self.queue: list[str] = []   # Enter pressed while it worked: sent next, in order
        self.started = time.monotonic()
        self.clients = [agent.provider]   # every model this session has used, for /usage
        if keys:
            keys.on_shift_tab = lambda: self.modes and self.modes.cycle(announce=False)
        if spinner and not keys:
            spinner.extra = self.run_status    # no box below it to show the mode
        self.s = Style(status)
        self.modes = agent.addon(Modes)
        self.builtins: dict[str, Command] = {
            "/help": Command("Show every command", lambda a: print(self.help())),
            "/tools": Command("See what SmartNess can do in the current mode",
                              lambda a: print("tools: " + ", ".join(t.name for t in agent.visible_tools()))),
            "/context": Command("See how much room this conversation takes up",
                                lambda a: self.context()),
            "/usage": Command("See how many tokens this session has used", lambda a: self.usage()),
            "/clear": Command("Start a fresh conversation", lambda a: self.clear()),
            "/compact": Command("Summarize older messages to make room", lambda a: print(
                agent.ctx.force_compact().strip() or "[nothing to compact]")),
            "/model": Command("Switch to another model and keep the conversation",
                              self.model, self.model_options),
            "/effort": Command("Choose how hard the model thinks before answering",
                               self.effort, self.effort_options),
            "/settings": Command("See and change how SmartNess works right now",
                                 self.settings, self.settings_options),
            "/init": Command("Look around this folder and write instructions for it",
                             lambda a: INIT_PROMPT),
            "/export": Command("Save this conversation as a Markdown file", self.export),
            "/request": Command("See exactly what was sent to the model last time",
                                lambda a: self.dump_last("request")),
            "/response": Command("See exactly what the model sent back last time",
                                 lambda a: self.dump_last("response")),
            "/log": Command("See every call to the model, or add a number to open one",
                            self.log),
            "/quit": Command("Leave SmartNess", lambda a: None),
        }
        self.commands = dict(self.builtins)
        for addon in agent.addons:
            self.commands.update(addon.commands())
        self.editor = LineEditor(user_dir() / "history", complete=self.complete)
        self._models: dict[tuple, list[str]] = {}   # server model lists, fetched once each
        if status:
            self.server_models()                    # start fetching before anyone types /model

    # -- the / menu ---------------------------------------------------------
    def complete(self, text: str) -> list[tuple[str, str]]:
        """What the input line could become: commands, then a command's
        own choices (Command.options) once you type a space after it."""
        if " " not in text:
            return sorted((n, c.help) for n, c in self.commands.items())
        name, _, arg = text.partition(" ")
        cmd = self.commands.get(self.ALIASES.get(name, name))
        if cmd is None or cmd.options is None:
            return []
        return [(f"{name} {value}", help_text) for value, help_text in cmd.options(arg)
                if value.startswith(arg)]

    def server_models(self) -> list[str]:
        """The current server's model list. Fetched on a thread, because the
        menu redraws on every key and must never wait for the network."""
        p = self.agent.provider
        key = (p.name, p.base_url, p.model)
        if key not in self._models and hasattr(p, "list_models"):
            self._models[key] = []
            def fetch():
                self._models[key] = p.list_models()
            threading.Thread(target=fetch, daemon=True).start()
        return self._models.get(key, [])

    def model_options(self, arg: str) -> list[tuple[str, str]]:
        p = self.agent.provider
        items = [(p.model, f"current · {p.name}")]
        try:
            profiles = load_profiles()
        except ConfigError:
            profiles = {}
        items += [(n, f"{prof['provider']}: {prof.get('model', '')} (models.json)")
                  for n, prof in profiles.items()]
        items += [(m, f"{p.name} server") for m in self.server_models() if m != p.model]
        return items

    def help(self) -> str:
        width = max(len(n) for n in self.commands)
        return "Commands:\n" + "\n".join(f"  {n:<{width}}  {c.help}"
                                          for n, c in self.commands.items())

    def prompt(self) -> str:
        """In a terminal: a rule, then `❯ ` (the mode lives in the footer).
        Plain (pipes, tests): `you [mode]> `, everything on one line."""
        if self.status:
            return "\n" + self.s.dim("─" * shutil.get_terminal_size().columns) + "\n" + self.s.bold("❯ ")
        mode = self.modes.mode if self.modes else "default"
        return f"\nyou{'' if mode == 'default' else f' [{mode}]'}> "

    def footer(self) -> str:
        """Under the input box. Left: what you're talking to and how full the
        conversation is. Right: the mode and the effort, the two things you
        change most. The mode is colored, because forgetting which one you're
        in is how accidents happen."""
        badge = self.mode_badge()
        c = self.agent.ctx
        used = 100 * c.tokens() // max(1, c.max_tokens)
        left = self.s.dim(f"  {self.agent.provider.model} · context {used}% · /help")
        right = f"{badge}{self.s.dim(' · ' + self.effort_label())}"
        visible = lambda text: len(ANSI.sub("", text))
        gap = shutil.get_terminal_size().columns - 1 - visible(left) - visible(right)
        if gap < 2:                                  # narrow terminal: the right side wins
            left, gap = "  ", max(0, shutil.get_terminal_size().columns - 3 - visible(right))
        return left + " " * gap + right

    def mode_badge(self) -> str:
        """The mode, in the same color wherever it shows: footer and spinner."""
        mode = self.modes.mode if self.modes else "default"
        return {"auto": self.s.yellow("⏵⏵ auto: no questions asked"),
                "accept-edits": self.s.green("⏵⏵ accept edits on"),
                "plan": self.s.cyan("⏸ plan: read-only")}.get(mode, self.s.dim("default mode"))

    def effort_label(self) -> str:
        level = self.agent.provider.thinking_level
        return f"{level} effort" if level else "default effort"

    def run_status(self) -> str:
        """After the spinner's timer: the mode, colored as in the footer."""
        return self.mode_badge()

    def run_lines(self) -> list[str]:
        """The block pinned under the output while the agent works (tui.Bottom):
        the spinner, what you've queued, the same box and footer as at the
        prompt. It keeps its height, so the box doesn't jump when the spinner
        stops for streamed text."""
        cols = shutil.get_terminal_size().columns
        spin = self.spinner.line() if self.spinner else None
        lines = [spin or ""]
        if self.keys:
            lines += [self.s.dim(f"  ↳ queued: {' '.join(text.split())}") for text in self.keys.sent]
            draft = " ".join(self.keys.queued.split())
            typed = (self.s.bold("❯ ") + draft[-(cols - 4):] + "▏" if draft
                     else self.s.bold("❯ ") + self.s.dim("type your next message; enter queues it"))
            rule = self.s.dim("─" * cols)
            lines += [rule, typed, rule, self.footer()]
        return lines

    def cycle_mode(self) -> str:
        if self.modes:
            self.modes.cycle(announce=not self.status)   # the footer shows it
        return self.prompt()

    def read_line(self) -> str:
        if self.queue:                         # queued while the agent worked
            line = self.queue.pop(0)
            if self.status:
                rule = self.s.dim("─" * shutil.get_terminal_size().columns)
                print(f"\n{rule}\n{self.s.bold('❯ ')}{line}\n{rule}")
            else:
                print(self.prompt() + line)
            return line
        initial, self.pending = self.pending, ""
        return self.editor.read(self.prompt(), self.cycle_mode,
                                self.footer if self.status else None, initial,
                                framed=self.status)

    def task(self, text: str) -> None:
        if not self.ws.root.is_dir():   # every tool works inside it, so stop here
            print(f"[workspace] {self.ws.root} no longer exists (deleted or moved). "
                  f"Start smart in another folder; /quit exits.")
            return
        bottom = None
        if self.keys:
            self.keys.start()
            if self.status and self.keys._thread is not None:   # a real terminal
                bottom = Bottom(self.run_lines)
                self.keys.bottom, self.keys.on_change = bottom, bottom.refresh
                if self.spinner:
                    self.spinner.region = bottom
                bottom.start()
        interrupted = False
        try:
            answer = self.agent.run(text)
            if self.quiet:
                print(answer)
        except KeyboardInterrupt:
            interrupted = True
            print("\n[interrupted]")
        except Exception as e:
            print(f"[error] {e}")   # history is kept, so the user can retry
        finally:
            if self.spinner:
                self.spinner.stop()
                self.spinner.region = None
            if bottom:
                bottom.stop()
                self.keys.bottom, self.keys.on_change = None, lambda: None
            if self.keys:
                self.keys.stop()
                draft = self.keys.queued.strip("\n")
                if interrupted:
                    # You stopped it: what you queued comes back to edit,
                    # rather than running into whatever made you stop.
                    self.pending = " ".join([*self.keys.sent, draft]).strip()
                else:
                    self.queue.extend(self.keys.sent)
                    self.pending = draft

    def loop(self) -> int:
        if not self.status:
            print(self.help())   # plain mode: no banner, so list the commands once
        armed = False   # Ctrl-C on an empty line once warns, twice exits
        while True:
            try:
                line = self.read_line().strip()
            except EOFError:
                print("bye.")
                return 0
            except KeyboardInterrupt:
                if armed:
                    print("bye.")
                    return 0
                armed = True
                print(self.s.dim("  (ctrl-c again, ctrl-d or /quit to exit)"))
                continue
            armed = False
            if not line:
                continue
            # A command is a bare `/word`; `/Users/me/x.py explain` is a task.
            first, _, rest = line.partition(" ")
            first = self.ALIASES.get(first, first)
            if not (first.startswith("/") and first.count("/") == 1):
                self.task(line)
            elif first == "/quit":
                return 0
            elif first in self.commands:
                try:
                    prompt = self.commands[first].run(rest)
                except KeyboardInterrupt:
                    print("\n[interrupted]")
                    continue
                if isinstance(prompt, str) and prompt.strip():   # a prompt template
                    self.task(prompt)
            else:
                print(f"(unknown command {first}; /help lists them)")

    # -- built-in commands ---------------------------------------------------
    def context(self) -> None:
        c = self.agent.ctx
        used = c.tokens()
        print(f"  This conversation fills about {compact(used)} of its {compact(c.max_tokens)} "
              f"token budget ({100 * used // max(1, c.max_tokens)}%), in {len(c.contents)} "
              f"messages. Older turns get summarized when it fills up; /compact does it now.")

    def usage(self) -> None:
        """
        Every token this session spent, per model: the agent's turns, the
        summary memos, the reviewer and its decision model, subagents. The
        counts are what each provider reported (Provider.generate counts
        them), so they match the provider's bill, not an estimate.
        """
        reviewer = self.agent.addon(Reviewer)
        seen = [*self.clients, self.agent.provider,
                *([reviewer.provider] if reviewer and reviewer.provider else []),
                *(reviewer.clients if reviewer else [])]
        rows: dict[tuple, dict] = {}
        for client in {id(c): c for c in seen}.values():
            if not getattr(client, "calls", 0):
                continue
            row = rows.setdefault((client.model, client.name), {"calls": 0, **{k: 0 for k in client.used}})
            row["calls"] += client.calls
            for key, value in client.used.items():
                row[key] += value
        mins, secs = divmod(int(time.monotonic() - self.started), 60)
        calls = sum(r["calls"] for r in rows.values())
        print(f"  This session: {mins}m {secs}s, {calls} model call{'' if calls == 1 else 's'}")
        width = max((len(m) for m, _ in rows), default=0)
        for (model, name), r in rows.items():
            parts = [f"{r['calls']} call{'' if r['calls'] == 1 else 's'}",
                     f"{compact(r['input_tokens'])} in"]
            if r["cached_tokens"]:
                parts[-1] += f", {100 * r['cached_tokens'] // max(1, r['input_tokens'])}% from the cache"
            if r["output_tokens"]:
                parts.append(f"{compact(r['output_tokens'])} out")
            if r["thought_tokens"]:
                parts.append(f"{compact(r['thought_tokens'])} thinking")
            print(f"  {model:<{width}}  {self.s.dim(name)}  " + " · ".join(parts))
        print(self.s.dim("  These are the counts your providers report. Their dashboards show "
                         "what it costs and your limits."))

    def clear(self) -> None:
        self.agent.ctx.reset()
        print("[context cleared]")

    def model(self, arg: str) -> None:
        """
        Switch models mid-conversation. This works because history is the
        CANONICAL transcript (ai/transcript.py), not any vendor's format: the
        next call simply encodes it for the new provider. Opaque state stays
        with its vendor: Gemini strips other vendors' `extra` fields, the
        OpenAI codec never sends thoughts back, and Anthropic replays only
        thinking it signed. Nothing is sent where it would be rejected.
        """
        p = self.agent.provider
        arg = arg.strip()
        try:
            profiles = load_profiles()
            if not arg:
                print(f"model: {p.describe()}")
                for name, prof in profiles.items():
                    print(f"  /model {name:<10} {prof['provider']}: {prof.get('model', '')} "
                          f"{prof.get('base_url', '')}".rstrip())
                print("  Type /model and a model name to switch. To add your own servers, "
                      "list them in ~/.smartness/models.json")
                return
            prefix, sep, name = arg.partition(":")
            if arg in profiles:
                new = make_client(model=arg, warn=print)
            elif sep and prefix in PROVIDERS and name:   # qwen3:1.7b is a model, not a provider
                same = prefix == p.name
                new = make_client(prefix, name, p.base_url if same else None, warn=print,
                                  api_key=p.api_key if same else None, isolated=True)
            else:                                        # another model on the same server
                new = make_client(p.name, arg, p.base_url, warn=print, api_key=p.api_key,
                                  context_tokens=p.context_tokens, isolated=True)
        except ConfigError as e:
            print(f"[config] {e}")
            return
        self.agent.provider = new
        self.clients.append(new)
        ctx = self.agent.ctx
        ctx.max_tokens = context_for(new, self.agent.system_text, self.agent.toolbox).max_tokens
        if ctx.client is not None:
            ctx.client = new       # compaction memos come from the new model too
        print(f"Now using {new.model} on {new.name}. The conversation carried over "
              f"({len(ctx.contents)} messages).")

    # -- /settings ----------------------------------------------------------
    def setting_table(self) -> dict:
        """name -> (current value, choices, how to keep it, setter). Changes
        last for this session; the hint says where to make one permanent."""
        a, p = self.agent, self.agent.provider
        reviewer = a.addon(Reviewer)
        table = {
            "effort": (p.thinking_level or "default", ["default", *THINKING_LEVELS],
                       lambda v: env_hint(f"LLM_THINKING={'' if v == 'default' else v}"),
                       lambda v: setattr(p, "thinking_level", None if v == "default" else v)),
            "thoughts": ("on" if p.include_thoughts else "off", ["on", "off"],
                         lambda v: env_hint(f"LLM_INCLUDE_THOUGHTS={1 if v == 'on' else 0}"),
                         lambda v: setattr(p, "include_thoughts", v == "on")),
            "steps": (str(a.max_steps), ["25", "50", "100", "200"],
                      lambda v: f"To keep it, start SmartNess with smart --steps {v}.",
                      lambda v: setattr(a, "max_steps", int(v))),
        }
        if reviewer:
            try:
                named = list(load_profiles())
            except ConfigError:
                named = []
            table["reviewer"] = (reviewer.judge_name(), ["same", "off", *named],
                                 lambda v: env_hint(f"LLM_REVIEWER={v}"),
                                 lambda v: configure_reviewer(a, v))
            table["fast"] = (getattr(reviewer, "fast_mode", "auto"), list(FAST_CHOICES),
                             lambda v: env_hint(f"LLM_REVIEWER_FAST={v}"),
                             lambda v: configure_fast_check(a, v))
        if self.modes:
            table["mode"] = (self.modes.mode, list(MODE_ORDER),
                             lambda v: "SmartNess always starts in default mode.",
                             lambda v: self.modes.set(v, announce=False))
        return table

    EFFORT_HELP = {"default": "Let the model decide", "minimal": "Barely thinks, fastest",
                   "low": "Thinks a little", "medium": "Thinks it through",
                   "high": "Thinks hardest, slowest"}

    def effort_options(self, arg: str) -> list[tuple[str, str]]:
        current = self.agent.provider.thinking_level or "default"
        return [(level, ("current · " if level == current else "") + text)
                for level, text in self.EFFORT_HELP.items()]

    def effort(self, arg: str) -> None:
        """/effort is /settings effort, one keystroke closer: thinking depth
        is the setting people change most (Claude Code has the same command)."""
        if arg.strip():
            self.settings("effort " + arg)
        else:
            print(f"  Effort is {self.agent.provider.thinking_level or 'default'}. "
                  f"Type /effort and pick a level to change it.")

    def settings_options(self, arg: str) -> list[tuple[str, str]]:
        table = self.setting_table()
        name, sep, _ = arg.partition(" ")
        if not sep:
            return [(n, f"now: {row[0]}") for n, row in table.items()]
        if name not in table:
            return []
        current = table[name][0]
        return [(f"{name} {c}", "current" if c == current else "") for c in table[name][1]]

    def settings(self, arg: str) -> None:
        table = self.setting_table()
        name, _, value = arg.strip().partition(" ")
        value = value.strip().lower()
        if not name:
            width = max(len(n) for n in table)
            for n, (current, choices, keep, _) in table.items():
                print(f"  {n:<{width}}  {current:<14} {self.s.dim(' / '.join(choices))}")
            reviewer = self.agent.addon(Reviewer)
            if reviewer and reviewer.enabled:
                print(self.s.dim(f"  (reviewer so far: {reviewer.summary()})"))
            home = str(user_dir()).replace(str(pathlib.Path.home()), "~", 1)
            print(self.s.dim(f"\n  model     {self.agent.provider.describe()} (/model)\n"
                             f"  files     {home}/.env, models.json, AGENTS.md\n"
                             f"  To change one, type /settings and pick it."))
            return
        if name not in table:
            print(f"(no setting {name!r}; one of: {', '.join(table)})")
            return
        current, choices, keep, setter = table[name]
        if not value:
            print(f"  {name} = {current}  (choices: {' / '.join(choices)})")
            return
        if value not in choices and not (name == "steps" and value.isdigit() and int(value) > 0):
            print(f"(choose one of: {' / '.join(choices)})")
            return
        try:
            setter(value)
        except ConfigError as e:
            print(f"[config] {e}")
            return
        print(f"{name.capitalize()} is now {value}. "
              + self.s.dim(f"This lasts until you quit. {keep(value)}"))

    def export(self, arg: str) -> None:
        """The conversation as readable markdown (sessions keep the exact JSONL)."""
        name = arg.strip() or f"smartness-{time.strftime('%Y%m%d-%H%M%S')}.md"
        path = (self.ws.root / name).resolve()
        lines = [f"# SmartNess conversation ({self.agent.provider.model})\n"]
        for m in self.agent.ctx.contents:
            for part in m.get("parts", []):
                if part.get("thought"):
                    continue
                if "text" in part and part["text"].strip():
                    who = "You" if m["role"] == "user" else "SmartNess"
                    lines.append(f"## {who}\n\n{part['text'].strip()}\n")
                elif "functionCall" in part:
                    fc = part["functionCall"]
                    lines.append(f"`{fc.get('name')}({json.dumps(fc.get('args', {}))})`\n")
                elif "functionResponse" in part:
                    fr = part["functionResponse"]
                    out = str((fr.get("response") or {}).get("result", ""))[:EXPORT_RESULT_CHARS]
                    lines.append(f"<details><summary>{fr.get('name')} result</summary>\n\n"
                                 f"```\n{out}\n```\n</details>\n")
        path.write_text("\n".join(lines), encoding="utf-8")
        print(f"[exported {len(self.agent.ctx.contents)} messages to {path}]")

    def dump_last(self, which: str) -> None:
        """What crossed the wire last call, in the provider's own format.
        Keys travel in headers, so no secret is ever shown here."""
        p = self.agent.provider
        obj = p.last_request if which == "request" else p.last_response
        if obj is None:
            print("(nothing yet; ask the agent something first)")
        else:
            self.dump(obj, f"last_{which}.json")

    def log(self, arg: str) -> None:
        """One line per model call: each step of a task is one call, so this
        is the ReAct loop as it looked on the wire, for any provider."""
        log = self.agent.provider.log
        if not log:
            print("(no model calls yet)")
        elif not arg.strip():
            for i, (_body, _raw, s) in enumerate(log, 1):
                q = s["query"][len(TASK_MARKER):] if s["query"].startswith(TASK_MARKER) else s["query"]
                what = (f"tools: {', '.join(s['calls'])}" if s["calls"]
                        else f"text: {s['text'][:50]!r}")
                print(f"call {i:2d} [{s['provider']}]: {q[:50]!r} -> {what} (finish={s['finish']})")
        elif arg.strip().isdigit() and 1 <= int(arg) <= len(log):
            body, raw, _ = log[int(arg) - 1]
            print(f"=== call {arg.strip()} of {len(log)} ===")
            self.dump({"request": body, "response": raw}, f"log_{arg.strip()}.json")
        else:
            print(f"Usage: /log  or  /log N  (1..{len(log)})")

    def dump(self, obj, name: str) -> None:
        """Print a preview; save the whole JSON under .smartness/dumps/ in the
        workspace (a dot-dir: grep and search skip it, .gitignore covers it)."""
        s = json.dumps(obj, indent=2)
        print(s[:PREVIEW_CHARS])
        if len(s) > PREVIEW_CHARS:
            out = self.ws.root / ".smartness" / "dumps" / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(s, encoding="utf-8")
            print(f"...[showing {PREVIEW_CHARS} of {len(s)} chars; full JSON in {out}]")


FAST_CHOICES = ("auto", "gemini-decision-1", "llm")


def env_hint(line: str) -> str:
    """How to make a /settings change permanent, as a sentence to act on."""
    return f"To keep it, add {line} to {user_dir() / '.env'}.".replace(str(pathlib.Path.home()), "~", 1)


def configure_fast_check(agent: Agent, value: str) -> None:
    """LLM_REVIEWER_FAST / `/settings fast`: what answers the reviewer's
    stage-1 question. auto: Gemini Decision 1 when the judge is a Gemini
    (AI Studio) model, since the conversation already goes to Google, else
    the judge's one-word check; gemini-decision-1: always (needs
    GOOGLE_API_KEY, and sends the reviewed case to Google); llm: never."""
    value = (value or "auto").strip()
    if value not in FAST_CHOICES:
        raise ConfigError(f"reviewer fast check: choose one of {', '.join(FAST_CHOICES)}")
    reviewer = agent.addon(Reviewer)
    key = env_first("GOOGLE_API_KEY", "GEMINI_API_KEY")
    if value == "gemini-decision-1" and not key:
        raise ConfigError("gemini-decision-1 needs GOOGLE_API_KEY")
    cache: dict = {}

    def decider_for(judge):
        if value == "llm":
            return None
        if value == "gemini-decision-1":
            api_key = key
        elif judge.name == "gemini" and judge.api_key and not judge.base_url:
            api_key = judge.api_key   # auto: the judge's own key, the judge's own company
        else:
            return None
        if api_key not in cache:
            cache[api_key] = GeminiDecisions(api_key)
        return cache[api_key]
    reviewer.decider_for, reviewer.fast_mode = decider_for, value


def configure_reviewer(agent: Agent, value: str) -> None:
    """LLM_REVIEWER / `/settings reviewer`: off, same (the agent's own model,
    the default) or a named model from models.json. The add-on itself never
    reads config: the app decides, the add-on only vetoes."""
    reviewer = agent.addon(Reviewer)
    value = (value or "same").strip()
    if value == "off":
        reviewer.enabled = False
        return
    if value == "same":
        reviewer.enabled, reviewer.provider = True, None
        return
    if value not in load_profiles():
        raise ConfigError(f"reviewer {value!r} is not a named model in {user_dir() / 'models.json'}")
    reviewer.provider, reviewer.enabled = make_client(model=value, warn=lambda m: None), True


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="smart", description="SmartNess: a minimal, universal agent harness "
                                             "(stdlib only, any provider)")
    ap.add_argument("--version", action="version", version=f"SmartNess {__version__}")
    ap.add_argument("--provider", help="gemini | vertex | openai | anthropic (env LLM_PROVIDER)")
    ap.add_argument("--model", help="model name (env LLM_MODEL)")
    ap.add_argument("--base-url", help="server URL for OpenAI-compatible servers (env LLM_BASE_URL)")
    ap.add_argument("--preset", default="universal", choices=sorted(PRESETS),
                    help="which harness recipe to build (default: universal)")
    ap.add_argument("--steps", type=int, default=50,
                    help="max tool steps per task (a runaway-cost guard, not a chat limit)")
    ap.add_argument("--once", default="", help="run one task non-interactively and exit")
    ap.add_argument("--quiet", action="store_true", help="print only final answers")
    ap.add_argument("--json", action="store_true", help="with --once: print every event as a JSON line")
    ap.add_argument("-c", "--continue", dest="resume", action="store_true",
                    help="continue this project's most recent session")
    args = ap.parse_args(argv)
    if args.json and not args.once:
        ap.error("--json needs --once")

    try:
        provider = make_client(args.provider, args.model, args.base_url)
    except ConfigError as e:
        print(f"[config] {e}", file=sys.stderr)
        return 2
    ws = Workspace.from_env()
    # --once can't answer y/n prompts, so it runs in auto mode and says so.
    mode = "auto" if args.once else "default"
    tty = sys.stdout.isatty() and sys.stdin.isatty() and not args.json
    spinner = Spinner() if tty and not args.quiet else None
    keys = RunKeys() if tty and not args.once else None
    agent = PRESETS[args.preset](provider, TerminalUI(spinner, color=tty, keys=keys), ws, mode=mode,
                                 max_steps=args.steps, stream=True)
    if agent.addon(Reviewer):
        try:
            configure_reviewer(agent, env_first("LLM_REVIEWER", default="same"))
        except ConfigError as e:
            print(f"[config] reviewer: {e}; using the agent's own model", file=sys.stderr)
            configure_reviewer(agent, "same")
        try:
            configure_fast_check(agent, env_first("LLM_REVIEWER_FAST", default="auto"))
        except ConfigError as e:
            print(f"[config] {e}; using auto", file=sys.stderr)
            configure_fast_check(agent, "auto")
    sessions = agent.addon(Sessions)
    resumed = sessions.resume_latest() if (args.resume and sessions) else None
    repl = Repl(agent, ws, quiet=args.quiet, spinner=spinner, status=tty, keys=keys)
    if args.json:
        JsonRenderer(agent)
        repl.task(args.once)
        return 0
    if not args.quiet:
        Renderer(agent, color=sys.stdout.isatty(), spinner=spinner)
    style = Style(tty)
    if not (args.once and args.quiet):
        print(banner(style, __version__, provider, mode, ws.root))
    if args.resume:
        print(style.dim(f"  resumed {resumed.stem}: {len(agent.ctx.contents)} messages") if resumed
              else style.dim("  no earlier session in this folder; starting fresh"))
    if args.once:   # nobody can answer a y/n prompt, so --once runs in auto mode
        repl.task(args.once)
        return 0
    return repl.loop()
