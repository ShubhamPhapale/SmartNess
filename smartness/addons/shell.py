"""
addons/shell.py: SHELL. One tool, `bash`, and the four guards around it.

bash is the most powerful tool a coding agent has: tests, builds, git, any
CLI. It is also the most dangerous, so it carries the most mechanism:

  1. BLOCKLIST    policy.bash_refusal(): catastrophic commands are refused
                  with the rule's name in the error (error-as-feedback).
  2. ENV SCRUB    policy.scrubbed_env(): the subprocess never inherits
                  secret-looking variables (API keys, tokens, passwords).
  3. TIMEOUT      capped at BASH_MAX_TIMEOUT whatever the model asks for.
  4. GROUP KILL   start_new_session + killpg: a plain timeout kills only
                  the shell and orphans its children (`sleep 500 &` lives
                  on); killing the whole process group takes the tree down.

Plus the approval gate every EXEC tool gets for free in default mode
(addons/modes.py). The cwd is the Workspace root, so a sandboxed agent's
commands run inside its sandbox.
"""

from __future__ import annotations

import os
import signal
import subprocess

from .. import policy
from ..core import EXEC, Addon, Tool, integer, params, string
from ..workspace import Workspace

BASH_MAX_TIMEOUT = 120      # seconds
BASH_DEFAULT_TIMEOUT = 30
BASH_MAX_OUTPUT = 8000      # chars


class Shell(Addon):
    name = "shell"

    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self._tools = [Tool(
            "bash", "Run a non-interactive shell command in the workspace (e.g. pytest, ls, "
                    "python). Returns exit code + output.",
            params({"command": string(),
                    "timeout": integer(f"Seconds, max {BASH_MAX_TIMEOUT}")}, ["command"]),
            self.bash, EXEC)]

    def tools(self) -> list[Tool]:
        return self._tools

    def prompt(self) -> str:
        return ("SHELL\n"
                "- bash runs without a terminal and with a timeout: no editors, prompts or\n"
                "  wizards. Pass flags like --yes, and use non-interactive git commands.\n"
                "- Read, search and edit with the file tools; use bash to run things: tests,\n"
                "  builds, scripts, git.\n"
                "- Check your work: run the narrowest test or command that proves the change,\n"
                "  then broader ones, and report what you ran and whether it passed.\n"
                "- Commit, push or rewrite git history only when the user asks. Destructive\n"
                "  commands (rm -r on broad paths, git reset --hard, git checkout --, git\n"
                "  clean) only when the user clearly asked for exactly that.")

    def bash(self, args: dict) -> str:
        try:
            cmd = args.get("command", "")
            if not cmd.strip():
                return "ERROR: 'command' is required"
            timeout = max(1, min(int(args.get("timeout", BASH_DEFAULT_TIMEOUT)
                                     or BASH_DEFAULT_TIMEOUT), BASH_MAX_TIMEOUT))
            why = policy.bash_refusal(cmd)
            if why:
                return (f"ERROR: refused by the safety blocklist ({why}). "
                        f"Policy lives in policy.py:BASH_BLOCKLIST.")
            if not self.ws.root.is_dir():   # deleted or moved mid-session: say so plainly
                return (f"ERROR: the workspace folder {self.ws.root} no longer exists (it was "
                        f"deleted or moved). Nothing can run there; tell the user.")
            proc = subprocess.Popen(
                cmd, shell=True, cwd=str(self.ws.root), env=policy.scrubbed_env(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.communicate()
                return f"ERROR: command timed out after {timeout}s (cap {BASH_MAX_TIMEOUT}s)"
            out = ((stdout or "") + (("\n[stderr]\n" + stderr) if stderr else "")).strip()
            out = out or "(no output)"
            if len(out) > BASH_MAX_OUTPUT:
                out = out[:BASH_MAX_OUTPUT] + f"\n...[truncated {len(out) - BASH_MAX_OUTPUT} chars]"
            return f"[exit {proc.returncode}]\n{out}"
        except Exception as e:
            return f"ERROR bash: {e}"
