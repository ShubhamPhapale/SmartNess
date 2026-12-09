"""
smartness/addons: LAYER 3, capabilities. Each module is one add-on, depends
only on smartness/core (plus the shared Workspace, resources and policy), and
never on another add-on, so any of them can be removed, swapped or reused.

  doing things
    files.py          read / write / edit / glob / grep / search (repo map)
    shell.py          bash, with blocklist, env scrub, timeout, group kill
    web.py            web_fetch / web_search, SSRF-guarded
  knowing things (the "make it your own" files, see resources.py)
    context_files.py  AGENTS.md / CLAUDE.md, user-written instructions
    skills.py         SKILL.md folders, loaded on demand
    templates.py      prompt templates as /commands
    memory.py         long-term memory: an index + one file per fact
    sessions.py       every conversation as JSONL; /sessions, /resume
    scratchpad.py     a private per-session folder for throwaway files
  working differently
    modes.py          default / accept-edits / plan / auto permissions + exit_plan
    reviewer.py       a decision model that vets risky calls in auto mode
    delegate.py       subagents: a tool that runs another (read-only) agent
    teamwork.py       /team: an interview, then an autonomous agent team

(teamwork.py builds its role agents from Files and Shell: it composes
add-ons the same way presets.py does, it doesn't reach into them. The
reviewer is told WHEN to act by a function the preset passes in, so it
never imports modes.py.)
"""

from .context_files import ContextFiles
from .delegate import Delegate
from .files import Files
from .memory import Memory
from .modes import Modes
from .scratchpad import Scratchpad
from .sessions import Sessions
from .shell import Shell
from .skills import Skills
from .teamwork import Teamwork
from .reviewer import Reviewer
from .templates import Templates
from .web import Web

__all__ = ["Files", "Shell", "Web", "ContextFiles", "Skills", "Templates", "Memory",
           "Sessions", "Scratchpad", "Modes", "Reviewer", "Delegate", "Teamwork"]
