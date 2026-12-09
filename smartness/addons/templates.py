"""
addons/templates.py: PROMPT TEMPLATES. Your recurring prompts as /commands.

  ~/.smartness/prompts/review.md
  ---
  description: Review the diff for bugs
  ---
  Review `git diff $1` for correctness bugs. Focus: $ARGUMENTS

Typing `/review HEAD~1 error handling` sends the expanded text as a task.
That is the entire feature, in pi and in Claude Code's custom slash
commands: a file whose name is a command and whose body is a prompt with
placeholders. It is the cheapest customization there is, and it shows the
Command contract: a command that RETURNS a string asks the front end to run
that string as a task.

Placeholders: $1..$9 are the arguments split shell-style, $ARGUMENTS (or $@)
is everything after the command name.
"""

from __future__ import annotations

import re
import shlex

from ..core import Addon, Command
from ..resources import parse_frontmatter, resource_dirs
from ..workspace import Workspace


def expand(template: str, arg_text: str) -> str:
    try:
        args = shlex.split(arg_text)
    except ValueError:
        args = arg_text.split()
    text = template.replace("$ARGUMENTS", arg_text).replace("$@", arg_text)
    return re.sub(r"\$([1-9])", lambda m: args[int(m.group(1)) - 1]
                  if int(m.group(1)) <= len(args) else "", text)


class Templates(Addon):
    name = "templates"

    def __init__(self, workspace: Workspace):
        self.templates: dict[str, tuple[str, str]] = {}   # name -> (description, body)
        for base in resource_dirs(workspace.root, "prompts"):
            for f in sorted(base.glob("*.md")):
                meta, body = parse_frontmatter(f.read_text(encoding="utf-8"))
                self.templates[f.stem] = (meta.get("description") or f"prompt template {f.name}", body)

    def commands(self) -> dict[str, Command]:
        return {f"/{name}": Command(desc, lambda arg, _body=body: expand(_body, arg.strip()))
                for name, (desc, body) in self.templates.items()}
