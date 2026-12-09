"""
addons/skills.py: SKILLS. Know-how the agent loads only when it needs it.

THE FORMAT (the Agent Skills convention pi and Claude Code share)
-----------------------------------------------------------------
A skill is a folder with a SKILL.md:

  ~/.smartness/skills/release-notes/SKILL.md
  ---
  name: release-notes
  description: Write release notes from git history. Use when asked for a changelog.
  ---
  1. Run `git log --oneline <last-tag>..HEAD` ...
  (plus any helper files next to it: templates, scripts, examples)

THE IDEA: PROGRESSIVE DISCLOSURE
--------------------------------
Pasting every skill into the system prompt would burn the context window on
instructions that are irrelevant 99% of the time. So the prompt carries only
one line per skill (name + description, ~20 tokens), and the model calls the
`skill` tool to load the full text when a task matches. A hundred skills
cost a few thousand tokens, not a few hundred thousand. The description is
therefore the most important line: it is how the model decides.

Skills are found in ~/.smartness/skills and <project>/.smartness/skills
(a project skill overrides a personal one with the same name). Reading a
skill has effect READ: it changes nothing, it only informs.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

from ..core import READ, UI, Addon, Command, Tool, params, string
from ..resources import parse_frontmatter, resource_dirs
from ..workspace import Workspace


@dataclass
class Skill:
    name: str
    description: str
    path: pathlib.Path      # the SKILL.md


def discover_skills(root: pathlib.Path) -> dict[str, Skill]:
    skills: dict[str, Skill] = {}
    for base in resource_dirs(root, "skills"):
        for skill_md in sorted(base.glob("*/SKILL.md")):
            try:
                meta, _ = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            except OSError:
                continue
            name = meta.get("name") or skill_md.parent.name
            if meta.get("description"):          # no description = the model can't choose it
                skills[name] = Skill(name, meta["description"], skill_md)
    return skills


class Skills(Addon):
    name = "skills"

    def __init__(self, workspace: Workspace, ui: UI | None = None):
        self.ui = ui or UI()
        self.skills = discover_skills(workspace.root)
        self._tools = [Tool(
            "skill", "Load a skill's full instructions by name (see SKILLS in the system "
                     "prompt). Pass `file` to read a helper file inside the skill's folder.",
            params({"name": string("Skill name"),
                    "file": string("Optional file inside the skill folder")}, ["name"]),
            self.load, READ)] if self.skills else []

    def tools(self) -> list[Tool]:
        return self._tools

    def commands(self) -> dict[str, Command]:
        return {"/skills": Command("See the skills SmartNess can use", lambda a: self.ui.say(
            "\n".join(f"{s.name}: {s.description}\n  {s.path}" for s in self.skills.values())
            or "(no skills; add folders with a SKILL.md to ~/.smartness/skills)"))}

    def prompt(self) -> str:
        if not self.skills:
            return ""
        lines = ["SKILLS (specialized instructions; when a task matches a description, load "
                 "that skill with the skill tool BEFORE starting, then follow it)"]
        lines += [f"- {s.name}: {s.description}" for s in self.skills.values()]
        return "\n".join(lines)

    def load(self, args: dict) -> str:
        skill = self.skills.get(str(args.get("name", "")))
        if skill is None:
            return f"ERROR: no skill named {args.get('name')!r}. Available: {sorted(self.skills)}"
        folder = skill.path.parent.resolve()
        target = (folder / args["file"]).resolve() if args.get("file") else skill.path
        if not target.is_relative_to(folder) or not target.is_file():   # jailed to the folder
            return f"ERROR: {args.get('file')!r} is not a file in skill {skill.name!r}"
        text = target.read_text(encoding="utf-8", errors="replace")
        if target == skill.path:
            _, text = parse_frontmatter(text)
            helpers = sorted(p.name for p in folder.iterdir() if p.name != "SKILL.md")
            if helpers:
                text += f"\n\n[files in this skill, readable with skill(file=...): {', '.join(helpers)}]"
        return text
