"""
core/tool.py: what a TOOL is, and the box the loop dispatches from.

THE CORE IDEA (how Claude Code / Cursor tools work)
---------------------------------------------------
The model cannot touch your computer. It can only emit a structured request:
  {"functionCall": {"name": "read", "args": {"path": "main.py"}}}
The harness executes that locally and sends the output back as text. That
request -> execute -> respond cycle IS the agent loop (core/agent.py).

So a tool is just two halves plus one label:
  1. SCHEMA   name + description + JSON Schema of the args. Sent to the
              model so it knows what it CAN call. Standard lowercase JSON
              Schema; each codec translates it (Gemini uppercases types).
  2. RUN      a plain function(args: dict) -> str that runs locally.
              ERRORS ARE OUTPUT: a tool returns an error string instead of
              raising, so the MODEL can read it and self-correct. That
              error-as-feedback loop is the heart of "agentic".
  3. EFFECT   what the tool does to the world: read | write | exec |
              network | persist. Policies key off the EFFECT, never off a
              tool's name. That is what keeps the core universal: a future
              computer-use tool "click" just declares effect "exec" and plan
              mode, approvals and subagent filters all treat it correctly
              without a single new line.

WHY A DATACLASS AND NOT A CLASS HIERARCHY
-----------------------------------------
A tool has no behavior beyond `run`. Composition (a function in a field)
beats inheritance here: add-ons build tools as closures over their own
state (a Workspace, a provider), and nothing needs to subclass anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

# The effect vocabulary. Small on purpose: each word answers "what could go
# wrong if the model misuses this tool?"
READ = "read"         # observes local state only (safe to auto-run, plan mode)
WRITE = "write"       # changes files
EXEC = "exec"         # runs programs, or acts on the machine
NETWORK = "network"   # sends data to the outside world (exfiltration channel)
PERSIST = "persist"   # writes into every FUTURE session (prompt injection channel)
EFFECTS = (READ, WRITE, EXEC, NETWORK, PERSIST)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict], str]
    # A fixed effect, or a function of the args (memory: "view" vs "save").
    effect: str | Callable[[dict], str] = READ

    def schema(self) -> dict:
        """The canonical schema sent to the model."""
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters}

    def effect_of(self, args: dict) -> str:
        return self.effect(args or {}) if callable(self.effect) else self.effect

    @property
    def read_only(self) -> bool:
        """Read-only no matter the args. An args-dependent effect counts as
        NOT read-only: when unsure, a safety filter must say no."""
        return self.effect == READ


# -- tiny JSON Schema builders, so a tool table reads like a table -----------
def string(desc: str = "") -> dict:
    return {"type": "string", **({"description": desc} if desc else {})}


def integer(desc: str = "") -> dict:
    return {"type": "integer", **({"description": desc} if desc else {})}


def params(properties: dict, required: Iterable[str] = ()) -> dict:
    """The `parameters` object of a tool schema."""
    return {"type": "object", "properties": properties, "required": list(required)}


class Toolbox:
    """
    An ordered registry of tools: what the model can see, and dispatch.

    One per agent. Subagents get a FILTERED COPY (subset), never the parent's
    box itself, so no agent can change another agent's tools.
    """

    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.add(t)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"two tools are both named {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def subset(self, keep: Callable[[Tool], bool]) -> "Toolbox":
        """A new Toolbox with only the tools `keep` accepts."""
        return Toolbox(t for t in self if keep(t))

    def run(self, name: str, args) -> str:
        """
        Dispatch one call. Every failure becomes a string the model can read:
        unknown tool, malformed args, or a tool that raised anyway.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool {name!r}. Available: {sorted(self._tools)}"
        if not isinstance(args, dict):
            return f"ERROR: args must be an object, got {type(args).__name__}"
        try:
            return tool.run(args)
        except Exception as e:  # defensive: tools should return errors, not raise
            return f"ERROR {name}: {type(e).__name__}: {e}"
