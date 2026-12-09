"""
SmartNess: a minimal, universal agent harness, written from scratch by
Shubham Phapale. Python 3.10+ standard library only. Raw HTTPS to any model.

I built this to understand, line by line, what Claude Code, Cursor and pi
actually do. The answer fits in four layers, and each layer only depends on
the ones above it in this list:

  1. smartness/ai/       talking to models: one canonical transcript, one codec
                       per wire format (Gemini, Vertex, OpenAI-compatible
                       servers like my Colab/Ollama/llama.cpp ones, Anthropic),
                       plus a client for Gemini's yes/no decision model
  2. smartness/core/     the agent: the loop, the context budget, the tool
                       contract, and the hooks add-ons plug into
  3. smartness/addons/   capabilities: files, shell, web, AGENTS.md, skills,
                       prompt templates, memory, sessions, permission modes,
                       the auto-mode reviewer, subagents, agent teams; each
                       one independent
  4. smartness/presets.py  harnesses: the universal one, plus the pattern for
                       other programs on the same core (computer use, ...)

  plus  workspace.py   the path jail every file-touching add-on shares
        policy.py      the safety rules, as data
        resources.py   where YOUR files live (~/.smartness, <project>/.smartness)
        extensions.py  your own add-ons, loaded from ~/.smartness/extensions
        config.py      environment -> a provider (the only place settings are read)
        cli.py         the terminal: REPL, print mode, JSON mode, slash commands
        tui.py         the input line (editing, history, paste) and the spinner
        render.py      what the events look like: calls, results, answers, the banner

THE PI IDEA: A SMALL CORE YOU MAKE YOUR OWN
-------------------------------------------
The core is just the loop. Everything a person would want to change is an
add-on, a preset, or a plain file in ~/.smartness: AGENTS.md for standing
instructions, skills/ for know-how, prompts/ for /commands, extensions/ for
code. Plan mode, subagents and agent teams are add-ons like any other: a
preset that doesn't want them leaves them out.

READING ORDER (each file teaches one idea, top to bottom)
---------------------------------------------------------
  ai/transcript.py      the one conversation format, and the pairing rule
  ai/provider.py        encode -> POST with retries -> decode (+ SSE)
  ai/gemini.py, ai/openai_compat.py, ai/anthropic.py   what really differs
  core/tool.py          a tool = schema + run + effect
  core/hooks.py         watch / veto / transform
  core/agent.py         THE LOOP
  core/context.py       why long sessions don't explode
  core/addon.py         add-ons, the UI port, build_agent()
  addons/*.py           one capability each (files, then the "personal" ones:
                        context_files, skills, templates, memory, sessions)
  addons/reviewer.py    who approves tool calls when nobody is asked
  ai/decisions.py       a model that answers yes/no with a probability
  resources.py, extensions.py   how a user customizes without forking
  presets.py            harnesses as recipes
  cli.py                a front end is just an observer
  tui.py                what a terminal really sends when you press a key
  render.py             streaming output that still looks good

SOLID, concretely
-----------------
  S  every module has one reason to change (a codec changes when a vendor's
     API does; the loop never does)
  O  new provider = register_provider(); new capability = a new add-on;
     new harness = a new preset. The loop is never edited for any of them.
  L  every Provider passes the same conformance test (TestConformance in
     tests/test_app.py): the real loop produces the same history on all of them
  I  an add-on implements only the hooks it needs; a tool is three fields
  D  the loop depends on abstractions (generate(), Toolbox, Hooks); add-ons
     reach the human through the UI port, never through input()/print()
"""

__version__ = "0.1.0"
