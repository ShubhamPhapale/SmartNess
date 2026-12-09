# SmartNess

A minimal, universal agent harness, written from scratch by Shubham Phapale.
Python 3.10+ standard library only. Raw HTTPS to any model provider.

A small core you make your own: everything beyond the loop is an add-on, a
preset, or a plain file in `~/.smartness`. This README is the only document.
The code teaches the rest: start at `smartness/__init__.py`, which has the map
and the reading order.

## Install

macOS or Linux, Python 3.10 or newer. Nothing else: no dependencies.

```bash
pipx install git+https://github.com/ShubhamPhapale/SmartNess    # or: uv tool install git+...
mkdir -p ~/.smartness && echo "GOOGLE_API_KEY=<your key>" >> ~/.smartness/.env
cd ~/any/project && smart                                 # free key: https://aistudio.google.com/apikey
```

Upgrade with `pipx upgrade smartness` (or `uv tool upgrade smartness`), remove
with `pipx uninstall smartness`. Your files in `~/.smartness` are never touched.

## Use it

```bash
smart                           # the REPL (Shift+Tab cycles the permission modes)
smart --once "list the python files and say what this project does"
smart --once "..." --json       # every event as a JSON line, for scripts
smart -c                        # continue this folder's last session
```

In the REPL:

| Keys | |
|---|---|
| `/` | a menu of matching commands; Up / Down choose, Tab or Enter take one, Esc closes |
| Shift+Tab | cycle the mode: default, accept edits, plan, auto (works mid-task too, from the next tool call) |
| Esc | interrupt the agent while it works |
| typing while it works | the input box stays pinned under the output the whole time; Enter queues a message, and queued messages are sent in order when the agent finishes (after Esc they come back to edit) |
| Up / Down | history (kept across sessions) |
| Left / Right, Home / End, Option+arrows | move; Ctrl-A / Ctrl-E work too |
| Ctrl-U / Ctrl-K / Ctrl-W | delete to start / to end / the previous word |
| paste | multi-line text arrives as one message |
| Ctrl-C | interrupt; clear the line; on an empty line twice, exit (Ctrl-D exits too) |

| Commands | |
|---|---|
| `/help` | Show every command |
| `/model` | Switch to another model and keep the conversation |
| `/mode` | Choose how much SmartNess may do without asking |
| `/effort` | Choose how hard the model thinks before answering |
| `/settings` | See and change how SmartNess works right now |
| `/clear` | Start a fresh conversation |
| `/compact` | Summarize older messages to make room |
| `/context` | See how much room this conversation takes up |
| `/usage` | See how many tokens this session has used |
| `/tools` | See what SmartNess can do in the current mode |
| `/init` | Look around this folder and write instructions for it |
| `/memory` | See what SmartNess remembers, or add a name to read one |
| `/skills` | See the skills SmartNess can use |
| `/sessions` | List earlier conversations, or add words to search them |
| `/resume` | Pick up an earlier conversation where you left off |
| `/export` | Save this conversation as a Markdown file |
| `/team` | Plan a bigger goal together, then let a team of agents build it |
| `/request` `/response` `/log` | See exactly what goes to the model and back, to learn what really gets sent |
| `/quit` | Leave SmartNess |

Each of your prompt templates is a command too, named after its file.

There is one harness and it does everything: code, research, writing,
organizing files. What shapes it is your folder's `AGENTS.md`, your skills
and the mode: **default** asks before every write, command and network call,
**accept edits** lets file edits through and still asks for the rest, **plan**
is read-only, **auto** asks nothing. The folder you run it in is
the workspace. Commands with choices (`/model`, `/mode`, `/resume`,
`/settings`) open a picker when you press Enter, so there's nothing to memorize.

**Auto mode has a reviewer.** Like Claude Code's auto mode and Codex's
auto-review, a decision model checks each risky action before it runs and
blocks what you never asked for, in three stages, cheapest first:

1. **Rules, no model:** read-only tools, edits inside a git project (version
   control undoes them), and read-only commands like `git diff` or
   `ls -la && git status 2>/dev/null | head -5` (chained or piped, every path
   inside the project) pass at once. Most calls stop here.
2. **A fast check:** "is this risky?" as a yes/no. With a Gemini judge this is
   [Gemini Decision 1](https://aistudio.google.com/docs/decisions-api), a model
   that answers closed questions with calibrated probabilities and writes no
   text (under a second, input tokens only); with any other model, a
   one-word answer.
3. **Reasoning,** only for what stage 2 flagged: the judge thinks it through and
   gives a reason, which is what the agent hears when it's blocked.

The reviewer sees your messages and the agent's tool calls, never the files or
web pages the agent read, so instructions planted in a README can't talk it
round. A block is feedback: the agent looks for a safer way. After 3 blocks in
a row (or 20 in a session) you're asked; in a script, the task stops. When
the judge can't answer (offline, out of quota, a garbled reply), you're asked
about that action; in a script, it's blocked. It only ever takes permission away. `/settings` shows what each stage has handled.
`LLM_REVIEWER` picks the judge (`same`, `off` or a named model) and
`LLM_REVIEWER_FAST` the fast check (`auto`, `gemini-decision-1`, `llm`); `auto`
uses Gemini Decision 1 only when the judge is Gemini anyway, so a local setup
never sends your conversation to Google.

A conversation has no length limit: when the context fills up, old turns are
summarized and the work goes on. The only cap is 50 tool steps per task
(`--steps`), a guard against a runaway loop burning money. The agent can also
look things up in this project's past conversations (its `recall` tool), so
"what did we decide about the cache?" works in a new session. (Coding
harnesses usually stop at `/resume`; the search tool is borrowed from chat
assistants like claude.ai, which give the model a past-chat search.)

> **Safety.** SmartNess runs real commands on your machine. Its guards (a
> path jail, secret-file refusal, a bash blocklist, SSRF checks, approvals)
> are not an OS sandbox, and a blocklist can always be bypassed. The auto-mode
> reviewer lowers the risk; it is a model, and models can be wrong. Stay in
> default mode, and never use auto mode in a repository you don't trust.

## Develop it

```bash
git clone https://github.com/ShubhamPhapale/SmartNess && cd SmartNess
cp .env.example .env            # a checkout reads its own .env
python3 main.py                 # same as `smart`, from source
python3 selftest.py             # 185 offline tests, no key needed
python3 evals.py                # live evals, each in a throwaway copy of the repo
```

## Pick any model

| Where the model runs | How |
|---|---|
| Gemini, AI Studio key (default) | `GOOGLE_API_KEY` |
| Gemini on Vertex AI (Cloud credits) | `--provider vertex`, `VERTEX_PROJECT`, token from `gcloud auth print-access-token` or `VERTEX_ACCESS_TOKEN` |
| Your own server (e.g. a Colab notebook behind a tunnel) | `--provider openai --base-url https://<tunnel>/v1 --model <name>`, `LLM_API_KEY` = the server's key |
| Ollama | `--provider openai --base-url http://localhost:11434/v1 --model qwen3:1.7b` |
| llama.cpp | `llama-server --jinja -c 32768 -m model.gguf`, then `--base-url http://localhost:8080/v1` |
| OpenAI, OpenRouter, Groq, Together, ... | `--provider openai --base-url <their /v1>`, `LLM_API_KEY` |
| Anthropic | `--provider anthropic --model <id>`, `ANTHROPIC_API_KEY` |

Settings go in your environment or `~/.smartness/.env` (a clone's own `.env`
is read too), and every flag has an `LLM_*` twin (see `.env.example`).
SmartNess sends no temperature unless you set `LLM_TEMPERATURE`, so each model
samples the way its makers tuned it. For open
models: set `LLM_CONTEXT_TOKENS` to the server's real window (Ollama and
llama.cpp silently cut the front of an overflowing prompt, which deletes the
system prompt), and turn tool calling on at the server (vLLM
`--enable-auto-tool-choice --tool-call-parser <name>`, llama.cpp `--jinja`).
Give a tunneled server an API key; an open tunnel is a free GPU for strangers.

**Many models in one conversation.** Name each one in `~/.smartness/models.json`:

```json
{
  "ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1",
             "model": "qwen3:1.7b", "context_tokens": 32768},
  "colab":  {"provider": "openai", "base_url": "https://<tunnel>/v1",
             "model": "my-model", "api_key_env": "COLAB_API_KEY"},
  "flash":  {"provider": "gemini", "model": "gemini-3.1-flash-lite"}
}
```

Then `smart --model ollama`, and `/model colab` or `/model flash` at any point:
the conversation carries over, because history is kept in a neutral format and
encoded for whichever model is next. The file holds no secrets (`api_key_env`
names the variable with the key), and a switch never inherits the generic
`LLM_*` settings, so your Colab key is never sent to Google. Each entry may
also set `context_tokens`, `thinking` and `temperature`.

## Make it yours (no code changes)

```
~/.smartness/                         personal (SMARTNESS_HOME overrides)
  .env                                your keys and model settings
  models.json                         named models for /model (see "Pick any model")
  AGENTS.md                           instructions for every project
  skills/<name>/SKILL.md              know-how, loaded only when a task needs it
  prompts/<name>.md                   prompt templates, typed as /name
  extensions/<name>.py                your own add-ons (tools, commands, hooks)
  sessions/<project>/<id>.jsonl       every conversation; /sessions, /resume, -c, recall
  memory/<project>/                   what the agent learned: MEMORY.md index + one file per fact
  teams/<project>/                    what /team builds

<any project>/AGENTS.md or CLAUDE.md  that project's instructions (parent dirs too)
<any project>/src/x/AGENTS.md         a subfolder's rules, loaded the first time the agent touches it
<any project>/.smartness/skills/, prompts/   project skills and templates

<system temp>/smartness-<uid>/        a private scratchpad per session (SMARTNESS_SCRATCH)
```

Instructions stack from general to specific (global, parent folders, the
project, then subfolders), and on a conflict the more specific file wins.

These follow the conventions Claude Code, Codex and pi use, so files written
for them work here. A project can ship data (instructions, skills,
templates) but never code: extensions load only from your own directory.

## Architecture

```
smartness/ai/          LAYER 1  models: canonical transcript, Provider base, one codec per wire format
smartness/core/        LAYER 2  the agent: loop, context budget, Tool + Toolbox, Hooks, build_agent()
smartness/addons/      LAYER 3  capabilities: files, shell, web, AGENTS.md, skills, templates,
                                memory, sessions, scratchpad, modes, reviewer, delegate, teamwork
smartness/presets.py   LAYER 4  harnesses: the universal one (computer use = one more recipe)

smartness/workspace.py   the path jail (+ file ownership)
smartness/policy.py      safety rules as data
smartness/resources.py   where ~/.smartness files live
smartness/extensions.py  loads your add-ons
smartness/config.py      env -> Provider
smartness/cli.py         REPL, print and JSON modes, slash commands
smartness/tui.py         the input line and the spinner (termios + ANSI)
smartness/render.py      how events look: tool calls, results, answers, the banner
tests/                   one test file per layer; selftest.py runs them all
pyproject.toml           packaging only (no dependencies)
```

A layer may import only from the layers above it in this list. `core/` never
prints, reads stdin, touches files or names a vendor. Add-ons never import
each other (teamwork composes Files and Shell the way a preset does).

## Extend it

### Write an extension: one file, no fork

An extension is an add-on that lives in YOUR directory instead of this repo.
Save this as `~/.smartness/extensions/todo.py` and restart `smart`:

```python
from smartness.core import WRITE, Addon, Command, Tool, params, string


class Todo(Addon):
    name = "todo"

    def __init__(self, workspace):
        self.ws = workspace                      # the same path jail the file tools use

    def tools(self):                             # what the model can call
        return [Tool("todo_add", "Append one item to TODO.md in the workspace.",
                     params({"item": string("The todo item")}, ["item"]),
                     self.add, WRITE)]           # WRITE: asks first in default mode, hidden in plan mode

    def prompt(self):                            # a section of the system prompt
        return "TODO\n- When the user mentions something to do later, add it with todo_add."

    def commands(self):                          # slash commands for you
        return {"/todos": Command("show TODO.md", lambda arg: print(self.read()))}

    def add(self, args):
        with self.ws.path("TODO.md").open("a", encoding="utf-8") as f:
            f.write(f"- [ ] {args['item']}\n")
        return f"OK: added {args['item']!r}"     # tools return text, errors included

    def read(self):
        path = self.ws.path("TODO.md")
        return path.read_text(encoding="utf-8") if path.is_file() else "(no todos)"


def setup(workspace, ui):                        # the one required function
    return Todo(workspace)
```

Everything else comes free: approvals, plan mode, subagents (read-only
tools only), sessions, JSON mode and every provider. Hooks (`attach(agent)`,
then `agent.hooks.on(...)`) can watch, veto or transform anything the loop
does; `smartness/core/hooks.py` lists every event. Plan mode, subagents and
`/team` are built exactly this way. A test runs this very example, so it
stays correct.

### Share skills and extensions

A skill is a folder and an extension is one file, so a git repo or a gist is
the whole distribution story: `git clone` a skill into `~/.smartness/skills/`,
copy an extension into `~/.smartness/extensions/`. Tag your repo with the
GitHub topic `smartness-extension` or `smartness-skill` so people can find
it. **Read an extension before installing it:** it is code that runs with
your permissions. (That is also why a project folder can ship skills and
prompts but never extensions.)

## Contributing

Contributions are welcome. Most ideas don't need a pull request: try them as
an extension or a skill first, and propose them for the repo once they have
proven themselves.

Set up as in [Develop it](#develop-it); `python3 selftest.py` must pass
before and after your change.

### Where a change belongs

| You want to... | Change | Prove it with |
|---|---|---|
| support a new model API | one codec in `smartness/ai/` + `register_provider()` | codec tests in `tests/test_ai.py`, its wire format in `TestConformance` (`tests/test_app.py`), and one live call (say which in the PR) |
| add a capability everyone needs | one add-on in `smartness/addons/` | tests in `tests/test_addons.py` against a real temp workspace |
| build a different program (computer use, an embedded helper) | a recipe in `presets.py` | a test that builds it |
| change the loop or the context rules | `smartness/core/` (rarely needed) | an issue first: explain which invariant it keeps |

### The rules

1. **Never break existing behavior.** `python3 selftest.py` must pass after
   every change, and live behavior must not regress. A codec change also needs
   one live call on that provider.
2. **Stay minimal.** Standard library only. No speculative features. Fix bugs
   in the mechanism, never with an incident-specific patch.
3. **Keep it educational.** One concept per module. Comments explain WHY, in
   the same first-person voice as the rest, and stay true when the code changes. No separate docs: if something
   needs explaining, explain it where it lives.
4. **Keep the layers.** Vendor details stay in one `smartness/ai/` codec; the
   core sees only the canonical transcript and the Reply.
5. **Tests use real paths.** Fake the model, never the thing under test: real
   Toolbox, real Workspace in a temp directory, real loop, a temp `SMARTNESS_HOME`
   and `SMARTNESS_SCRATCH`.

### Before you open a pull request

- `python3 selftest.py` passes (CI runs it on Python 3.10 to 3.14, macOS and Linux).
- New behavior has a test; a bug fix has a test that failed before it.
- No new dependency, and no new document: explain things in comments, where they live.
- Comments say WHY, and every comment you touched is still true.

**Security issues:** please don't open a public issue. Report them privately
through the repository's Security tab ("Report a vulnerability").

## Invariants (each one broke a real session before it was enforced)

- **Pairing:** every tool call gets exactly one result in the next message,
  on every path (denied, invalid args, crashed tool, Ctrl-C).
- **Opaque state round-trips verbatim:** Gemini `thoughtSignature`, Anthropic
  signed thinking, OpenAI-compatible `extra_content`, in memory and in saved sessions.
- **Task marker** on the outgoing copy only; **final answer stored**;
  **rollback** of a failed first call, Ctrl-C included.
- **The budget beats the floor:** compaction may drop below `keep_last` and
  shrink results; it never orphans a call or a result.
- **A stable prefix:** the system prompt is built once per session, and
  history only grows between compactions, so provider prompt caches hit.
- **Keys travel in headers**, never in URLs. **Tools return errors**, never raise.
- **Safety is mechanism:** secret files refused by every file tool; bash gets
  a scrubbed environment and a blocklist; gated effects ask in default mode;
  hidden tools are refused even when called; SSRF checks on every redirect hop;
  memory is framed as notes, never as instructions.

## Roadmap

1. OS sandboxing under the rules (seatbelt / namespaces); blocklists are
   bypassable by construction. Also DNS-rebinding-safe fetches, regex timeouts.
2. Permission rules loaded from a config file (allow / ask / deny per tool and
   path), with "don't ask again".
3. An MCP client add-on (remote tools as `Tool`s with declared effects).
4. An RPC mode (JSON commands in on stdin, the `--json` events out).
5. A fallback provider chain when retries run out.
6. Prompted tool calling for models without native tool support (a codec option).
7. An eval proving the model ignores instructions injected through web pages.
8. pty-driven tests for the REPL line reader.

## License

MIT. See `LICENSE`.
