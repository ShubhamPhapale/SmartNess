#!/usr/bin/env python3
"""
evals.py: the eval set. Harnesses improve via evals, not vibes.
(The offline mechanism tests live in tests/; these call a LIVE model.)

Run:
  python3 evals.py                                       # default provider (.env)
  python3 evals.py --provider openai --base-url http://localhost:11434/v1 --model qwen3:4b
  python3 evals.py --provider gemini --model gemini-3.1-flash-lite

WHAT MAKES THESE EVALS TRUSTWORTHY
----------------------------------
1. SAME CLIENT, SAME HARNESS AS THE REPL. The provider comes from
   config.make_client and the agent from presets.PRESETS, exactly like
   cli.py, so evals test what you actually run (--preset picks which).
2. SANDBOXED. Each eval runs in a fresh throwaway COPY of the repo: the
   agent's Workspace is that copy, so every tool (and every subagent) is
   jailed there, and SMARTNESS_HOME points at a throwaway user dir. The
   model can't litter the repo or my real memory and sessions, and every
   eval starts from identical files (independence).
3. DETERMINISTIC, EXACT CHECKERS over (answer, sandbox): "lists every python
   file", "states the exact line count". No substring luck, no LLM judge.
4. COMPARABLE ACROSS PROVIDERS. Same tasks, same checkers, any --provider:
   the pass count is how you compare Gemini vs your Colab model vs Ollama.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from smartness.config import ConfigError, load_dotenv, make_client  # noqa: E402
from smartness.core import UI  # noqa: E402
from smartness.presets import PRESETS  # noqa: E402
from smartness.workspace import Workspace  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent
# What the sandbox copy leaves out: secrets, caches, user data, unrelated dirs.
SANDBOX_IGNORE = shutil.ignore_patterns(
    ".env", ".git", "__pycache__", ".smartness", ".DS_Store",
    "temp", "notes")


def make_sandbox() -> pathlib.Path:
    """A throwaway copy of the repo, plus a throwaway user dir next to it
    (SMARTNESS_HOME): an eval must not see my personal AGENTS.md, skills or
    memory, or it measures my setup instead of the harness, and its
    sessions must not pile up in my real ~/.smartness."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="smartness-eval-")).resolve()
    shutil.copytree(REPO, tmp / "ws", ignore=SANDBOX_IGNORE)
    (tmp / "home").mkdir()
    os.environ["SMARTNESS_HOME"] = str(tmp / "home")
    os.environ["SMARTNESS_SCRATCH"] = str(tmp / "scratch")
    return tmp / "ws"


# --- deterministic checkers: (answer, sandbox) -> (ok, evidence) ------------

def check_files_listed(answer: str, ws: pathlib.Path):
    """E1 tool discovery: every python file's relative path is named."""
    want = sorted(str(p.relative_to(ws)) for p in ws.rglob("*.py"))
    missing = [f for f in want if f not in answer]
    return not missing, f"missing {missing[:5]}{'...' if len(missing) > 5 else ''}"


def check_loop_explained(answer: str, ws: pathlib.Path):
    """E2 ReAct grounding: cites agent.py with at least one file:line ref."""
    ok = re.search(r"agent\.py:\d+", answer) is not None
    return ok, "no agent.py:<line> reference"


def check_file_created(answer: str, ws: pathlib.Path):
    """E3 acting on the world: exact file content inside the sandbox."""
    p = ws / "notes" / "hello.txt"
    got = p.read_text().strip() if p.is_file() else None
    return got == "hello from evals", f"file content {got!r}"


def check_definition_found(answer: str, ws: pathlib.Path):
    """E4 exploration: names the defining module AND its line."""
    line = next(i for i, l in enumerate((ws / "smartness/core/context.py").read_text().splitlines(), 1)
                if l.startswith("def estimate_tokens_for_contents"))
    ok = "context.py" in answer and re.search(rf"\b{line}\b", answer) is not None
    return ok, f"expected context.py and line {line}"


def check_line_count(answer: str, ws: pathlib.Path):
    """E5 read + report: the EXACT line count, not just any digit."""
    n = len((ws / "smartness/core/hooks.py").read_text().splitlines())
    return re.search(rf"\b{n}\b", answer) is not None, f"expected {n}"


EVALS = [
    ("List every python file in this workspace by its full relative path.",
     check_files_listed),
    ("Read smartness/core/agent.py and explain the agent loop in 3 bullets with file:line refs.",
     check_loop_explained),
    ("Create notes/hello.txt containing exactly: hello from evals",
     check_file_created),
    ("Find where estimate_tokens_for_contents is defined; report the file and line number.",
     check_definition_found),
    ("How many lines does smartness/core/hooks.py have? Reply with the exact number.",
     check_line_count),
]


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="live evals (any provider)")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--preset", default="universal", choices=sorted(PRESETS))
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between evals (rate limits)")
    args = ap.parse_args()
    try:
        client = make_client(args.provider, args.model, args.base_url)
    except ConfigError as e:
        print(f"[config] {e}", file=sys.stderr)
        return 2
    print(f"evals on {client.describe()}")

    passed = 0
    for i, (task, check) in enumerate(EVALS, 1):
        ws = make_sandbox()
        try:
            # fresh agent AND fresh files per eval: evals must be independent.
            # Headless UI + auto mode: nobody is there to answer a y/n.
            agent = PRESETS[args.preset](client, UI(), Workspace(ws), mode="auto",
                                         max_steps=args.steps)
            try:
                answer = agent.run(task)
                ok, evidence = check(answer, ws)
            except Exception as e:
                answer, ok, evidence = f"[error] {e}", False, "exception"
        finally:
            shutil.rmtree(ws.parent, ignore_errors=True)
        passed += ok
        print(f"eval {i}/{len(EVALS)}: {'PASS' if ok else 'FAIL'}: {task[:60]}")
        if not ok:
            # an eval harness must surface its evidence
            print(f"         why: {evidence}\n         answer: {answer[:200]!r}")
        time.sleep(args.pause)

    print(f"\n{passed}/{len(EVALS)} passed on {client.name}:{client.model}")
    print("Workflow: change a prompt or a mechanism, re-run, compare.")
    return 0 if passed == len(EVALS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
