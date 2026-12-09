"""
addons/teamwork.py: AGENT TEAMS. `/team <goal>`: many agents, one project.

WHAT IT DOES
------------
Phase 1, a scoping interview ("specify WHAT, not HOW"): scope, requirements,
  verification, acceptance, working directory, and which shortcuts are
  off-limits (the integrity mode). The model drafts a spec into
  ORIGINAL_REQUEST.md, and the user approves ONCE.
Phase 2, autonomous execution:
  Orchestrator  explores, then splits the goal into milestones with
                EXCLUSIVE file ownership per worker (as JSON)
  Explorer      read-only research per milestone -> a strategy
  Workers       implement in parallel, each able to write ONLY its files
  Gates         Critic (review) -> Challenger (adversarial tests) ->
                Auditor (re-runs the verification, hunts fake passes);
                a failed gate triggers one remediation round
  Successor     when the spawn budget runs out, a fresh orchestrator
                resumes from the files, not from inherited context
  Success Auditor  verifies the acceptance criteria end to end

THE IDEAS WORTH STEALING
------------------------
1. A PATTERN IS A SPEC, NOT A PROGRAM. PATTERNS below is plain data (which
   gates, may workers write, run in parallel?). Campaign.run() is the
   framework that executes any pattern. New team shape = new dict entry.
2. COORDINATION IS FILE-BASED. Agents share state through artifacts in the
   project directory (ORIGINAL_REQUEST.md, PROJECT.md, PROGRESS.md), never
   through shared memory. That is also what makes succession possible.
3. ISOLATION IS MECHANISM. Every role is a fresh build_agent() whose
   Workspace is the project directory, and a worker's Workspace only lets
   it write its own files (smartness/workspace.py: ownership). "Two workers
   never edit the same file" is enforced at the tool, not asked for in a
   prompt. (Honest limit: bash can still write anywhere in the project.)
4. EVERYTHING IS BOUNDED: milestones, steps per role, spawn budget.

WHAT I FIXED WHEN I BROUGHT IT BACK
-----------------------------------
My first version passed all its offline tests and failed every real run:
the fake client never made a worker `read` under the project root or write
under "." ownership, the two things real workers do first. The tests now
drive real tools in a real temp directory. Also: the plan JSON is validated
(a list where a dict belongs no longer crashes the run, overlapping
ownership is rejected), and the counters are locked, because parallel
workers update them from threads.
"""

from __future__ import annotations

import json
import pathlib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ..core import UI, Addon, Agent, Command, build_agent
from ..resources import user_dir
from ..workspace import Workspace, normalize
from .files import Files
from .shell import Shell

MAX_WORKERS = 3

INTEGRITY_MODES = {
    "development": ("Lenient: flags only fabricated outputs and facade implementations; "
                    "code reuse, libraries and frameworks are all permitted."),
    "demo": ("Moderate: no copying core logic from open source, no delegating core work "
             "to external tools, no reading test source to reverse-engineer behavior."),
    "benchmark": ("Maximum strictness: a fully independent, from-scratch implementation; "
                  "language standard library only."),
}
SHORTCUTS = [
    "copying core logic from open source",
    "delegating core work to external tools",
    "reading test source to reverse-engineer expected behavior",
    "using libraries/pre-built frameworks instead of a from-scratch implementation",
]

# THE PATTERN LAYER: data the framework reads (idea 1).
#   gates         verification gates per milestone, in order
#   worker_write  may workers edit files (False = read-only reviewers)
#   parallel      run worker tracks concurrently
#   single        the whole goal is one milestone (no orchestrator split)
PATTERNS = {
    "distributed":     {"gates": ("critic", "challenger", "auditor"),
                        "worker_write": True, "parallel": True, "single": False},
    "iterative":       {"gates": ("auditor",),
                        "worker_write": True, "parallel": False, "single": True},
    "document_review": {"gates": ("critic",),
                        "worker_write": False, "parallel": True, "single": False},
}

PATTERN_TASK = ("Classify this task for an agent team. Reply with EXACTLY one word: "
                "distributed (multi-file engineering work), iterative (one self-contained "
                "change), or review (multi-angle critique of a document). Task: {goal}")

SPEC_INSTRUCTION = """\
You are drafting the specification for a multi-agent team. Specify What, Not How.
Output ONLY markdown with EXACTLY these sections:
# Request
## Goal
## Requirements
## Independent Verification
## Acceptance Criteria
## Integrity Mode: {mode}
## Working Directory: {workdir}

Interview answers to incorporate:
- Scope & objectives: {scope}
- Requirements: {requirements}
- Verification: {verification}
- Acceptance criteria: {acceptance}
"""

# Role identities. Each becomes the first section of a build_agent() system
# prompt, followed by the universal core rules and the add-ons' sections.
ROLES = {
    "orchestrator": """\
You are the Project Orchestrator in an agent team. Explore the project
directory (glob/grep/read), then break the approved brief into milestones.
Reply with ONLY a JSON object, no prose and no markdown fences:
{"milestones": [{"name": "...", "goal": "...", "files": {"w1": ["src/a.py"], "w2": ["src/b.py"]}}]}
Rules:
- 2-4 milestones in dependency order.
- EXCLUSIVE FILE OWNERSHIP: no file or directory may appear under two workers.
- The last milestone integrates and runs the full verification.""",
    "explorer": """\
You are an Explorer: a READ-ONLY research agent in an agent team. Explore
with glob/grep/read only. Your final answer is a strategy for the milestone:
what exists, what to change, risks. Under 120 words.""",
    "worker": """\
You are a Worker: an implementation agent in an agent team.
Milestone: {goal}
Explorer's strategy: {strategy}
Your owned files (write/edit are REFUSED for anything else): {owned}
Scratch directory for helper scripts and notes: {scratch}
Implement the milestone in your owned files. Run the tests with bash. Keep
changes focused.
INTEGRITY MODE ({mode}): {rules}""",
    "critic": """\
You are the Critic: an independent code reviewer in an agent team. Review the
milestone's files for correctness, completeness, robustness and interface
conformance. Your final answer's FIRST LINE must be exactly PASS or ISSUES.""",
    "challenger": """\
You are the Challenger: an adversarial tester in an agent team. Write
adversarial tests (edge cases, failure paths, worst-case inputs) in {scratch},
run them with bash against the implementation, and report. Your final
answer's FIRST LINE must be exactly PASS or ISSUES.""",
    "auditor": """\
You are the Auditor: an independent investigator in an agent team.
Integrity mode: {mode}: {rules}
Re-run the project's verification yourself with bash and compare the evidence
with what the workers reported. Detect mocked passes, facade implementations
and fabricated outputs. Your final answer's FIRST LINE must be exactly PASS or FAIL.""",
    "successor": """\
You are the successor Orchestrator in an agent team: the previous one ran out
of budget and left its state in the artifacts. Read PROJECT.md and PROGRESS.md,
then confirm the remaining milestones and the current status in under 100 words.""",
    "success_auditor": """\
You are the Success Auditor: the final reviewer in an agent team. Run a full
end-to-end verification with bash: execute the acceptance checks from
ORIGINAL_REQUEST.md against the real implementation. Detect anything mocked or
skipped. Your final answer's FIRST LINE must be exactly CONFIRMED or FAILED.""",
}


class Teamwork(Addon):
    """The add-on: wiring only. The engine is Campaign (one per /team run)."""

    name = "teamwork"
    delegable = False

    def __init__(self, ui: UI, root: pathlib.Path | None = None, **campaign_options):
        self.ui = ui
        self.root = root or user_dir() / "teams"   # with everything else of yours
        self.options = campaign_options
        self.agent: Agent | None = None

    def attach(self, agent: Agent) -> None:
        self.agent = agent   # not agent.provider: /model may switch it later

    def commands(self) -> dict[str, Command]:
        return {"/team": Command("Plan a bigger goal together, then let a team of agents build it",
                                 self.run_command)}

    def run_command(self, goal: str) -> None:
        goal = goal.strip() or self.ui.ask("[team] goal")
        if not goal:
            self.ui.say("(no goal; cancelled)")
            return
        campaign = Campaign(self.agent.provider, goal, self.ui, root=self.root, **self.options)
        try:
            if campaign.interview():
                self.ui.say(campaign.run())
        except KeyboardInterrupt:
            self.ui.say("\n[team interrupted] the artifacts stay in the project directory "
                        "(PROGRESS.md shows how far it got)")


class Campaign:
    """One team run: the interview (phase 1) and the execution (phase 2)."""

    def __init__(self, provider, goal: str, ui: UI, root: pathlib.Path | None = None,
                 max_milestones: int = 8, spawn_budget: int = 24, worker_steps: int = 6):
        self.provider = provider
        self.goal = goal.strip()
        self.ui = ui
        self.root = pathlib.Path(root) if root else user_dir() / "teams"
        self.max_milestones = max_milestones
        self.spawn_budget = spawn_budget
        self.worker_steps = worker_steps
        self.mode = "development"
        self.spec: dict = {}
        self.approved = False
        self.pattern = "distributed"
        self.plan: list[dict] = []
        self.project_dir: pathlib.Path | None = None
        # Workers run in threads and all of them update these counters.
        self._lock = threading.Lock()
        self.spawns = 0            # since the last succession
        self.spawns_total = 0
        self.tokens_in = 0
        self.tokens_out = 0

    # -- plumbing ------------------------------------------------------------
    def _checkpoint(self, line: str) -> None:
        """A progress line on screen AND in PROGRESS.md (timestamped, so a
        watchdog could tell a stalled run from a slow one)."""
        self.ui.say(f"[team] {line}")
        if self.project_dir is None:
            return
        try:
            with self._lock, (self.project_dir / "PROGRESS.md").open("a", encoding="utf-8") as f:
                f.write(f"- [{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")
        except OSError:
            pass  # recording progress must never break the run

    def _agent(self, role: str, identity: str, *, write: set[str] | None = None,
               shell: bool = False, max_steps: int = 4) -> Agent:
        """A fresh, isolated role agent jailed to the project directory.
        `write`: the paths it may write (None = read-only)."""
        ws = Workspace(self.project_dir)
        addons = [Files(ws.with_writable(write), read_only=False) if write is not None
                  else Files(ws, read_only=True)]
        if shell:
            addons.append(Shell(ws))
        return build_agent(self.provider, addons, identity, max_steps=max_steps, compact=False)

    def _spawn(self, role: str, agent: Agent, task: str) -> str:
        """Run one role to completion. Failures become text, never a crash."""
        with self._lock:
            self.spawns += 1
            self.spawns_total += 1
            n = self.spawns_total
        self._checkpoint(f"{role} spawned (agent {n})")
        try:
            out = agent.run(task)
        except Exception as e:
            self._checkpoint(f"{role} failed: {type(e).__name__}: {e}")
            out = f"ERROR {role}: {e}"
        with self._lock:
            self.tokens_in += agent.ctx.total_in
            self.tokens_out += agent.ctx.total_out
        return out

    def _generate(self, prompt: str, **kw) -> str:
        """One tool-less model call (classification, spec drafting)."""
        reply = self.provider.generate(contents=[{"role": "user", "parts": [{"text": prompt}]}], **kw)
        usage = reply.get("usage") or {}
        with self._lock:
            self.tokens_in += int(usage.get("input_tokens", 0) or 0)
            self.tokens_out += int(usage.get("output_tokens", 0) or 0)
        return (reply.get("text") or "").strip()

    # -- phase 1: the interview ------------------------------------------------
    def interview(self) -> bool:
        ask = self.ui.ask
        scope = ask("Scope & objectives: what should it do, and for whom?", self.goal) or self.goal
        requirements = ask("Requirements: what must be true when it is done?",
                           "(draft them from the goal)")
        verification = ask("Independent verification: how is each requirement checked?",
                           "a test suite run via bash")
        acceptance = ask("Acceptance criteria: what counts as done?",
                         "every requirement verified green")
        workdir = ask("Project working directory:", str(self.root / _slug(self.goal)))
        self.project_dir = pathlib.Path(workdir or self.root / _slug(self.goal)).expanduser().resolve()
        self.mode = self._integrity_mode(ask(
            "Which shortcuts are off-limits? (comma-separated numbers, Enter for none)\n"
            + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(SHORTCUTS)), ""))
        self.spec = {"scope": scope, "requirements": requirements,
                     "verification": verification, "acceptance": acceptance}
        spec_text = self._draft_spec()
        try:
            self.project_dir.mkdir(parents=True, exist_ok=True)
            (self.project_dir / "ORIGINAL_REQUEST.md").write_text(spec_text, encoding="utf-8")
        except OSError as e:
            self.ui.say(f"[team] cannot write the project directory: {e}")
            return False
        self.ui.say(f"\n[team] spec: {self.project_dir / 'ORIGINAL_REQUEST.md'}\n\n"
                    + spec_text[:2000] + ("..." if len(spec_text) > 2000 else ""))
        self.approved = self.ui.confirm("Approve autonomous execution?")
        if not self.approved:
            self.ui.say("[team] not approved; nothing will run.")
        return self.approved

    @staticmethod
    def _integrity_mode(raw: str) -> str:
        picked = {t for t in re.split(r"[,\s]+", raw or "") if t}
        if len(picked) >= len(SHORTCUTS):
            return "benchmark"
        return "demo" if picked else "development"

    def _draft_spec(self) -> str:
        """Model-drafted spec; the raw interview answers if that fails, so
        the artifact always exists."""
        try:
            text = self._generate(SPEC_INSTRUCTION.format(mode=self.mode, workdir=self.project_dir,
                                                          **self.spec), max_tokens=2048)
            if text:
                return text
        except Exception as e:
            self.ui.say(f"[team] spec draft failed ({e}); using the interview answers")
        s = self.spec
        return (f"# Request\n\n## Goal\n{s['scope']}\n\n## Requirements\n{s['requirements']}\n\n"
                f"## Independent Verification\n{s['verification']}\n\n"
                f"## Acceptance Criteria\n{s['acceptance']}\n\n"
                f"## Integrity Mode: {self.mode}\n## Working Directory: {self.project_dir}\n")

    # -- phase 2: execution ------------------------------------------------------
    def run(self) -> str:
        if not self.approved:
            return ""
        self._checkpoint(f"execution started; integrity mode={self.mode}")
        self.pattern = self._select_pattern()
        self._checkpoint(f"pattern: {self.pattern}")
        self.plan = self._make_plan()
        self._write_plan()
        spec = PATTERNS[self.pattern]
        for i, ms in enumerate(self.plan, 1):
            self._checkpoint(f"milestone {i}/{len(self.plan)} started: {ms['name']}")
            self._run_milestone(ms, spec)
            self._succession_check()
        verdict = self._success_audit()
        self._checkpoint(f"Success Auditor: {verdict}")
        return "\n".join([
            f"[team] project complete: {self.project_dir}",
            f"pattern={self.pattern}  integrity={self.mode}  milestones={len(self.plan)}  "
            f"agents spawned={self.spawns_total}",
            f"API tokens: in={self.tokens_in} out={self.tokens_out}",
            f"Success Auditor: {verdict}",
            "Artifacts: ORIGINAL_REQUEST.md, PROJECT.md, PROGRESS.md"])

    def _select_pattern(self) -> str:
        """Model-driven classification. A one-word answer, but thinking models
        spend thought tokens from the same output cap, so the cap is not tiny
        and thinking is set to minimal."""
        try:
            text = self._generate(PATTERN_TASK.format(goal=self.goal), max_tokens=64,
                                  thinking_level="minimal").lower()
        except Exception:
            return "distributed"
        if "review" in text:
            return "document_review"
        return "iterative" if "iterative" in text else "distributed"

    def _single(self) -> list[dict]:
        return [{"name": "implement", "goal": self.goal, "files": {"w1": ["."]}}]

    def _make_plan(self) -> list[dict]:
        if PATTERNS[self.pattern]["single"]:
            return self._single()
        text = self._spawn("Orchestrator", self._agent("orchestrator", ROLES["orchestrator"]),
                           f"Approved brief: {self.goal}\nThe project directory is the "
                           f"workspace root. Break it into milestones now.")
        plan, problem = validate_plan(_extract_json(text or ""), self.max_milestones)
        if problem:
            self._checkpoint(f"plan rejected ({problem}); falling back to one milestone")
            return self._single()
        return plan

    def _write_plan(self) -> None:
        lines = [f"# Project plan: {_slug(self.goal)}", "",
                 f"Pattern: {self.pattern} | Integrity mode: {self.mode}", "", "## Milestones"]
        for i, ms in enumerate(self.plan, 1):
            lines.append(f"{i}. **{ms['name']}**: {ms['goal']}")
            lines += [f"   - {w} owns: {', '.join(files)}" for w, files in ms["files"].items()]
        lines += ["", "Milestones run in order; workers within one run in parallel on disjoint files."]
        try:
            (self.project_dir / "PROJECT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            self._checkpoint("plan written (PROJECT.md)")
        except OSError:
            pass

    def _run_milestone(self, ms: dict, spec: dict) -> None:
        strategy = self._spawn("Explorer", self._agent("explorer", ROLES["explorer"]),
                               f"Milestone: {ms['goal']}\nExplore the project and write the strategy.")
        jobs = list(ms["files"].items())[:MAX_WORKERS]
        if spec["parallel"] and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                list(pool.map(lambda job: self._run_worker(job, ms, strategy, spec), jobs))
        else:
            for job in jobs:
                self._run_worker(job, ms, strategy, spec)
        ok, details = self._run_gates(ms, spec["gates"])
        if not ok:
            # One remediation round: a worker owning the whole project gets
            # the gates' objections, then the gates run again.
            self._checkpoint("a gate failed; remediation round with the objections attached")
            objections = "\n".join(f"- {d}" for d in details)
            self._run_worker(("w1", ["."]), ms, strategy, spec, extra=f"\nOBJECTIONS to fix:\n{objections}")
            ok, details = self._run_gates(ms, spec["gates"])
        self._checkpoint(f"milestone finished: {ms['name']}: "
                         f"{'APPROVED' if ok else 'COMPLETED WITH ISSUES'}")
        if details:
            self._checkpoint("gate details: " + " | ".join(details))

    def _run_worker(self, job, ms, strategy, spec, extra: str = "") -> None:
        name, files = job
        scratch = f".scratch/{name}"
        owned = set(files) | {scratch}
        identity = ROLES["worker"].format(goal=ms["goal"], strategy=strategy[:800],
                                          owned=sorted(owned), scratch=scratch, mode=self.mode,
                                          rules=INTEGRITY_MODES[self.mode]) + extra
        agent = self._agent(f"worker {name}", identity, shell=True, max_steps=self.worker_steps,
                            write=owned if spec["worker_write"] else None)
        out = self._spawn(f"Worker {name}", agent,
                          f"Implement the milestone now. Owned files: {sorted(owned)}.")
        self._checkpoint(f"Worker {name} done: {out[:120]!r}")

    def _run_gates(self, ms: dict, gates) -> tuple[bool, list[str]]:
        """Every gate must pass. A gate passes when its answer's first line
        starts with PASS or CONFIRMED (the format each role prompt demands)."""
        scratch = ".scratch/gates"
        rules = INTEGRITY_MODES[self.mode]
        ok, details = True, []
        for gate in gates:
            if gate == "critic":
                agent = self._agent(gate, ROLES["critic"])
                task = f"Milestone: {ms['goal']}\nReview the project's current state for it now."
            elif gate == "challenger":
                agent = self._agent(gate, ROLES["challenger"].format(scratch=scratch),
                                    write={scratch}, shell=True, max_steps=5)
                task = f"Milestone: {ms['goal']}\nWrite and run adversarial tests in {scratch} now."
            else:
                agent = self._agent(gate, ROLES["auditor"].format(mode=self.mode, rules=rules),
                                    shell=True, max_steps=5)
                task = (f"Milestone: {ms['goal']}\nVerification plan: "
                        f"{self.spec.get('verification', 'a test suite via bash')}\n"
                        f"Re-run the checks yourself now.")
            out = self._spawn(gate.capitalize(), agent, task)
            passed = _verdict(out).startswith(("PASS", "CONFIRMED"))
            ok = ok and passed
            details.append(f"{gate}: {'PASS' if passed else out[:150]}")
            self._checkpoint(f"gate {gate}: {'PASS' if passed else 'FAILED'}")
        return ok, details

    def _succession_check(self) -> None:
        """Out of spawn budget: a fresh orchestrator resumes from the files."""
        if self.spawns < self.spawn_budget:
            return
        self._checkpoint("spawn budget reached; a fresh successor resumes from "
                         "PROJECT.md and PROGRESS.md")
        self._spawn("Successor", self._agent("successor", ROLES["successor"]),
                    "Read PROJECT.md and PROGRESS.md, then confirm the remaining milestones.")
        with self._lock:
            self.spawns = 0

    def _success_audit(self) -> str:
        out = self._spawn("Success Auditor",
                          self._agent("success_auditor", ROLES["success_auditor"],
                                      shell=True, max_steps=6),
                          f"Acceptance criteria: {self.spec.get('acceptance')}\n"
                          f"Run the end-to-end verification now.")
        return "CONFIRMED" if _verdict(out).startswith("CONFIRMED") else f"NOT CONFIRMED: {out[:200]}"


# -- plan validation (the model's JSON is untrusted input) ---------------------
def validate_plan(data, max_milestones: int = 8) -> tuple[list[dict], str]:
    """
    Model JSON -> a clean plan, or ([], reason). Every milestone needs a goal
    and a {worker: [paths]} ownership map whose entries do not overlap: two
    workers owning the same file (or a file inside the other's directory)
    is exactly what exclusive ownership exists to prevent.
    """
    if not isinstance(data, dict) or not isinstance(data.get("milestones"), list):
        return [], "no milestones list"
    plan = []
    for ms in data["milestones"][:max_milestones]:
        if not isinstance(ms, dict) or not str(ms.get("goal", "")).strip():
            continue
        files = ms.get("files")
        if not isinstance(files, dict) or not files:
            files = {"w1": ["."]}
        clean: dict[str, list[str]] = {}
        for worker, paths in files.items():
            paths = [paths] if isinstance(paths, str) else paths
            if not isinstance(paths, list):
                return [], f"worker {worker!r} has no file list"
            paths = [str(p).strip() for p in paths if isinstance(p, str) and p.strip()]
            if paths:
                clean[str(worker)] = paths
        if not clean:
            clean = {"w1": ["."]}
        overlap = _overlap(clean)
        if overlap:
            return [], f"ownership overlap: {overlap}"
        plan.append({"name": str(ms.get("name") or "milestone"), "goal": str(ms["goal"]),
                     "files": clean})
    return (plan, "") if plan else ([], "no usable milestone")


def _overlap(files: dict[str, list[str]]) -> str:
    """The first pair of entries owned by two different workers that
    overlap (same path, or one inside the other), else ""."""
    owners = [(w, normalize(p)) for w, paths in files.items() for p in paths]
    for i, (w1, a) in enumerate(owners):
        for w2, b in owners[i + 1:]:
            if w1 != w2 and (a == "." or b == "." or a == b
                             or a.startswith(b + "/") or b.startswith(a + "/")):
                return f"{w1}:{a} vs {w2}:{b}"
    return ""


def _verdict(text: str) -> str:
    """The first line of a role's answer, uppercased ("" if empty)."""
    stripped = (text or "").strip()
    return stripped.splitlines()[0].strip().upper() if stripped else ""


def _slug(goal: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", goal.lower()).split()
    return "-".join(words[:4]) or "project"


def _extract_json(text: str):
    """The first balanced {...} in `text`, parsed, else None. Models like to
    wrap JSON in prose or fences; this finds it anyway."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except ValueError:
                    return None
    return None
