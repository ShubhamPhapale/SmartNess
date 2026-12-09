"""
tests/test_teamwork.py: agent teams, end to end, against REAL tools in a
real temp project directory. Only the model is scripted.

The two cases my first version never tested, and failed in every real run:
  - a worker READS a file under the project root (its jailed workspace)
  - a worker WRITES under "." ownership (iterative pattern, remediation)
Both are exercised by every campaign below.
"""

from __future__ import annotations

import ast
import json
import re
import threading

from smartness.addons.teamwork import Campaign, Teamwork, validate_plan
from smartness.core import UI, build_agent

from .helpers import TempWorkspace, reply_call, reply_text

PLAN = {"milestones": [{"name": "core", "goal": "build core",
                        "files": {"w1": ["src/core.py"], "w2": ["src/util.py"]}}]}


class TeamUI(UI):
    def __init__(self, approve=True):
        self.approve, self.said, self.questions = approve, [], []

    def say(self, text):
        self.said.append(text)

    def ask(self, question, default=""):
        self.questions.append(question)
        return default

    def confirm(self, question):
        return self.approve


class TeamProvider:
    """Answers by ROLE (the system prompt's identity), thread-safe because
    workers run in parallel. Workers really read and really write."""

    context_tokens = None

    def __init__(self, plan=PLAN, pattern="distributed", auditor="PASS\nverified"):
        self.plan, self.pattern, self.auditor = plan, pattern, auditor
        self.lock = threading.Lock()
        self.roles, self.worker_reads, self.worker_writes = [], [], []

    def generate(self, contents, system_text="", **kw):
        first = contents[0]["parts"][0].get("text", "")
        role = self._role(system_text, first)
        with self.lock:
            self.roles.append(role)
        if role == "spec":
            return reply_text("# Request\n## Goal\nbuild it")
        if role == "classify":
            return reply_text(self.pattern)
        if role == "worker":
            return self._worker(contents, first)
        return reply_text({
            "orchestrator": json.dumps(self.plan), "explorer": "strategy: write the files",
            "critic": "PASS\nlooks right", "challenger": "PASS\nedge cases hold",
            "auditor": self.auditor, "successor": "remaining: none",
            "success": "CONFIRMED\nall acceptance checks pass"}[role])

    @staticmethod
    def _role(system_text, first):
        if "drafting the specification" in first:
            return "spec"
        if "Classify this task" in first:
            return "classify"
        for marker, role in (("the Project Orchestrator", "orchestrator"), ("an Explorer", "explorer"),
                             ("a Worker", "worker"), ("the Critic", "critic"),
                             ("the Challenger", "challenger"), ("the Auditor", "auditor"),
                             ("the successor Orchestrator", "successor"),
                             ("the Success Auditor", "success")):
            if system_text.startswith(f"You are {marker}"):
                return role
        raise AssertionError(f"unknown role: {system_text[:60]!r}")

    def _worker(self, contents, first):
        step = len(contents)
        if step == 1:
            return reply_call("read", {"path": "ORIGINAL_REQUEST.md"})
        result = contents[-1]["parts"][0]["functionResponse"]["response"]["result"]
        if step == 3:
            with self.lock:
                self.worker_reads.append(result)
            owned = ast.literal_eval(re.search(r"Owned files: (\[.*?\])", first).group(1))
            target = next(p for p in owned if not p.startswith(".scratch"))
            return reply_call("write", {"path": "fix.txt" if target == "." else target,
                                        "content": "x = 1\n"})
        with self.lock:
            self.worker_writes.append(result)
        return reply_text("implemented")


class TestTeamwork(TempWorkspace):
    def _campaign(self, provider, approve=True, **kw):
        ui = TeamUI(approve)
        c = Campaign(provider, "build a tiny library", ui, root=self.root, **kw)
        return c, ui

    def _run(self, provider, **kw):
        c, ui = self._campaign(provider, **kw)
        self.assertTrue(c.interview())
        return c, ui, c.run()

    def test_distributed_run_real_reads_and_parallel_owned_writes(self):
        provider = TeamProvider()
        c, ui, report = self._run(provider)
        project = c.project_dir
        self.assertTrue((project / "src/core.py").is_file())
        self.assertTrue((project / "src/util.py").is_file())
        self.assertEqual(len(provider.worker_reads), 2)
        for result in provider.worker_reads:          # read works under the project root
            self.assertIn("# Request", result)
        self.assertTrue(all(w.startswith("OK") for w in provider.worker_writes))
        for artifact in ("ORIGINAL_REQUEST.md", "PROJECT.md", "PROGRESS.md"):
            self.assertTrue((project / artifact).is_file(), artifact)
        self.assertIn("w1 owns: src/core.py", (project / "PROJECT.md").read_text())
        self.assertIn("Success Auditor: CONFIRMED", report)
        self.assertIn("APPROVED", "\n".join(ui.said))
        # orchestrator, explorer, 2 workers, 3 gates, success auditor
        self.assertEqual(c.spawns_total, 8)

    def test_iterative_worker_owns_the_whole_project(self):
        provider = TeamProvider(pattern="iterative")
        c, _, report = self._run(provider)
        self.assertEqual(c.pattern, "iterative")
        self.assertTrue((c.project_dir / "fix.txt").is_file())   # "." ownership can write
        self.assertNotIn("orchestrator", provider.roles)

    def test_failed_gate_triggers_one_remediation_round(self):
        provider = TeamProvider(auditor="FAIL\nthe tests were mocked")
        c, ui, _ = self._run(provider)
        said = "\n".join(ui.said)
        self.assertIn("remediation round", said)
        self.assertIn("COMPLETED WITH ISSUES", said)
        self.assertTrue((c.project_dir / "fix.txt").is_file())   # the remediation worker wrote
        self.assertEqual(provider.roles.count("auditor"), 2)

    def test_unapproved_runs_nothing(self):
        provider = TeamProvider()
        c, _ = self._campaign(provider, approve=False)
        self.assertFalse(c.interview())
        self.assertEqual(c.run(), "")
        self.assertEqual(provider.roles, ["spec"])

    def test_a_bad_plan_falls_back_to_one_milestone(self):
        overlapping = {"milestones": [{"name": "m", "goal": "g",
                                       "files": {"w1": ["src"], "w2": ["src/a.py"]}}]}
        c, ui, _ = self._run(TeamProvider(plan=overlapping))
        self.assertEqual(c.plan[0]["files"], {"w1": ["."]})
        self.assertIn("ownership overlap", "\n".join(ui.said))

    def test_succession_when_the_spawn_budget_runs_out(self):
        provider = TeamProvider()
        self._run(provider, spawn_budget=2)
        self.assertIn("successor", provider.roles)

    def test_integrity_modes(self):
        self.assertEqual(Campaign._integrity_mode("1,2,3,4"), "benchmark")
        self.assertEqual(Campaign._integrity_mode("2"), "demo")
        self.assertEqual(Campaign._integrity_mode(""), "development")

    def test_team_command_through_the_addon(self):
        ui = TeamUI()
        team = Teamwork(ui, root=self.root)
        build_agent(TeamProvider(pattern="iterative"), [team], "ID")
        team.run_command("build a tiny library")
        self.assertIn("project complete", "\n".join(ui.said))
        self.assertTrue((self.root / "build-a-tiny-library" / "fix.txt").is_file())
        self.assertIn("/team", team.commands())


class TestPlanValidation(TempWorkspace):
    def test_validate_plan(self):
        ok, why = validate_plan(PLAN)
        self.assertEqual((ok[0]["files"]["w2"], why), (["src/util.py"], ""))
        self.assertEqual(validate_plan({"milestones": [{"goal": "g", "files": {"w1": "a.py"}}]})[0][0]
                         ["files"], {"w1": ["a.py"]})                  # a bare string is coerced
        self.assertEqual(validate_plan({"milestones": [{"goal": "g", "files": ["a.py"]}]})[0][0]
                         ["files"], {"w1": ["."]})                     # a list where a dict belongs
        self.assertIn("overlap", validate_plan({"milestones": [{"goal": "g", "files": {
            "w1": ["."], "w2": ["b.py"]}}]})[1])
        self.assertEqual(validate_plan(None)[1], "no milestones list")
        self.assertEqual(validate_plan({"milestones": [{"name": "no goal"}]})[1], "no usable milestone")
