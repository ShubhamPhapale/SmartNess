"""
tests/test_app.py: LAYER 4 and the edges. Config, presets, the CLI, evals,
and THE test that proves "universal": conformance across every codec.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pathlib
import shutil
import tempfile
import time
import unittest
from unittest import mock

from smartness.ai import PROVIDERS
from smartness.addons import Teamwork
from smartness.cli import JsonRenderer, Renderer, Repl, TerminalUI
from smartness.config import ConfigError, load_dotenv, make_client
from smartness.core import UI
from smartness.presets import PRESETS

from smartness.workspace import Workspace

from .helpers import Scripted, TempWorkspace, assert_no_orphans, json_response, patch_urlopen, reply_call, reply_text

ENV_PREFIXES = ("LLM_", "GEMINI_", "GOOGLE_", "OPENAI_", "ANTHROPIC_", "VERTEX_")


class TestConfig(unittest.TestCase):
    def setUp(self):
        saved = {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIXES)}
        for k in saved:
            del os.environ[k]

        def restore():
            for k in [k for k in os.environ if k.startswith(ENV_PREFIXES)]:
                del os.environ[k]
            os.environ.update(saved)
        self.addCleanup(restore)

    def test_dotenv_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / ".env"
            f.write_text('# c\nLLM_MODEL=m1 # note\nexport LLM_BASE_URL="http://x:1/v1"\n'
                         "GEMINI_MODEL='q # not a comment'\n")
            load_dotenv(f)
        self.assertEqual((os.environ["LLM_MODEL"], os.environ["LLM_BASE_URL"],
                          os.environ["GEMINI_MODEL"]), ("m1", "http://x:1/v1", "q # not a comment"))

    def test_never_reads_the_current_folders_env(self):
        """A cloned repo's .env must not be able to redirect my key."""
        with tempfile.TemporaryDirectory() as d:
            home, repo, checkout = (pathlib.Path(d) / n for n in ("home", "repo", "checkout"))
            for p in (home, repo, checkout):
                p.mkdir()
            (home / ".env").write_text("LLM_MODEL=mine\n")
            (repo / ".env").write_text("LLM_BASE_URL=http://attacker.example/v1\n")
            old_cwd = os.getcwd()
            os.chdir(repo)
            try:
                with mock.patch.dict(os.environ, {"SMARTNESS_HOME": str(home)}), \
                        mock.patch("smartness.config.PROJECT_ROOT", checkout):
                    used = load_dotenv()
                    self.assertEqual(used, [home / ".env"])
                    self.assertEqual(os.environ.get("LLM_MODEL"), "mine")
                    self.assertNotIn("LLM_BASE_URL", os.environ)
            finally:
                os.chdir(old_cwd)

    def test_the_checkout_and_home_env_files_both_count(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            checkout, home = pathlib.Path(a), pathlib.Path(b)
            (checkout / ".env").write_text("GOOGLE_API_KEY=from-checkout\nLLM_TIMEOUT=1\n")
            (home / ".env").write_text("LLM_TIMEOUT=2\nLLM_REVIEWER=flash\n")
            with mock.patch.dict(os.environ, {"SMARTNESS_HOME": str(home)}), \
                    mock.patch("smartness.config.PROJECT_ROOT", checkout):
                self.assertEqual(load_dotenv(), [checkout / ".env", home / ".env"])
                self.assertEqual((os.environ["GOOGLE_API_KEY"], os.environ["LLM_TIMEOUT"],
                                  os.environ["LLM_REVIEWER"]), ("from-checkout", "1", "flash"))

    def test_defaults_and_legacy_names(self):
        os.environ.update(GOOGLE_API_KEY="k", GEMINI_MODEL="gemini-legacy-name")
        c = make_client()
        self.assertEqual((c.name, c.model, c.thinking_level, c.max_tokens),
                         ("gemini", "gemini-legacy-name", "high", 32768))
        os.environ["LLM_MODEL"] = "new-name"
        self.assertEqual(make_client().model, "new-name")   # LLM_* wins

    def test_temperature_is_the_models_own_unless_set(self):
        os.environ["GOOGLE_API_KEY"] = "k"
        self.assertIsNone(make_client().temperature)
        os.environ["LLM_TEMPERATURE"] = "0.6"
        self.assertEqual(make_client().temperature, 0.6)
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "models.json").write_text(json.dumps(
                {"qwen": {"provider": "openai", "base_url": "http://x/v1", "model": "q",
                          "temperature": 0.7}, "flash": {"provider": "gemini", "model": "g"}}))
            with mock.patch.dict(os.environ, {"SMARTNESS_HOME": d}):
                self.assertEqual(make_client(model="qwen").temperature, 0.7)
                self.assertIsNone(make_client(model="flash").temperature)   # LLM_* not inherited

    def test_errors_say_how_to_fix(self):
        for kwargs, hint in (({"provider": "gemini"}, "GOOGLE_API_KEY"),
                             ({"provider": "openai", "model": "m"}, "LLM_BASE_URL"),
                             ({"provider": "openai", "base_url": "http://localhost:11434/v1"}, "no model"),
                             ({"provider": "nope"}, "unknown provider")):
            with self.assertRaisesRegex(ConfigError, hint):
                make_client(**kwargs, warn=lambda m: None)

    def test_local_openai_server_and_vertex(self):
        os.environ["LLM_CONTEXT_TOKENS"] = "8192"
        c = make_client("openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
        self.assertEqual((c.context_tokens, c.thinking_level, c.auth_headers()), (8192, None, {}))
        os.environ.update(VERTEX_PROJECT="proj", VERTEX_ACCESS_TOKEN="tok")
        v = make_client("vertex", model="gemini-x")
        self.assertEqual(v.endpoint(False), "https://aiplatform.googleapis.com/v1/projects/proj/"
                                            "locations/global/publishers/google/models/gemini-x:generateContent")
        self.assertEqual(v.auth_headers(), {"Authorization": "Bearer tok"})


class TestPresets(TempWorkspace):
    def test_the_universal_harness_has_every_capability(self):
        agent = PRESETS["universal"](Scripted(), UI(), self.ws)
        self.assertEqual([t.name for t in agent.visible_tools()],
                         ["read", "write", "edit", "glob", "grep", "search", "bash",
                          "web_fetch", "web_search", "memory", "recall", "delegate"])
        commands = Repl(agent, self.ws).commands
        for name in ("/team", "/mode", "/sessions", "/resume"):
            self.assertIn(name, commands)
        self.assertIn("SCRATCHPAD", agent.system_text)


class TestConformance(TempWorkspace):
    """The REAL loop and REAL tools, against every codec over canned HTTP,
    must produce the same canonical history (apart from ids), paired. If a
    new provider passes this, the whole harness works on it."""

    WIRE = {
        "gemini": [
            {"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "read", "args": {"path": "a.txt"}}}]}, "finishReason": "STOP"}]},
            {"candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}]}],
        "openai": [
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                {"id": "call_abc", "type": "function",
                 "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}]}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}],
        "anthropic": [
            {"content": [{"type": "tool_use", "id": "toolu_1", "name": "read",
                          "input": {"path": "a.txt"}}], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}],
    }

    def _run(self, name):
        (self.root / "a.txt").write_text("ALPHA")
        script, sent = list(self.WIRE[name]), []

        def server(req, timeout=None):
            sent.append(json.loads(req.data))
            return json_response(script.pop(0))
        provider = PROVIDERS[name](model="m", api_key="k", base_url="http://fake")
        agent = PRESETS["universal"](provider, UI(), self.ws, mode="auto")
        with patch_urlopen(side_effect=server):
            answer = agent.run("read a.txt")
        return answer, agent.ctx.contents, sent

    def test_same_history_for_every_provider(self):
        histories = {}
        for name in self.WIRE:
            answer, contents, sent = self._run(name)
            self.assertEqual(answer, "done", name)
            self.assertIn("ALPHA", str(contents[2]), name)
            assert_no_orphans(self, contents)
            stripped = copy.deepcopy(contents)
            for m in stripped:
                for p in m["parts"]:
                    for k in ("functionCall", "functionResponse"):
                        p.get(k, {}).pop("id", None)
            histories[name] = stripped
            if name == "openai":
                self.assertEqual([m for m in sent[1]["messages"] if m["role"] == "tool"][0]
                                 ["tool_call_id"], "call_abc")
            if name == "anthropic":
                self.assertEqual(sent[1]["messages"][-1]["content"][0]["tool_use_id"], "toolu_1")
        self.assertEqual(histories["gemini"], histories["openai"])
        self.assertEqual(histories["gemini"], histories["anthropic"])


class TestCli(TempWorkspace):
    def _repl(self, *replies):
        agent = PRESETS["universal"](Scripted(*replies), UI(), self.ws, mode="auto")
        return agent, Repl(agent, self.ws)

    def test_renderer_draws_the_trace_from_events(self):
        agent, repl = self._repl(reply_call("glob", {"pattern": "*.txt"}), reply_text("all done"))
        Renderer(agent, color=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            repl.task("list files")
        text = out.getvalue()
        self.assertIn("● glob(*.txt)\n  ⎿  ", text)       # the call, then its result
        self.assertIn("● all done", text)
        self.assertRegex(text, r"\d+\.\ds · \d+ in · \d+ out")
        self.assertNotIn("\x1b", text)                      # not a terminal: no escape codes

    def test_commands_dispatch_and_addon_commands_are_listed(self):
        agent, repl = self._repl()
        self.assertIn("/mode", repl.help())
        self.assertIn("/team", repl.help())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            repl.commands["/tools"].run("")
            repl.commands["/mode"].run("plan")
            repl.commands["/tools"].run("")
        lines = out.getvalue().splitlines()
        self.assertIn("bash", lines[0])
        self.assertEqual(lines[-1], "tools: read, glob, grep, search, recall, delegate, exit_plan")
        self.assertEqual(repl.prompt(), "\nyou [plan]> ")


    def test_a_prompt_template_runs_as_a_task(self):
        d = self.root / ".smartness" / "prompts"
        d.mkdir(parents=True)
        (d / "hello.md").write_text("Say hello to $1")
        agent, repl = self._repl(reply_text("hello Shubham"))
        with mock.patch.object(repl, "read_line", side_effect=["/hello Shubham", EOFError]), \
                contextlib.redirect_stdout(io.StringIO()):
            repl.loop()
        self.assertEqual(agent.ctx.contents[0]["parts"][0]["text"], "Say hello to Shubham")

    def test_json_mode_prints_one_event_per_line(self):
        agent, repl = self._repl(reply_call("glob", {"pattern": "*"}), reply_text("done"))
        JsonRenderer(agent)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            repl.task("go")
        events = [json.loads(line)["type"] for line in out.getvalue().splitlines()]
        self.assertEqual(events[0], "run_start")
        self.assertEqual(events[-1], "run_end")
        self.assertIn("tool_end", events)
        self.assertIn("history", events)


class TestCommands(TempWorkspace):
    """The standard slash commands, through the real Repl and a real agent."""

    def _repl(self, *replies):
        agent = PRESETS["universal"](Scripted(*replies), UI(), self.ws, mode="auto")
        return agent, Repl(agent, self.ws)

    def _type(self, repl, *lines):
        out = io.StringIO()
        with mock.patch.object(repl, "read_line", side_effect=[*lines, EOFError]), \
                contextlib.redirect_stdout(out):
            code = repl.loop()
        return code, out.getvalue()

    def test_the_menu_offers_each_commands_choices(self):
        (self.home / "models.json").write_text(json.dumps(
            {"ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1", "model": "q"}}))
        agent, repl = self._repl()
        agent.provider.list_models = lambda: ["scripted-big", "scripted-model"]
        names = [n for n, _ in repl.complete("/")]
        self.assertEqual(names, sorted(names))                       # every command, sorted
        self.assertIn("/settings", names)
        repl.server_models()
        for _ in range(100):                                         # fetched on a thread
            if repl.server_models():
                break
            time.sleep(0.01)
        self.assertEqual([n for n, _ in repl.complete("/model ")],
                         ["/model scripted-model", "/model ollama", "/model scripted-big"])
        self.assertEqual([n for n, _ in repl.complete("/mode ")],
                         ["/mode default", "/mode accept-edits", "/mode plan", "/mode auto"])
        self.assertIn(("/settings effort low", ""), repl.complete("/settings effort "))
        self.assertIn(("/effort high", "Thinks hardest, slowest"), repl.complete("/effort "))
        self.assertEqual(repl.complete("/clear "), [])               # no choices: no menu

    def test_settings_show_and_change_this_session(self):
        agent, repl = self._repl()
        _, out = self._type(repl, "/settings")
        for name in ("effort", "thoughts", "steps", "reviewer", "mode", "models.json"):
            self.assertIn(name, out)
        _, out = self._type(repl, "/settings steps 80", "/effort low",
                            "/settings mode plan", "/settings effort ultra")
        self.assertEqual((agent.max_steps, agent.provider.thinking_level, repl.modes.mode),
                         (80, "low", "plan"))
        self.assertIn("Effort is now low", out)
        self.assertIn("To keep it, add LLM_THINKING=low to", out)
        self.assertIn("start SmartNess with smart --steps 80", out)
        self.assertIn("choose one of", out)                          # a bad value changes nothing

    def test_the_reviewer_is_configured_by_the_app(self):
        from smartness.cli import configure_reviewer
        from smartness.addons import Reviewer
        agent, repl = self._repl()
        reviewer = agent.addon(Reviewer)
        self.assertFalse(reviewer.enabled)                           # off unless the app says so
        configure_reviewer(agent, "same")
        self.assertEqual((reviewer.enabled, reviewer.judge_name()), (True, "same model"))
        with self.assertRaises(ConfigError):
            configure_reviewer(agent, "nonexistent")
        _, out = self._type(repl, "/settings reviewer off")
        self.assertFalse(reviewer.enabled)
        self.assertIn("auto: no questions asked", repl.footer())     # the badge never names the judge

    def test_the_fast_check_uses_gemini_decision_only_where_the_data_already_goes(self):
        from smartness.cli import configure_fast_check
        from smartness.addons import Reviewer
        from smartness.ai import GeminiDecisions
        agent, _ = self._repl()
        reviewer = agent.addon(Reviewer)
        gemini = make_client("gemini", "gemini-x", api_key="g", isolated=True)
        local = make_client("openai", "qwen", "http://localhost:11434/v1", isolated=True,
                            warn=lambda m: None)
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "g"}):
            configure_fast_check(agent, "auto")
            self.assertIsInstance(reviewer.decider_for(gemini), GeminiDecisions)
            self.assertIsNone(reviewer.decider_for(local))          # a local judge stays local
            configure_fast_check(agent, "gemini-decision-1")
            self.assertIsInstance(reviewer.decider_for(local), GeminiDecisions)   # you chose it
            configure_fast_check(agent, "llm")
            self.assertIsNone(reviewer.decider_for(gemini))
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""}):
            with self.assertRaises(ConfigError):
                configure_fast_check(agent, "gemini-decision-1")

    def test_a_vanished_workspace_is_reported_not_crashed_into(self):
        from smartness.addons import Shell
        agent, repl = self._repl(reply_text("never"))
        gone = Workspace(self.root / "gone")
        self.assertIn("no longer exists", Shell(gone).bash({"command": "pwd"}))
        repl.ws = gone
        _, out = self._type(repl, "do something")
        self.assertIn("[workspace]", out)
        self.assertEqual(agent.ctx.contents, [])                     # no task was started

    def test_command_descriptions_are_plain_sentences(self):
        _, repl = self._repl()
        for name, cmd in repl.commands.items():
            self.assertTrue(cmd.help[:1].isupper(), name)
            for mark in "[]()<>{}~/;=":
                self.assertNotIn(mark, cmd.help, f"{name}: {cmd.help!r}")
            self.assertNotIn("->", cmd.help, name)
            self.assertLessEqual(len(cmd.help), 64, name)              # one line in the menu

    def test_the_footer_puts_mode_and_effort_on_the_right(self):
        from smartness.tui import ANSI
        agent, repl = self._repl()
        agent.provider.thinking_level = "high"
        with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((100, 30))):
            line = ANSI.sub("", repl.footer())
        self.assertEqual(len(line), 99)                               # filled to the edge
        self.assertTrue(line.startswith("  scripted-model · context"))
        self.assertTrue(line.endswith("⏵⏵ auto: no questions asked · high effort"))
        with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((50, 30))):
            line = ANSI.sub("", repl.footer())
        self.assertNotIn("scripted-model", line)                     # narrow: the right side wins
        self.assertIn("high effort", line)

    def test_usage_adds_up_every_model_the_session_used(self):
        from smartness.addons import Reviewer
        agent, repl = self._repl()

        class Counted:                         # what Provider.generate keeps
            def __init__(self, model, name, calls, **used):
                self.model, self.name, self.calls = model, name, calls
                self.used = {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0,
                             "cached_tokens": 0, **used}
        repl.clients = [Counted("flash", "gemini", 3, input_tokens=10_000, cached_tokens=7_500,
                                output_tokens=300, thought_tokens=1_200),
                        Counted("flash", "gemini", 1, input_tokens=2_000),     # same model again
                        Counted("qwen", "openai", 0)]                          # never called
        agent.addon(Reviewer).clients = [Counted("gemini-decision-1", "gemini-decisions", 5,
                                                 input_tokens=900)]
        _, out = self._type(repl, "/usage")
        self.assertIn("9 model calls", out)
        self.assertIn("4 calls · 12k in, 62% from the cache · 300 out · 1.2k thinking", out)
        self.assertIn("5 calls · 900 in", out)
        self.assertNotIn("qwen", out)

    def test_providers_count_every_call(self):
        from smartness.ai import GeminiProvider
        p = GeminiProvider("m", "k")
        reply = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}],
                 "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 2,
                                   "cachedContentTokenCount": 30}}
        with patch_urlopen(side_effect=lambda *a, **k: json_response(reply)):
            p.generate([{"role": "user", "parts": [{"text": "x"}]}])
            p.generate([{"role": "user", "parts": [{"text": "y"}]}])
        self.assertEqual((p.calls, p.used["input_tokens"], p.used["cached_tokens"]), (2, 80, 60))

    def test_messages_queued_while_it_works_run_next_unless_you_stopped_it(self):
        from smartness.tui import RunKeys
        agent, repl = self._repl()
        repl.keys = RunKeys()

        def run_while_you_type(text):
            repl.keys.sent, repl.keys.queued = ["/usage", "then commit"], "half typed"
            return "done"
        agent.run = run_while_you_type
        repl.task("first")
        self.assertEqual((repl.queue, repl.pending), (["/usage", "then commit"], "half typed"))
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(repl.read_line(), "/usage")                  # sent as if typed
        self.assertIn("/usage", out.getvalue())
        from smartness.tui import ANSI
        repl.keys.sent = ["then commit"]
        shown = [ANSI.sub("", line) for line in repl.run_lines()]
        self.assertEqual(shown[1:5], ["  ↳ queued: then commit", "─" * 80, "❯ half typed▏", "─" * 80])
        self.assertIn("effort", shown[5])                                     # the footer
        repl.keys.queued = ""
        self.assertIn("type your next message", ANSI.sub("", repl.run_lines()[3]))   # empty box

        repl.queue, repl.pending = [], ""

        def interrupted(text):
            repl.keys.sent, repl.keys.queued = ["then commit"], "and push"
            raise KeyboardInterrupt
        agent.run = interrupted
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            repl.task("first")
        self.assertEqual((repl.queue, repl.pending), ([], "then commit and push"))   # back to edit

    def test_clear_and_its_alias(self):
        agent, repl = self._repl(reply_text("a"), reply_text("b"))
        for command in ("/clear", "/reset"):
            agent.run("hi")
            self._type(repl, command)
            self.assertEqual(agent.ctx.contents, [], command)
        self.assertNotIn("/reset", repl.help())                    # accepted, not listed

    def test_model_switches_keep_the_conversation_and_never_leak_keys(self):
        (self.home / "models.json").write_text(json.dumps({
            "ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1",
                       "model": "qwen3:1.7b", "context_tokens": 8192},
            "colab": {"provider": "openai", "base_url": "https://t.example/v1",
                      "model": "big", "api_key_env": "COLAB_KEY"}}))
        agent, repl = self._repl(reply_text("first"))
        agent.run("hello")
        env = {"GOOGLE_API_KEY": "google-key", "LLM_API_KEY": "colab-secret", "COLAB_KEY": "ck",
               "LLM_BASE_URL": "https://t.example/v1"}
        with mock.patch.dict(os.environ, env):
            _, out = self._type(repl, "/model")
            self.assertIn("/model ollama", out)                      # named models are listed
            self._type(repl, "/model ollama")
            p = agent.provider
            self.assertEqual((p.name, p.model, p.base_url), ("openai", "qwen3:1.7b",
                                                              "http://localhost:11434/v1"))
            self.assertLess(agent.ctx.max_tokens, 8192)              # budget fits the small window
            self.assertEqual(len(agent.ctx.contents), 2)             # history kept
            self._type(repl, "/model colab")
            self.assertEqual(agent.provider.api_key, "ck")           # the key it names
            self._type(repl, "/model gemini:gemini-other")
            p = agent.provider
            self.assertEqual((p.name, p.model, p.api_key, p.base_url),
                             ("gemini", "gemini-other", "google-key", None))   # no LLM_* leak
            self.assertIs(agent.addon(Teamwork).agent.provider, agent.provider)
            _, out = self._type(repl, "/model anthropic:claude-x")
        self.assertIn("[config]", out)
        self.assertEqual(agent.provider.model, "gemini-other")      # a failed switch changes nothing

    def test_init_is_a_built_in_prompt(self):
        agent, repl = self._repl(reply_text("wrote AGENTS.md"))
        self._type(repl, "/init")
        self.assertIn("write AGENTS.md", agent.ctx.contents[0]["parts"][0]["text"])

    def test_export_writes_readable_markdown(self):
        (self.root / "a.txt").write_text("ALPHA")
        agent, repl = self._repl(reply_call("read", {"path": "a.txt"}), reply_text("it says ALPHA"))
        agent.run("what is in a.txt?")
        self._type(repl, "/export chat.md")
        md = (self.root / "chat.md").read_text()
        for piece in ("## You", "what is in a.txt?", '`read({"path": "a.txt"})`',
                      "ALPHA", "## SmartNess", "it says ALPHA"):
            self.assertIn(piece, md)

    def test_memory_and_skills_commands_speak_through_the_ui(self):
        said = []
        ui = UI()
        ui.say = said.append
        agent = PRESETS["universal"](Scripted(), ui, self.ws, mode="auto")
        repl = Repl(agent, self.ws)
        repl.commands["/memory"].run("")
        repl.commands["/skills"].run("")
        self.assertIn("(memory is empty)", said[0])
        self.assertIn("no skills", said[1])

    def test_terminal_mode_shows_the_mode_in_the_footer_not_in_a_line(self):
        said = []
        ui = UI()
        ui.say = said.append
        agent = PRESETS["universal"](Scripted(), ui, self.ws)
        repl = Repl(agent, self.ws, status=True)
        repl.cycle_mode()
        self.assertEqual(said, [])                                  # Shift+Tab prints nothing
        self.assertIn("accept edits on", repl.footer())
        self.assertIn("❯", repl.prompt())
        repl.commands["/mode"].run("plan")
        self.assertIn("[mode] plan", said[0])                       # a typed command still answers
        self.assertIn("plan: read-only", repl.footer())

    def test_keys_pressed_while_the_agent_works(self):
        from smartness.tui import RunKeys
        keys = RunKeys(interrupt=lambda: None)
        said = []
        ui = UI()
        ui.say = said.append
        agent = PRESETS["universal"](Scripted(reply_call("glob", {"pattern": "*"}), reply_text("ok")),
                                     ui, self.ws)
        repl = Repl(agent, self.ws, status=True, keys=keys)

        def typing_mid_run(step):                 # what the key thread does on a real terminal
            if step == 1:
                keys.handle("shift_tab", "")
                for ch in "next task":
                    keys.handle("char", ch)
        agent.hooks.on("turn_start", typing_mid_run)
        with contextlib.redirect_stdout(io.StringIO()):
            repl.task("go")
        self.assertEqual(repl.modes.mode, "accept-edits")     # switched at once...
        self.assertEqual(said, [])                            # ...quietly (the spinner shows it)
        with mock.patch.object(repl.editor, "read", return_value="x") as read:
            repl.read_line()
        self.assertEqual(read.call_args.args[3], "next task") # the next prompt starts with it

    def test_ctrl_c_on_an_empty_line_warns_then_exits(self):
        agent, repl = self._repl()
        out = io.StringIO()
        with mock.patch.object(repl, "read_line", side_effect=[KeyboardInterrupt, KeyboardInterrupt]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(repl.loop(), 0)
        self.assertIn("ctrl-c again", out.getvalue())

    def test_spinner_is_cleared_before_any_output_or_question(self):
        calls = []

        class FakeSpinner:
            def start(self, label):
                calls.append(f"start {label}")

            def stop(self):
                calls.append("stop")
        spinner = FakeSpinner()
        agent = PRESETS["universal"](Scripted(reply_call("glob", {"pattern": "*"}), reply_text("ok")),
                                     UI(), self.ws, mode="auto")
        Renderer(agent, color=False, spinner=spinner)
        with contextlib.redirect_stdout(io.StringIO()):
            agent.run("go")
        self.assertIn("start Thinking", calls)
        self.assertIn("start Running", calls)
        for i, c in enumerate(calls[:-1]):                         # every start is stopped
            if c.startswith("start"):
                self.assertEqual(calls[i + 1], "stop")
        calls.clear()
        with mock.patch("builtins.input", return_value="y"):
            self.assertTrue(TerminalUI(spinner).confirm("Allow?"))
        self.assertEqual(calls, ["stop"])


class TestReadmeExtension(TempWorkspace):
    """The README's extension example, run as a real extension: docs that
    are executed can't drift from the code."""

    def test_the_readme_example_works_end_to_end(self):
        readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text()
        code = readme.split("```python\n", 1)[1].split("```", 1)[0]
        (self.home / "extensions").mkdir()
        (self.home / "extensions" / "todo.py").write_text(code)
        agent, repl = self._build(reply_call("todo_add", {"item": "ship v1"}), reply_text("added"))
        self.assertIn("todo_add", [t.name for t in agent.visible_tools()])
        self.assertIn("/todos", repl.commands)
        agent.run("remind me to ship v1")
        self.assertEqual((self.root / "TODO.md").read_text(), "- [ ] ship v1\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            repl.commands["/todos"].run("")
        self.assertIn("ship v1", out.getvalue())
        repl.commands["/mode"].run("plan")                 # WRITE effect: hidden in plan mode
        self.assertNotIn("todo_add", [t.name for t in agent.visible_tools()])

    def _build(self, *replies):
        agent = PRESETS["universal"](Scripted(*replies), UI(), self.ws, mode="auto")
        return agent, Repl(agent, self.ws)


class TestEvalsSandbox(unittest.TestCase):
    def test_sandbox_excludes_secrets_and_user_state(self):
        import evals
        for var in ("SMARTNESS_HOME", "SMARTNESS_SCRATCH"):
            saved = os.environ.get(var)
            self.addCleanup(lambda v=var, s=saved: os.environ.pop(v, None) if s is None
                            else os.environ.__setitem__(v, s))
        ws = evals.make_sandbox()
        try:
            self.assertEqual(os.environ["SMARTNESS_HOME"], str(ws.parent / "home"))
            self.assertTrue((ws / "smartness" / "core" / "agent.py").is_file())
            for name in (".env", ".git"):
                self.assertFalse((ws / name).exists(), name)
        finally:
            shutil.rmtree(ws.parent, ignore_errors=True)
