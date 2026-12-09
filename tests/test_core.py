"""
tests/test_core.py: LAYER 2. The loop's rules, hooks, the toolbox, context.
The provider is scripted; everything else is real.
"""

from __future__ import annotations

import unittest

from smartness.core import (READ, TASK_MARKER, WRITE, Addon, Agent, ContextManager, Hooks, Tool,
                          Toolbox, build_agent, compose_prompt, estimate_tokens_for_contents,
                          history_budget, params)

from .helpers import Scripted, assert_no_orphans, reply_call, reply_text


def echo_tool(name="echo", effect=READ, log=None):
    def run(args):
        if log is not None:
            log.append(args)
        return f"{name}:{args.get('x', '')}"
    return Tool(name, "echo x", params({"x": {"type": "string"}}), run, effect)


def agent_with(*replies, tools=(), **kw) -> Agent:
    return Agent(Scripted(*replies), Toolbox(tools or [echo_tool()]), "SYS", **kw)


class TestToolbox(unittest.TestCase):
    def test_dispatch_errors_are_results(self):
        def boom(args):
            raise RuntimeError("kaput")
        box = Toolbox([echo_tool(), Tool("boom", "", params({}), boom)])
        self.assertEqual(box.run("echo", {"x": "1"}), "echo:1")
        self.assertIn("unknown tool 'nope'", box.run("nope", {}))
        self.assertIn("args must be an object", box.run("echo", ["x"]))
        self.assertIn("RuntimeError: kaput", box.run("boom", {}))

    def test_duplicate_names_rejected_and_subset_is_a_copy(self):
        with self.assertRaises(ValueError):
            Toolbox([echo_tool(), echo_tool()])
        box = Toolbox([echo_tool(), echo_tool("w", WRITE)])
        sub = box.subset(lambda t: t.read_only)
        self.assertEqual((sub.names(), box.names()), (["echo"], ["echo", "w"]))

    def test_effect_can_depend_on_args(self):
        t = Tool("m", "", params({}), lambda a: "", effect=lambda a: READ if a.get("r") else WRITE)
        self.assertEqual((t.effect_of({"r": 1}), t.effect_of({})), (READ, WRITE))
        self.assertFalse(t.read_only)   # unsure -> not read-only


class TestHooks(unittest.TestCase):
    def test_watch_veto_transform(self):
        h, seen = Hooks(), []
        h.on("ev", lambda **d: seen.append(d))
        h.on("ev", lambda **d: 1 / 0)               # a broken observer...
        h.emit("ev", a=1)
        self.assertEqual(seen, [{"a": 1}])          # ...never breaks the rest
        h.on("gate", lambda x: None)
        h.on("gate", lambda x: f"no {x}")
        h.on("gate", lambda x: "never reached")
        self.assertEqual(h.first("gate", "a"), "no a")
        h.on("t", lambda v: v + [1])
        h.on("t", lambda v: v + [2])
        self.assertEqual(h.reduce("t", []), [1, 2])


class TestLoopRules(unittest.TestCase):
    def test_final_answer_stored(self):
        agent = agent_with(reply_call("echo", {"x": "1"}), reply_text("FINAL"))
        self.assertEqual(agent.run("go"), "FINAL")
        self.assertEqual([m["role"] for m in agent.ctx.contents], ["user", "model", "user", "model"])
        self.assertEqual(agent.ctx.contents[-1]["parts"][0]["text"], "FINAL")

    def test_task_marker_only_on_the_outgoing_newest_message(self):
        agent = agent_with(reply_text("a"), reply_text("b"))
        agent.run("first")
        agent.run("second")
        sent = agent.provider.seen[1]["contents"]
        self.assertTrue(sent[-1]["parts"][0]["text"].startswith(TASK_MARKER + "second"))
        self.assertNotIn(TASK_MARKER, sent[0]["parts"][0]["text"])
        self.assertFalse(any(TASK_MARKER in p.get("text", "")
                             for m in agent.ctx.contents for p in m["parts"]))

    def test_failed_first_call_rolls_back_even_on_ctrl_c(self):
        for exc in (RuntimeError("network down"), KeyboardInterrupt()):
            agent = agent_with(exc)
            with self.assertRaises(type(exc)):
                agent.run("hi")
            self.assertEqual(agent.ctx.contents, [])

    def test_ctrl_c_mid_tool_pairs_every_call(self):
        def interrupted(args):
            raise KeyboardInterrupt
        two_calls = reply_call("slow", {})
        two_calls["calls"].append({"name": "echo", "args": {}})
        two_calls["model_parts"].append({"functionCall": {"name": "echo", "args": {}}})
        agent = agent_with(two_calls, tools=[Tool("slow", "", params({}), interrupted), echo_tool()])
        with self.assertRaises(KeyboardInterrupt):
            agent.run("go")
        assert_no_orphans(self, agent.ctx.contents)   # BOTH calls answered

    def test_loop_guard_catches_oscillation_and_stores_text_only(self):
        a, b = reply_call("echo", {"x": "a"}), reply_call("echo", {"x": "b"})
        agent = agent_with(a, b, a, b, a, b, reply_text("never"))
        notes = []
        agent.hooks.on("notice", lambda kind, message: notes.append(kind))
        agent.run("x")
        self.assertEqual(len(agent.provider.seen), 5)   # stopped at the 3rd 'a'
        self.assertIn("guard", notes)
        self.assertNotIn("functionCall", str(agent.ctx.contents[-1]))
        assert_no_orphans(self, agent.ctx.contents)

    def test_max_steps_stops_with_a_notice(self):
        agent = agent_with(*[reply_call("echo", {"x": str(i)}) for i in range(5)], max_steps=2)
        notes = []
        agent.hooks.on("notice", lambda kind, message: notes.append(kind))
        agent.run("x")
        self.assertIn("stop", notes)
        assert_no_orphans(self, agent.ctx.contents)

    def test_invalid_json_args_answered_with_an_error_result(self):
        bad = reply_call("echo", {}, cid="c1")
        bad["calls"][0]["args_error"] = '{"x": '
        agent = agent_with(bad, reply_text("fixed"))
        self.assertEqual(agent.run("x"), "fixed")
        fr = agent.ctx.contents[2]["parts"][0]["functionResponse"]
        self.assertEqual(fr["id"], "c1")
        self.assertIn("not valid JSON", fr["response"]["result"])

    def test_hidden_tool_refused_by_mechanism(self):
        ran = []
        agent = agent_with(reply_call("w", {}), tools=[echo_tool(), echo_tool("w", WRITE, ran)])
        agent.hooks.on("tools", lambda tools, a: [t for t in tools if t.read_only])
        agent.run("x")
        self.assertEqual(ran, [])
        result = agent.ctx.contents[2]["parts"][0]["functionResponse"]["response"]["result"]
        self.assertIn("switched off in the current mode", result)
        self.assertEqual([s["name"] for s in agent.provider.seen[0]["tool_schemas"]], ["echo"])

    def test_veto_becomes_a_paired_result(self):
        ran = []
        agent = agent_with(reply_call("echo", {"x": "1"}), tools=[echo_tool(log=ran)])
        agent.hooks.on("before_tool", lambda tool, args: "DENIED by user")
        agent.run("x")
        self.assertEqual(ran, [])
        self.assertIn("DENIED", str(agent.ctx.contents[2]))

    def test_events_in_order(self):
        agent = agent_with(reply_call("echo", {"x": "1"}), reply_text("ok"))
        events = []
        for name in ("run_start", "turn_start", "reply", "tool_start", "tool_end", "run_end"):
            agent.hooks.on(name, lambda _n=name, **d: events.append(_n))
        agent.run("x")
        self.assertEqual(events, ["run_start", "turn_start", "reply", "tool_start", "tool_end",
                                  "turn_start", "reply", "run_end"])

    def test_system_prompt_transform_reaches_the_provider(self):
        agent = agent_with(reply_text("ok"))
        agent.hooks.on("system", lambda text, a: text + "\nPLAN")
        agent.run("x")
        self.assertEqual(agent.provider.seen[0]["system_text"], "SYS\nPLAN")

    def test_streaming_emits_deltas(self):
        class Streamer(Scripted):
            def generate(self, **kw):
                kw["on_text"]("hel")
                kw["on_text"]("")         # signature-only chunks are skipped
                kw["on_text"]("lo")
                return reply_text("hello")
        agent = Agent(Streamer(), Toolbox(), stream=True)
        deltas, flags = [], []
        agent.hooks.on("text_delta", lambda step, delta: deltas.append(delta))
        agent.hooks.on("reply", lambda step, reply, streamed: flags.append(streamed))
        agent.run("x")
        self.assertEqual((deltas, flags), (["hel", "lo"], [True]))


class TestContext(unittest.TestCase):
    def _history(self, n, size, **kw):
        c = ContextManager(**kw)
        c.add_user_text("ORIGINAL TASK")
        for i in range(n):
            c.add_model("", [{"name": "read", "args": {"path": f"f{i}"}}])
            c.add_tool_results([("read", "r" * size)])
        return c

    def test_trim_keeps_first_and_drops_pairs_together(self):
        c = self._history(6, 60, max_tokens=60, keep_last=4)
        self.assertIn("trimmed", c.compact_if_needed())
        self.assertEqual(c.contents[0]["parts"][0]["text"], "ORIGINAL TASK")
        assert_no_orphans(self, c.contents)

    def test_trim_at_the_floor_still_drops_orphans(self):
        c = ContextManager(max_tokens=1, keep_last=4)
        c.add_user_text("task")
        for i in range(3):
            c.add_model("", [{"name": "read", "args": {"path": f"f{i}"}}])
            if i < 2:
                c.add_tool_results([("read", "r" * 60)])
        c.compact_if_needed()
        assert_no_orphans(self, c.contents)

    def test_compaction_writes_one_memo_and_never_splits_pairs(self):
        memo = Scripted(reply_text("MEMO: read f0..f5"))
        c = self._history(6, 60, max_tokens=100, keep_last=5, client=memo)
        self.assertIn("compacted", c.compact_if_needed())
        self.assertIn("[earlier conversation summarized", c.contents[0]["parts"][0]["text"])
        self.assertIn("[tool call] read", memo.seen[0]["contents"][0]["parts"][0]["text"])
        assert_no_orphans(self, c.contents)

    def test_compaction_failure_falls_back_to_trim(self):
        c = ContextManager(max_tokens=60, keep_last=4, client=Scripted(RuntimeError("down")))
        c.add_user_text("ORIGINAL TASK")
        for i in range(10):
            c.add_user_text(f"filler message {i} with padding text here ok")
        self.assertIn("trimmed", c.compact_if_needed())
        self.assertEqual(c.contents[0]["parts"][0]["text"], "ORIGINAL TASK")

    def test_force_compact_works_under_budget(self):
        c = self._history(4, 40, keep_last=3, client=Scripted(reply_text("MEMO")))
        self.assertIn("compacted", c.force_compact())

    def test_budget_beats_the_floor(self):
        """Small windows: fewer messages than the floor, still over budget."""
        c = self._history(9, 12000, max_tokens=8000)
        self.assertEqual(len(c.contents), 19)
        self.assertIn("budget", c.compact_if_needed())
        self.assertLessEqual(c.tokens(), 8000)
        self.assertEqual(c.contents[0]["parts"][0]["text"], "ORIGINAL TASK")
        self.assertIn("functionCall", str(c.contents[-2]))   # the newest pair survives
        assert_no_orphans(self, c.contents)

    def test_shrinks_results_when_dropping_is_not_enough(self):
        c = ContextManager(max_tokens=8000)
        c.add_user_text("task")
        c.add_model("", [{"name": "read", "args": {}}])
        c.contents.append({"role": "user", "parts": [{"functionResponse": {
            "name": "read", "response": {"result": "x" * 60000}}}]})
        c.compact_if_needed()
        self.assertLessEqual(c.tokens(), 8000)
        self.assertTrue(str(c.contents[-1]).endswith("[truncated by context budget]'}}}]}"))

    def test_result_cap_scales_with_the_budget(self):
        self.assertEqual(ContextManager(max_tokens=900_000).result_cap(), 12000)
        small = ContextManager(max_tokens=3000)
        small.add_tool_results([("read", "y" * 50000)])
        self.assertLess(len(small.contents[0]["parts"][0]["functionResponse"]["response"]["result"]), 3200)

    def test_budget_math_and_estimate(self):
        self.assertGreater(history_budget(1_048_576, 32768, 3000), 900_000)
        self.assertEqual(history_budget(4096, 4096, 3000), 1024)   # a floor, never <= 0
        self.assertTrue(50 < estimate_tokens_for_contents(
            [{"role": "user", "parts": [{"text": "abcd" * 100}]}]) < 200)


class TestComposition(unittest.TestCase):
    def test_build_agent_composes_tools_prompt_and_hooks(self):
        attached = []

        class A(Addon):
            def tools(self):
                return [echo_tool("a")]

            def prompt(self):
                return "SECTION A"

            def attach(self, agent):
                attached.append(agent)

        agent = build_agent(Scripted(), [A()], "IDENTITY")
        self.assertEqual(agent.toolbox.names(), ["a"])
        self.assertTrue(agent.system_text.startswith("IDENTITY"))
        self.assertIn("HOW YOU WORK", agent.system_text)  # the universal core
        self.assertTrue(agent.system_text.endswith("SECTION A"))
        self.assertEqual(attached, [agent])
        self.assertIs(agent.addon(A), agent.addons[0])
        self.assertEqual(compose_prompt("", []).split("\n")[0], "HOW YOU WORK")

    def test_budget_sized_for_the_provider(self):
        class Small(Scripted):
            context_tokens, max_tokens = 8192, 1024
        agent = build_agent(Small(), [], "x")
        self.assertLess(agent.ctx.max_tokens, 8192 - 1024)
        self.assertIsNotNone(agent.ctx.client)
        self.assertIsNone(build_agent(Small(), [], "x", compact=False).ctx.client)
