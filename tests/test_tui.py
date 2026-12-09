"""
tests/test_tui.py: the input line, fed REAL terminal bytes (what a keyboard
and a terminal actually send), through the real decoder and editor.
"""

from __future__ import annotations

import io
import time
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from smartness.tui import LineEditor, Spinner, decode_keys

LEFT, RIGHT, HOME, END, DEL = "\x1b[D", "\x1b[C", "\x1b[H", "\x1b[F", "\x1b[3~"
UP, DOWN, SHIFT_TAB = "\x1b[A", "\x1b[B", "\x1b[Z"


def paste(text: str) -> str:
    return f"\x1b[200~{text}\x1b[201~"


def type_into(editor: LineEditor, keys: str, prompt: str = "you> ", **kw) -> str:
    stream = io.BytesIO(keys.encode("utf-8"))
    return editor.edit(prompt, decode_keys(lambda: stream.read(1)), io.StringIO(), **kw)


class TestDecode(unittest.TestCase):
    def test_bytes_become_keys(self):
        raw = ("aé" + LEFT + DEL + "\x1b[1;3D" + "\x1bb" + SHIFT_TAB + "\x1bOH" + "\x01\x03\x7f\r")
        stream = io.BytesIO(raw.encode())
        names = [k[0] for k in decode_keys(lambda: stream.read(1))]
        self.assertEqual(names, ["char", "char", "left", "delete", "word_left", "word_left",
                                 "shift_tab", "home", "home", "ctrl_c", "backspace", "enter"])

    def test_a_paste_is_one_key_with_its_newlines(self):
        stream = io.BytesIO(paste("one\r\ntwo").encode())
        self.assertEqual(list(decode_keys(lambda: stream.read(1))), [("paste", "one\ntwo")])


class TestEditor(unittest.TestCase):
    def setUp(self):
        self.e = LineEditor()

    def test_cursor_editing(self):
        self.assertEqual(type_into(self.e, "helo" + LEFT + "l\r"), "hello")
        self.assertEqual(type_into(self.e, "abc" + HOME + "X" + END + "Y\r"), "XabcY")
        self.assertEqual(type_into(self.e, "abc" + LEFT + LEFT + DEL + "\r"), "ac")
        self.assertEqual(type_into(self.e, "abc\x7f\r"), "ab")

    def test_kill_and_word_keys(self):
        self.assertEqual(type_into(self.e, "one two three\x17\r"), "one two ")      # Ctrl-W
        self.assertEqual(type_into(self.e, "one two" + HOME + "\x0b\r"), "")         # Ctrl-K
        self.assertEqual(type_into(self.e, "one two\x15\r"), "")                     # Ctrl-U
        self.assertEqual(type_into(self.e, "one two" + "\x1bb" + "X\r"), "one Xtwo")  # Alt-B

    def test_multiline_paste_is_a_placeholder_then_expanded(self):
        result = type_into(self.e, "fix this: " + paste("line 1\nline 2\nline 3\n") + "\r")
        self.assertEqual(result, "fix this: line 1\nline 2\nline 3")
        out = io.StringIO()
        stream = io.BytesIO((paste("a\nb") + "\r").encode())
        self.e.edit("> ", decode_keys(lambda: stream.read(1)), out)
        self.assertIn("[Pasted text #1 +2 lines]", out.getvalue())

    def test_a_pasted_line_does_not_press_enter(self):
        self.assertEqual(type_into(self.e, paste("just one line\n") + " more\r"), "just one line more")

    def test_history_with_draft_and_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "history"
            e = LineEditor(f)
            type_into(e, "first\r")
            type_into(e, paste("multi\nline") + "\r")
            self.assertEqual(type_into(e, UP + UP + "\r"), "first")
            self.assertEqual(type_into(e, "draft" + UP + DOWN + "\r"), "draft")
            # a recalled entry is remembered again (like a shell); repeats in a row are not
            self.assertEqual(LineEditor(f).history, ["first", "multi\nline", "first", "draft"])
            self.assertEqual(os.stat(f).st_mode & 0o777, 0o600)
            self.assertEqual(type_into(LineEditor(f), UP * 3 + "\r"), "multi\nline")

    def test_typing_a_slash_opens_a_menu_of_commands(self):
        commands = [("/help", "this help"), ("/memory", "what it knows"), ("/model", "switch model")]
        choices = {"/model ": [("/model flash", "gemini"), ("/model ollama", "local")]}

        def complete(text):
            return choices.get(text[:text.rfind(" ") + 1], []) if " " in text else commands
        e = LineEditor(complete=complete)
        out = io.StringIO()
        stream = io.BytesIO(b"/m\t\r")
        self.assertEqual(e.edit("> ", decode_keys(lambda: stream.read(1)), out,
                                footer=lambda: "FOOTER"), "/memory ")
        screen = out.getvalue()
        self.assertIn("/memory  what it knows", screen)          # the menu, with help text...
        self.assertIn("/model   switch model", screen)
        self.assertNotIn("/help  this", screen)                  # ...filtered by what you typed
        self.assertEqual(type_into(e, "/m" + DOWN + "\r\r"), "/model flash")   # arrows choose
        self.assertEqual(type_into(e, "/help\r"), "/help")                  # no choices: runs
        self.assertEqual(type_into(e, "/m\x1b" + "\r"), "/m")              # Esc closes the menu

    def test_enter_on_a_command_with_choices_opens_its_picker(self):
        e = LineEditor(complete=lambda text: (
            [("/model ollama", "local"), ("/model flash", "gemini")] if text.startswith("/model ")
            else [("/model", "switch")]))
        out = io.StringIO()
        stream = io.BytesIO(("/model\r" + DOWN + "\r").encode())
        self.assertEqual(e.edit("> ", decode_keys(lambda: stream.read(1)), out), "/model flash")
        self.assertIn("ollama  local", out.getvalue())           # choices shown without the prefix
        self.assertEqual(type_into(e, "/model ol\r"), "/model ollama")      # typing filters
        self.assertEqual(type_into(e, "/model\r\x1b\r"), "/model ")        # Esc: run it bare

    def test_a_long_menu_scrolls_with_the_selection(self):
        e = LineEditor(complete=lambda text: [(f"/m{i:02d}", "") for i in range(20)])
        e._sel = 12
        lines = "\n".join(e._menu_lines(list("/m"), 80))
        self.assertIn("/m12", lines)                          # the selection stays visible
        self.assertNotIn("/m00", lines)                       # the top scrolled away
        self.assertIn("(13/20", lines)

    def test_a_framed_line_stays_boxed_after_enter(self):
        out = io.StringIO()
        stream = io.BytesIO(b"hi\r")
        LineEditor().edit("> ", decode_keys(lambda: stream.read(1)), out,
                          footer=lambda: "FOOTER", framed=True)
        screen = out.getvalue()
        self.assertIn("─", screen.split("FOOTER")[0].rsplit("> h", 1)[-1])   # rule, then footer
        last = screen.rsplit("\x1b[J", 1)[-1]                               # the final redraw
        self.assertRegex(last, r"^> hi\n\x1b\[2m─+\x1b\[0m\n$")         # boxed, cursor under it
        self.assertNotIn("FOOTER", last)                                     # the footer is gone

    def test_initial_text_prefills_the_line(self):
        stream = io.BytesIO(b" more\r")
        self.assertEqual(LineEditor().edit("> ", decode_keys(lambda: stream.read(1)),
                                           io.StringIO(), initial="typed earlier"),
                         "typed earlier more")

    def test_shift_tab_and_control_keys(self):
        seen = []
        result = type_into(self.e, "a" + SHIFT_TAB + "b\r",
                           on_shift_tab=lambda: seen.append(1) or "\nyou [plan]> ")
        self.assertEqual((result, seen), ("ab", [1]))
        self.assertEqual(type_into(self.e, "typo\x03ok\r"), "ok")                 # Ctrl-C clears
        with self.assertRaises(KeyboardInterrupt):
            type_into(self.e, "\x03")                                           # ...or interrupts
        with self.assertRaises(EOFError):
            type_into(self.e, "\x04")                                           # Ctrl-D on empty

    def test_long_lines_wrap_without_breaking_the_cursor_math(self):
        self.assertEqual(type_into(self.e, "x" * 500 + HOME + "y\r"), "y" + "x" * 500)


class TestSpinner(unittest.TestCase):
    def test_start_stop_leaves_a_clean_line(self):
        out = io.StringIO()
        s = Spinner(out)
        s.start("thinking")
        s.stop()
        s.stop()                                   # idempotent
        self.assertIn("thinking", out.getvalue())
        self.assertTrue(out.getvalue().endswith("\r\x1b[J"))


class TestFooter(unittest.TestCase):
    def test_footer_shows_while_typing_and_is_gone_after_enter(self):
        out = io.StringIO()
        stream = io.BytesIO(b"hi\r")
        line = LineEditor().edit("> ", decode_keys(lambda: stream.read(1)), out,
                                 footer=lambda: "FOOTER")
        self.assertEqual(line, "hi")
        screen = out.getvalue()
        self.assertIn("FOOTER", screen)
        last = screen.rsplit("\r\x1b[J", 1)[1]            # the final redraw...
        self.assertNotIn("FOOTER", last)                  # ...has no footer
        self.assertIn("> hi", last)


class TestRender(unittest.TestCase):
    def test_a_call_shows_its_salient_argument(self):
        from smartness.render import short_args
        self.assertEqual(short_args({"command": "pytest -q", "timeout": 30}), "pytest -q")
        self.assertEqual(short_args({"path": "a.py", "content": "x" * 500}), "a.py")
        self.assertEqual(short_args({"action": "save", "name": "user-name"}), "user-name, save")
        self.assertTrue(short_args({"command": "x" * 200}).endswith("…"))
        self.assertEqual(short_args({}), "")

    def test_numbers_and_markdown(self):
        from smartness.render import Markdown, Style, compact
        self.assertEqual([compact(n) for n in (999, 9321, 1_300_000, 2000)],
                         ["999", "9.3k", "1.3M", "2k"])
        md = Markdown(Style(True))
        self.assertEqual(md.line("- **bold** and `code`"),
                         "• \x1b[1mbold\x1b[0m and \x1b[36mcode\x1b[0m")
        self.assertEqual(md.line("## Title"), "\x1b[1mTitle\x1b[0m")
        self.assertEqual(Markdown(Style(False)).line("- **raw**"), "- **raw**")   # pipes: untouched

    def test_banner_warns_in_the_home_folder(self):
        from smartness.render import Style, banner

        class P:
            model = "m"
        home = pathlib.Path.home()
        self.assertIn("home folder", banner(Style(True), "0.1", P(), "default", home))
        self.assertNotIn("home folder", banner(Style(True), "0.1", P(), "default", home / "proj"))
        self.assertEqual(banner(Style(False), "0.1", P(), "auto", home / "p"),
                         "SmartNess 0.1 · m · auto mode · ~/p")

    def test_streamed_lines_appear_raw_then_are_redrawn_styled(self):
        from smartness.render import Renderer
        from smartness.core import Hooks

        class FakeAgent:
            hooks = Hooks()
            ctx = type("C", (), {"total_in": 0, "total_out": 0})()
        out = io.StringIO()
        r = Renderer(FakeAgent(), color=True, out=out)
        r.run_start("t")
        r.text_delta(1, "Hello **wor")
        self.assertIn("Hello **wor", out.getvalue())               # shown at once, raw
        r.text_delta(1, "ld**\nsecond")
        r.reply(1, {"text": "Hello **world**\nsecond"}, True)
        screen = out.getvalue()
        self.assertIn("\r\x1b[J\x1b[1m●\x1b[0m Hello \x1b[1mworld\x1b[0m\n", screen)   # restyled
        self.assertTrue(screen.endswith("second\n"))


class TestThoughts(unittest.TestCase):
    def _render(self, events):
        from smartness.render import Renderer
        from smartness.core import Hooks
        agent = type("A", (), {"hooks": Hooks()})()
        out = io.StringIO()
        Renderer(agent, color=False, out=out)
        for name, kw in events:
            agent.hooks.emit(name, **kw)
        return out.getvalue()

    def test_summaries_show_one_line_per_heading_and_never_twice(self):
        reply = {"text": "", "thoughts": "**Checking the sum**\n\nI add.\n\n**Answering**\n\nok",
                 "calls": [{"name": "x"}]}
        got = self._render([("turn_start", {"step": 1}),
                            *[("thought_delta", {"step": 1, "delta": d}) for d in
                              ["**Checking", " the sum**\n\nI add", " the numbers.\n\n",
                               "**Answering**\n\nok"]],
                            ("reply", {"step": 1, "reply": reply, "streamed": False}),
                            ("turn_start", {"step": 2}),
                            ("text_delta", {"step": 2, "delta": "0.05"})])
        self.assertEqual(got, "✻ Checking the sum\n✻ Answering\n● 0.05")

    def test_raw_reasoning_streams_dimmed(self):
        got = self._render([("turn_start", {"step": 1}),
                            *[("thought_delta", {"step": 1, "delta": d})
                              for d in ["Let me add", " them.\n\n", "Done."]],
                            ("text_delta", {"step": 1, "delta": "4"})])
        self.assertEqual(got, "✻ Let me add them.\n  Done.\n● 4")

    def test_thoughts_that_were_not_streamed_show_at_the_reply(self):
        reply = {"text": "4", "thoughts": "**Adding**\n\nTwo and two.", "calls": []}
        got = self._render([("turn_start", {"step": 1}),
                            ("reply", {"step": 1, "reply": reply, "streamed": False})])
        self.assertEqual(got, "✻ Adding\n● 4\n")


class TestRunKeys(unittest.TestCase):
    def test_keys_during_a_run(self):
        from smartness.tui import RunKeys
        events = []
        k = RunKeys(on_shift_tab=lambda: events.append("mode"), interrupt=lambda: events.append("stop"))
        stream = io.BytesIO(("fix it" + "\x7f" + "\x1b[Z").encode())
        for key in decode_keys(lambda: stream.read(1)):
            k.handle(*key)
        k.handle("esc", "")
        self.assertEqual((k.queued, events), ("fix i", ["mode", "stop"]))

    def test_enter_queues_the_draft(self):
        from smartness.tui import RunKeys
        k = RunKeys()
        stream = io.BytesIO(b"run the tests\r\rthen commit")
        for key in decode_keys(lambda: stream.read(1)):
            k.handle(*key)
        self.assertEqual((k.sent, k.queued), (["run the tests"], "then commit"))   # empty Enter: nothing

    def test_a_lone_esc_is_the_esc_key(self):
        stream = io.BytesIO(b"\x1b")
        self.assertEqual(list(decode_keys(lambda: stream.read(1))), [("esc", "")])


class TestSpinnerLine(unittest.TestCase):
    def test_the_mode_keeps_its_color_and_there_are_no_brackets(self):
        out = io.StringIO()
        spinner = Spinner(out, extra=lambda: "\x1b[33m⏵⏵ auto: no questions asked\x1b[0m")
        spinner.start("Thinking")
        time.sleep(0.05)
        spinner.stop()
        frame = out.getvalue().split("\r")[1]
        self.assertIn("Thinking… 0s · esc to interrupt", frame)
        self.assertIn("\x1b[33m⏵⏵ auto: no questions asked", frame)   # yellow, as in the footer
        self.assertNotIn("(", frame)


class Screen:
    """A tiny terminal for tests: applies what a program writes (text, wrap,
    \\n as \\r\\n like a tty, \\r, ESC[nA, ESC[nC, ESC[J, ESC[K) to a grid,
    so tests check what you would SEE, not which bytes were sent."""

    def __init__(self, cols=40, rows=12):
        self.cols, self.rows = cols, rows
        self.grid = [[" "] * cols for _ in range(rows)]
        self.r = self.c = 0

    def _down(self):
        if self.r == self.rows - 1:
            self.grid = self.grid[1:] + [[" "] * self.cols]
        else:
            self.r += 1

    def write(self, text):
        import re
        text = getattr(self, "_rest", "") + text
        cut = re.search(r"\x1b(\[[0-9;?]*)?$", text)    # an escape split across writes
        text, self._rest = (text[:cut.start()], text[cut.start():]) if cut else (text, "")
        for m in re.finditer(r"\x1b\[([0-9;?]*)([A-Za-z])|(.)", text, re.DOTALL):
            if m.group(3) is None:
                n, cmd = int(m.group(1) or 1) if m.group(1).isdigit() else 1, m.group(2)
                if cmd == "A":
                    self.r = max(0, self.r - n)
                elif cmd == "C":
                    self.c = min(self.cols - 1, self.c + n)
                elif cmd == "J":
                    self.grid[self.r][self.c:] = [" "] * (self.cols - self.c)
                    for row in self.grid[self.r + 1:]:
                        row[:] = [" "] * self.cols
                elif cmd == "K":
                    self.grid[self.r][self.c:] = [" "] * (self.cols - self.c)
                continue
            ch = m.group(3)
            if ch == "\n":
                self._down()
                self.c = 0
            elif ch == "\r":
                self.c = 0
            else:
                if self.c >= self.cols:
                    self._down()
                    self.c = 0
                self.grid[self.r][self.c] = ch
                self.c += 1
        return len(text)

    def flush(self):
        pass

    def text(self):
        return "\n".join("".join(row).rstrip() for row in self.grid).rstrip("\n")


class TestBottom(unittest.TestCase):
    """The block pinned under the output while the agent works."""

    def _run(self, writes, lines=("─" * 10, "❯ typing▏", "─" * 10)):
        from smartness.tui import Bottom
        screen = Screen()
        with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((40, 12))):
            bottom = Bottom(lambda: list(lines), out=screen, err=screen)
            bottom.start()
            for text in writes:
                print(text, end="")              # through sys.stdout, as the renderer does
            during = screen.text()
            bottom.stop()
        return during, screen.text()

    def test_streamed_text_flows_above_the_box(self):
        during, after = self._run(["✻ thinking about it\n", "● Hel", "lo the", "re\n", "● next"])
        self.assertEqual(during, "✻ thinking about it\n● Hello there\n● next\n"
                                 "──────────\n❯ typing▏\n──────────")
        self.assertEqual(after, "✻ thinking about it\n● Hello there\n● next")   # box gone, text kept

    def test_the_box_stays_at_the_bottom_as_the_screen_scrolls(self):
        during, _ = self._run([f"line {n}\n" for n in range(20)])
        rows = during.split("\n")
        self.assertEqual(rows[-4:], ["line 19", "──────────", "❯ typing▏", "──────────"])

    def test_long_lines_wrap_and_colors_come_back_after_the_box(self):
        from smartness.tui import Bottom
        screen = Screen()
        with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((40, 12))):
            bottom = Bottom(lambda: ["box"], out=screen, err=screen)
            bottom.start()
            print("\x1b[2m" + "x" * 50, end="")
            self.assertEqual(bottom.sgr, "\x1b[2m")
            print("y", end="")
            self.assertEqual(screen.text(), "x" * 40 + "\n" + "x" * 10 + "y\nbox")
            bottom.stop()

    def test_a_question_moves_it_aside(self):
        from smartness.tui import Bottom
        screen = Screen()
        with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((40, 12))):
            bottom = Bottom(lambda: ["BOX"], out=screen, err=screen)
            bottom.start()
            with bottom.paused():
                print("Allow it? (y/N) ", end="")
                self.assertNotIn("BOX", screen.text())
                screen.write("y\n")                     # what the terminal echoes
            self.assertEqual(screen.text(), "Allow it? (y/N) y\nBOX")
            bottom.stop()

class TestClip(unittest.TestCase):
    def test_clip_counts_only_visible_characters(self):
        from smartness.tui import clip
        self.assertEqual(clip("\x1b[1m❯ \x1b[0mabcdef", 4), "\x1b[1m❯ \x1b[0mab")
