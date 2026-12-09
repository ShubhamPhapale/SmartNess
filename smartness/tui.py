"""
tui.py: the terminal INPUT line and the spinner, from scratch (termios + ANSI).

WHY NOT `input()` OR THE `readline` MODULE
------------------------------------------
input() gives no Shift+Tab (the mode switch), no multi-line paste and no
completion of /commands. The stdlib `readline` module is a wrapper around
GNU readline or, on macOS, libedit, and the two differ in exactly the
places I need (key bindings, a key that isn't a character). A line editor
is small once you see what a terminal really sends, so I wrote one. This
file is that lesson:

  WHAT A KEY IS ON THE WIRE (cbreak mode: bytes arrive as they're typed)
    a, b, é            the character's UTF-8 bytes (é is two bytes)
    Enter, Backspace   \\r (or \\n), \\x7f
    Ctrl-A ... Ctrl-Z  bytes 1 ... 26 (Ctrl-C is 3, Ctrl-D is 4)
    arrows, Home, End  ESC [ A/B/C/D, ESC [ H/F (or ESC O H/F, ESC [ 1~/4~)
    Delete             ESC [ 3 ~        Shift+Tab   ESC [ Z
    Option/Alt+arrow   ESC [ 1 ; 3 D    (or ESC b / ESC f on macOS)
  A CSI sequence (ESC [) ends at its first byte in @..~, so it is read
  whole: reading a fixed 3 bytes would leak the `~` of Delete into the line.

  BRACKETED PASTE
    The editor asks the terminal (ESC [ ? 2004 h) to wrap pasted text in
    ESC [ 200 ~ ... ESC [ 201 ~. Without it a pasted paragraph is just
    typing, and its first newline would press Enter: one paste, five tasks.
    A multi-line paste shows as [Pasted text #1 +4 lines] and is expanded
    when you press Enter (Claude Code does the same).

  WHILE THE AGENT WORKS (RunKeys)
    A terminal keeps whatever you type while a program is busy and hands it
    over later. Left alone, a Shift+Tab pressed during a run would arrive at
    the NEXT prompt and silently switch the mode. So during a run a small
    thread reads the keys itself: Shift+Tab switches the mode right away,
    Esc interrupts, and typed text goes into the box that Bottom keeps
    pinned under the output; Enter queues it for when the agent finishes.

  DRAWING
    The line is redrawn whole after each key: move the cursor back to where
    the prompt started, clear to the end of the screen (ESC [ J), print
    prompt + text, then move the cursor to its column. Long lines wrap, so
    "back to the start" means counting the rows above the cursor.

Three layers so the logic is testable without a terminal: decode_keys
(bytes -> key tokens), LineEditor.edit (tokens -> the final line, drawing
to any stream) and LineEditor.read (the real terminal around them).
Limits I accept: wide characters (CJK, emoji) count as one column, and
POSIX only (elsewhere it falls back to input()).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import re
import select
import shutil
import signal
import sys
import threading
import time
import unicodedata
from typing import Callable, Iterator

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
HISTORY_LIMIT = 500
MENU_ROWS = 8          # how many /command suggestions show under the input

CSI_KEYS = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end",
            "1~": "home", "7~": "home", "4~": "end", "8~": "end", "3~": "delete",
            "Z": "shift_tab", "1;3D": "word_left", "1;5D": "word_left",
            "1;3C": "word_right", "1;5C": "word_right"}
CONTROL_KEYS = {1: "home", 2: "left", 3: "ctrl_c", 4: "ctrl_d", 5: "end", 6: "right",
                8: "backspace", 9: "tab", 10: "enter", 11: "kill_end", 13: "enter",
                14: "down", 16: "up", 21: "kill_start", 23: "kill_word", 127: "backspace"}

Key = tuple  # (name, value): ("char", "a"), ("paste", "two\nlines"), ("left", "")


def decode_keys(read_byte: Callable[[], bytes],
                read_soon: Callable[[], bytes] | None = None) -> Iterator[Key]:
    """
    Raw terminal bytes -> key tokens. read_byte() returns b"" at the end.
    read_soon() reads the byte after an ESC, returning b"" if none arrives
    quickly: that is the ONLY way to tell the Esc key (a lone ESC) from the
    start of an arrow key (ESC [ A), which arrives all at once.
    """
    read_soon = read_soon or read_byte
    pushed = b""                      # a byte read too far, to decode next
    while True:
        b, pushed = (pushed, b"") if pushed else (read_byte(), b"")
        if not b:
            return
        c = b[0]
        if c == 0x1B:
            n = read_soon()
            if n == b"[":
                seq = b""
                while True:   # CSI: parameter bytes, then one final byte in @..~
                    x = read_byte()
                    if not x:
                        return
                    seq += x
                    if 0x40 <= x[0] <= 0x7E:
                        break
                s = seq.decode("ascii", "replace")
                if s == "200~":
                    yield ("paste", _read_paste(read_byte))
                else:
                    yield (CSI_KEYS.get(s, "ignore"), "")
            elif n == b"O":   # SS3: some terminals send Home/End/arrows this way
                yield ({"H": "home", "F": "end", "C": "right", "D": "left", "A": "up",
                        "B": "down"}.get(read_byte().decode("ascii", "replace"), "ignore"), "")
            elif n in (b"b", b"f"):
                yield ("word_left" if n == b"b" else "word_right", "")
            elif n == b"\x7f":
                yield ("kill_word", "")
            else:             # the Esc key itself; anything after it is its own key
                yield ("esc", "")
                pushed = n
            continue
        if c < 32 or c == 127:
            yield (CONTROL_KEYS.get(c, "ignore"), "")
            continue
        size = 1 if c < 0x80 else 2 if c < 0xE0 else 3 if c < 0xF0 else 4
        for _ in range(size - 1):
            b += read_byte()
        yield ("char", b.decode("utf-8", "replace"))


def _read_paste(read_byte: Callable[[], bytes]) -> str:
    end, data = b"\x1b[201~", b""
    while not data.endswith(end):
        x = read_byte()
        if not x:
            break
        data += x
    text = data[:-len(end)] if data.endswith(end) else data
    return text.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


class LineEditor:
    """One line of input with editing, history, completion and paste."""

    def __init__(self, history_file: pathlib.Path | None = None,
                 complete: Callable[[str], list] | None = None):
        """complete(text) returns what `text` could become: full lines, or
        (line, help) pairs, in the order the menu shows them. "/mo" gives
        the commands; "/model " gives that command's choices."""
        self.history_file = history_file
        self.history = self._load_history()
        self.complete = complete or (lambda text: [])
        self.pastes: dict[str, str] = {}   # placeholder -> pasted text

    # -- the real terminal -------------------------------------------------
    def read(self, prompt: str, on_shift_tab: Callable[[], str] | None = None,
             footer: Callable[[], str] | None = None, initial: str = "",
             framed: bool = False) -> str:
        if not sys.stdin.isatty():
            return input(prompt)
        try:
            import termios
            import tty
        except ImportError:
            return input(prompt)
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            attrs = termios.tcgetattr(fd)
            attrs[3] &= ~termios.ISIG     # Ctrl-C arrives as a key, not a signal
            termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
            sys.stdout.write("\x1b[?2004h")   # bracketed paste on
            soon = lambda: os.read(fd, 1) if select.select([fd], [], [], 0.05)[0] else b""
            return self.edit(prompt, decode_keys(lambda: os.read(fd, 1), soon), sys.stdout,
                             on_shift_tab, footer, initial, framed)
        finally:
            sys.stdout.write("\x1b[?2004l")
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    # -- the editing logic (tests drive this with fake keys) ---------------
    def edit(self, prompt: str, keys: Iterator[Key], out, on_shift_tab=None,
             footer: Callable[[], str] | None = None, initial: str = "",
             framed: bool = False) -> str:
        """`footer` draws a status line UNDER the input (model, mode, context)
        while you type; typing `/` replaces it with a menu of matching
        commands. Both are erased when you press Enter, so the scrollback
        keeps only what you sent. `initial` pre-fills the line (text you
        typed while the agent was working). `framed` draws a rule right under
        the input, so with the rule the caller prints above it the line sits
        in a box, as in Claude Code: the menu or footer goes below the box,
        and after Enter the box stays around what you sent."""
        self._footer, self._sel, self._hide_menu = footer, 0, False
        self._framed = framed
        head, newline, prompt = prompt.rpartition("\n")   # lines above the input print once
        if newline:
            out.write(head + "\n")
        buf: list[str] = list(initial)
        pos = len(buf)
        hist = len(self.history)
        draft = ""
        self._row = 0
        self._draw(out, prompt, buf, pos)
        for name, value in keys:
            menu = self._menu(buf)
            if menu and name in ("up", "down"):        # the menu takes the arrows
                self._sel = (self._sel + (1 if name == "down" else -1)) % len(menu)
                self._draw(out, prompt, buf, pos)
                continue
            text = "".join(buf)
            if menu and name == "tab" and text != menu[self._sel][0]:
                buf = list(menu[self._sel][0] + " ")
                pos, self._sel = len(buf), 0
                self._draw(out, prompt, buf, pos)
                continue
            if name == "enter" and not self._hide_menu and self._items(text):
                pick = menu[self._sel][0]
                if self._items(pick + " "):   # it has choices (/model, /settings): open them
                    buf = list(pick + " ")
                    pos, self._sel = len(buf), 0
                    self._draw(out, prompt, buf, pos)
                    continue
                buf, pos = list(pick), len(pick)
            if name not in ("up", "down", "esc"):
                self._sel, self._hide_menu = 0, False
            if name == "enter":
                self._draw(out, prompt, buf, len(buf), final=True)
                out.write("\n")             # framed: to the line under the box
                out.flush()
                line = self._expand("".join(buf))
                self._remember(line)
                return line
            if name == "char":
                buf.insert(pos, value)
                pos += 1
            elif name == "paste":
                text = value.strip("\n")   # a copied line's trailing newline must not send it
                if "\n" in text:
                    text = self._placeholder(text)
                buf[pos:pos] = list(text)
                pos += len(text)
            elif name == "backspace" and pos:
                pos -= 1
                del buf[pos]
            elif name == "delete" and pos < len(buf):
                del buf[pos]
            elif name == "left":
                pos = max(0, pos - 1)
            elif name == "right":
                pos = min(len(buf), pos + 1)
            elif name == "home":
                pos = 0
            elif name == "end":
                pos = len(buf)
            elif name in ("word_left", "kill_word"):
                start = pos
                while pos and buf[pos - 1] == " ":
                    pos -= 1
                while pos and buf[pos - 1] != " ":
                    pos -= 1
                if name == "kill_word":
                    del buf[pos:start]
            elif name == "word_right":
                while pos < len(buf) and buf[pos] == " ":
                    pos += 1
                while pos < len(buf) and buf[pos] != " ":
                    pos += 1
            elif name == "kill_start":
                del buf[:pos]
                pos = 0
            elif name == "kill_end":
                del buf[pos:]
            elif name in ("up", "down") and self.history:
                if hist == len(self.history):
                    draft = "".join(buf)
                hist = max(0, hist - 1) if name == "up" else min(len(self.history), hist + 1)
                text = draft if hist == len(self.history) else self.history[hist]
                if "\n" in text:
                    text = self._placeholder(text)
                buf, pos = list(text), len(text)
            elif name == "esc":
                self._hide_menu = True
            elif name == "shift_tab" and on_shift_tab:
                self._erase(out)   # the callback may print ("[mode] plan ..."): give it a clean line
                prompt = on_shift_tab().rpartition("\n")[2]
            elif name == "ctrl_c":
                if buf:
                    buf, pos = [], 0
                else:
                    self._draw(out, prompt, buf, pos, final=True)
                    out.write("\n")
                    raise KeyboardInterrupt
            elif name == "ctrl_d":
                if not buf:
                    self._draw(out, prompt, buf, pos, final=True)
                    out.write("\n")
                    raise EOFError
                if pos < len(buf):
                    del buf[pos]
            self._draw(out, prompt, buf, pos)
        raise EOFError   # the key stream ended (stdin closed)

    def _erase(self, out) -> None:
        """Remove the input line(s) from the screen, cursor at their start."""
        if self._row:
            out.write(f"\x1b[{self._row}A")
        out.write("\r\x1b[J")
        out.flush()
        self._row = 0

    def _draw(self, out, prompt: str, buf: list[str], pos: int, final: bool = False) -> None:
        cols = max(20, shutil.get_terminal_size().columns)
        width = len(ANSI.sub("", prompt))
        self._erase(out)
        out.write(prompt + "".join(buf))
        end = width + len(buf)
        if end and end % cols == 0:
            out.write(" \r")   # a full last row: force the wrap so the cursor row is known
        row, col = divmod(width + pos, cols)
        up = end // cols - row
        below = [] if final else self._menu_lines(buf, cols)
        footer = getattr(self, "_footer", None)
        if not final and not below and footer:
            text = footer()
            room = cols - 1 + len(text) - len(ANSI.sub("", text))   # never wrap the footer
            below = [text[:room] + "\x1b[0m"]
        framed = getattr(self, "_framed", False)
        if framed:
            below = ["\x1b[2m" + "─" * cols + "\x1b[0m"] + below   # the box's bottom edge
        for line in below:
            out.write("\n" + line)
        if final and framed:
            # What you sent stays boxed in the scrollback (the footer and menu
            # were never drawn on this pass). The cursor stays under the box.
            out.flush()
            self._row = 0
            return
        up += len(below)
        if up:
            out.write(f"\x1b[{up}A")
        out.write("\r" + (f"\x1b[{col}C" if col else ""))
        out.flush()
        self._row = row

    def _items(self, text: str) -> list[tuple[str, str]]:
        if not text.startswith("/") or "\n" in text:
            return []
        items = [(c, "") if isinstance(c, str) else tuple(c) for c in self.complete(text)]
        return [i for i in items if i[0].startswith(text)]

    def _menu(self, buf: list[str]) -> list[tuple[str, str]]:
        """What the line could become, unless Esc closed the menu."""
        return [] if getattr(self, "_hide_menu", False) else self._items("".join(buf))

    def _menu_lines(self, buf: list[str], cols: int) -> list[str]:
        menu = self._menu(buf)
        if not menu:
            return []
        self._sel = min(getattr(self, "_sel", 0), len(menu) - 1)
        text = "".join(buf)
        base = text[:text.rfind(" ") + 1]       # show only the part being chosen
        top = max(0, self._sel - MENU_ROWS + 1)  # scroll to keep the selection visible
        shown = menu[top:top + MENU_ROWS]
        width = max(len(n) - len(base) for n, _ in shown)
        lines = []
        for i, (name, help_text) in enumerate(shown, top):
            row = f"  {name[len(base):]:<{width}}  {help_text}"[:cols - 1]
            lines.append(f"\x1b[36m{row}\x1b[0m" if i == self._sel else f"\x1b[2m{row}\x1b[0m")
        if len(menu) > MENU_ROWS:
            lines.append(f"\x1b[2m  ({self._sel + 1}/{len(menu)}, ↑↓ for more; type to filter)\x1b[0m")
        return lines

    def _placeholder(self, text: str) -> str:
        key = f"[Pasted text #{len(self.pastes) + 1} +{text.count(chr(10)) + 1} lines]"
        self.pastes[key] = text
        return key

    def _expand(self, line: str) -> str:
        for key, text in self.pastes.items():
            line = line.replace(key, text)
        self.pastes.clear()
        return line

    # -- history: one JSON string per line, so entries may contain newlines --
    def _load_history(self) -> list[str]:
        if not self.history_file or not self.history_file.is_file():
            return []
        entries = []
        for line in self.history_file.read_text(encoding="utf-8").splitlines()[-HISTORY_LIMIT:]:
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
        return entries

    def _remember(self, line: str) -> None:
        if not line.strip() or (self.history and self.history[-1] == line):
            return
        self.history.append(line)
        if self.history_file:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            # 0600: what you type can be private
            fd = os.open(self.history_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")


def clip(text: str, width: int) -> str:
    """Cut colored text to `width` visible characters (escapes kept whole)."""
    out, seen, i = [], 0, 0
    while i < len(text) and seen < width:
        m = ANSI.match(text, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        out.append(text[i])
        seen += 1
        i += 1
    return "".join(out)


class Spinner:
    """`⠋ Thinking… 3s · esc to interrupt` while the agent works. A thread
    redraws it every 0.1 s. On its own it owns one line (stop() erases it);
    inside a Bottom (below) it is just that block's first line."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, out=sys.stdout, extra: Callable[[], str] | None = None):
        self.out = out
        self.extra = extra   # live status after the timer (the mode)
        self.region: Bottom | None = None
        self.label, self.t0 = "", 0.0
        self._thread: threading.Thread | None = None
        self._done = threading.Event()

    def line(self) -> str | None:
        """The current frame, or None when it isn't spinning."""
        if self._thread is None:
            return None
        elapsed = time.monotonic() - self.t0
        frame = self.FRAMES[int(elapsed * 10) % len(self.FRAMES)]
        line = f"\x1b[2m{self.label}… {int(elapsed)}s · esc to interrupt\x1b[0m"
        more = self.extra() if self.extra else ""
        if more and len(ANSI.sub("", line + more)) + 5 < shutil.get_terminal_size().columns:
            line += f"\x1b[2m · \x1b[0m{more}"
        return f"\x1b[36m{frame}\x1b[0m {line}\x1b[0m"

    def start(self, label: str) -> None:
        self.stop()
        self.label, self.t0 = label, time.monotonic()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._spin, args=(self._done,), daemon=True)
        self._thread.start()

    def _spin(self, done: threading.Event) -> None:
        first = True
        while not done.wait(0 if first else 0.1):
            first = False
            if self.region:
                self.region.refresh()
                continue
            line = self.line()
            if line:
                self.out.write(f"\r\x1b[J{line}")
                self.out.flush()

    def stop(self) -> None:
        if self._thread is not None:
            self._done.set()
            self._thread.join()
            self._thread = None
            if self.region:
                self.region.refresh()
            else:
                self.out.write("\r\x1b[J")
                self.out.flush()


class Bottom:
    """
    WHILE THE AGENT WORKS: a block pinned under everything else (the spinner,
    the input box, the footer), as in Claude Code. The terminal has no such
    thing as a pinned area; it is an illusion kept up by one rule: nothing
    reaches the screen except through here.

    start() replaces sys.stdout and sys.stderr with pipes into write(). Each
    write erases the block (ESC [ J from the cursor), lets the text through,
    and draws the block again under it, then puts the cursor back exactly
    where the text ended, so the next piece of a streamed answer continues
    on its line. To know where that is, it follows every character the text
    writes: the column, and the color in effect (redrawn after the block,
    which resets colors). Typing and the spinner's ticks call refresh().
    """

    def __init__(self, lines: Callable[[], list[str]], out=None, err=None):
        self.lines = lines
        self.out, self.err = out or sys.stdout, err or sys.stderr
        self.lock = threading.RLock()
        self.drawn = 0          # rows of the block on screen (0: hidden)
        self.col = 0            # where the text cursor is on its row
        self.sgr = ""           # the text's colors, to restore after the block
        self.held = False       # paused(): text passes straight through
        self._saved = None

    def start(self) -> None:
        self._saved = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Pipe(self, self.out), _Pipe(self, self.err)
        self.out.write("\x1b[?25l")            # the box draws its own cursor
        self.refresh()

    def stop(self) -> None:
        with self.lock:
            self._hide()
            if self._saved:
                sys.stdout, sys.stderr = self._saved
                self._saved = None
            self.out.write("\x1b[?25h")
            self.out.flush()

    @contextlib.contextmanager
    def paused(self):
        """Out of the way for a y/n question: hidden, real cursor back."""
        with self.lock:
            self._hide()
            self.held = True
            self.out.write("\x1b[?25h")
            self.out.flush()
        try:
            yield
        finally:
            with self.lock:
                self.held = False
                self.col, self.sgr = 0, ""      # the answer's Enter ended the line
                self.out.write("\x1b[?25l")
                self._show()
                self.out.flush()

    def refresh(self) -> None:
        with self.lock:
            if not self.held:
                self._hide()
                self._show()
                self.out.flush()

    def write(self, stream, text: str) -> None:
        with self.lock:
            if self.held:
                stream.write(text)
                return
            self._hide()
            if stream is not self.out:
                self.out.flush()
            stream.write(text)
            stream.flush()
            self._follow(text)
            self._show()
            self.out.flush()

    def _hide(self) -> None:
        if self.drawn:
            self.out.write("\x1b[J")   # the cursor is where the text ended: all below goes
            self.drawn = 0

    def _show(self) -> None:
        try:
            lines = self.lines()
        except Exception:
            lines = []
        if not lines:
            return
        cols = max(20, shutil.get_terminal_size().columns)
        if self.col >= cols:            # a full row waits to wrap: wrap it now
            self.out.write("\n")
            self.col = 0
        block = "\n".join(clip(line, cols - 1) + "\x1b[0m" for line in lines)
        if self.col:                    # under the unfinished line
            self.out.write("\x1b[0m\n" + block + f"\x1b[{len(lines)}A\r\x1b[{self.col}C")
        else:                           # on the empty line the text will continue on
            self.out.write("\r\x1b[0m" + block
                           + (f"\x1b[{len(lines) - 1}A" if len(lines) > 1 else "") + "\r")
        self.out.write(self.sgr)
        self.drawn = len(lines)

    def _follow(self, text: str) -> None:
        """Move self.col and self.sgr the way `text` moves the real cursor."""
        cols = max(20, shutil.get_terminal_size().columns)
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b":
                m = ANSI.match(text, i)
                if not m:
                    i += 1
                    continue
                seq = m.group(0)
                if seq.endswith("m"):
                    self.sgr = "" if seq in ("\x1b[m", "\x1b[0m") else self.sgr + seq
                i = m.end()
                continue
            if ch in "\n\r":
                self.col = 0
            elif ch == "\t":
                self.col = min(cols, (self.col // 8 + 1) * 8)
            elif ch == "\b":
                self.col = max(0, self.col - 1)
            elif ch >= " ":
                if self.col >= cols:    # the terminal wraps before printing it
                    self.col = 0
                wide = unicodedata.east_asian_width(ch) in ("W", "F")
                self.col += 0 if unicodedata.combining(ch) else 2 if wide else 1
            i += 1


class _Pipe:
    """sys.stdout / sys.stderr during a run: everything goes through Bottom."""

    def __init__(self, bottom: Bottom, real):
        self._bottom, self._real = bottom, real

    def write(self, text: str) -> int:
        self._bottom.write(self._real, text)
        return len(text)

    def flush(self) -> None:
        self._real.flush()

    def __getattr__(self, name):    # isatty, fileno, encoding... as the real one
        return getattr(self._real, name)


class RunKeys:
    """
    The keyboard WHILE the agent works (see the module docstring). start()
    puts the terminal in cbreak mode (no echo, so typing can't scramble the
    output; Ctrl-C still sends SIGINT) and reads keys on a thread:
      Shift+Tab   on_shift_tab(): the mode changes now, for the next tool call
      Esc         interrupt the run (the same SIGINT Ctrl-C sends)
      text        a draft, shown under the spinner
      Enter       queue the draft: it is sent when the agent finishes
    paused() hands the terminal back for a y/n question asked mid-run.
    on_change() runs after every key, so the box can show it right away.
    """

    def __init__(self, on_shift_tab: Callable[[], None] = lambda: None, interrupt=None):
        self.on_shift_tab = on_shift_tab
        self.interrupt = interrupt or (lambda: os.kill(os.getpid(), signal.SIGINT))
        self.queued = ""             # the draft being typed
        self.sent: list[str] = []    # drafts you pressed Enter on, oldest first
        self.on_change: Callable[[], None] = lambda: None
        self.bottom: Bottom | None = None   # set during a run: paused() moves it aside
        self._thread: threading.Thread | None = None
        self._stop, self._pause, self._idle = threading.Event(), threading.Event(), threading.Event()
        self._fd, self._old = None, None

    def handle(self, name: str, value: str) -> None:
        if name == "shift_tab":
            self.on_shift_tab()
        elif name == "esc":
            self.interrupt()
        elif name in ("char", "paste"):
            self.queued += value
        elif name == "enter":
            if self.queued.strip():
                self.sent.append(self.queued.strip())
            self.queued = ""
        elif name == "backspace":
            self.queued = self.queued[:-1]
        elif name == "kill_start":
            self.queued = ""
        self.on_change()

    def start(self) -> None:
        self.queued, self.sent = "", []
        if not sys.stdin.isatty():
            return
        try:
            import termios
            import tty
        except ImportError:
            return
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._stop.clear()
        self._pause.clear()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        import termios
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    @contextlib.contextmanager
    def paused(self):
        """The terminal back to normal (echo, line editing) for an input()."""
        if self._thread is None:
            yield
            return
        aside = self.bottom.paused() if self.bottom else contextlib.nullcontext()
        import termios
        import tty
        self._idle.clear()
        self._pause.set()
        self._idle.wait(0.5)            # the thread has stopped reading
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
        try:
            with aside:
                yield
        finally:
            tty.setcbreak(self._fd)
            self._pause.clear()

    def _read(self) -> None:
        while not self._stop.is_set():
            if self._pause.is_set():
                self._idle.set()
                time.sleep(0.02)
                continue
            if not select.select([self._fd], [], [], 0.05)[0]:
                continue
            data = os.read(self._fd, 1024)
            if data.endswith(b"\x1b") and select.select([self._fd], [], [], 0.03)[0]:
                data += os.read(self._fd, 1024)   # an arrow key split across reads is not Esc
            chunk = io.BytesIO(data)
            for name, value in decode_keys(lambda: chunk.read(1)):
                self.handle(name, value)
