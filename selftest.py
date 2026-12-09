#!/usr/bin/env python3
"""
selftest.py: run every offline test. No API key, no network, stdlib only.

  python3 selftest.py          (same as: python3 -m unittest discover -s tests -t .)

The tests live in tests/, one file per layer:
  test_ai.py         codecs, streaming, retries, the wire log
  test_core.py       the loop's rules, hooks, the toolbox, context
  test_addons.py     every add-on against a real temp workspace
  test_teamwork.py   agent teams end to end with real tools
  test_app.py        config, presets, the CLI and its commands, evals, conformance
  test_tui.py        the input line (fed real terminal bytes) and the renderer

For a LIVE check: python3 main.py --once "hi"   and   python3 evals.py
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
