#!/usr/bin/env python3
"""
main.py: run SmartNess.

  python3 main.py                                   # Gemini (GOOGLE_API_KEY in .env)
  python3 main.py --provider openai --base-url http://localhost:11434/v1 --model qwen3:1.7b
  python3 main.py --once "list the python files"    # one task, then exit

Everything lives in smartness/ (start reading at smartness/__init__.py).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from smartness.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
