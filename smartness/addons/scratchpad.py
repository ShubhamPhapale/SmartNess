"""
addons/scratchpad.py: a private folder for THIS session's throwaway files.

WHY A HARNESS NEEDS ONE (Claude Code gives every session the same thing)
------------------------------------------------------------------------
Agents make a lot of intermediate stuff: a script to check a hypothesis, a
downloaded page, a draft, a big command output saved to grep later. With
nowhere else to put it, all of that lands in the user's project (and later
in a commit) or in a shared /tmp where other users and processes can read
or overwrite it. A scratchpad is the third option: one folder per session,
outside the project, readable only by you, that the agent is TOLD about.

  <system temp>/smartness-<uid>/<project>-<session>/     (mode 0700)

Living in the system temp dir is deliberate: the OS clears it on reboot or
by age, so scratch never piles up. Anything worth keeping belongs in the
project, and the prompt says so. SMARTNESS_SCRATCH moves it (tests point it
at a temp dir; you might point it at a bigger disk).

HOW THE TOOLS REACH IT
----------------------
The file tools are jailed to the project. This add-on asks the shared
Workspace to admit one more root (workspace.add_root), so `write` and
`read` accept absolute paths inside the scratchpad. Bash already can, and
it runs with the project as its working directory either way.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
import time
import uuid

from ..core import Addon
from ..resources import project_key
from ..workspace import Workspace


def scratch_base() -> pathlib.Path:
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    return pathlib.Path(os.environ.get("SMARTNESS_SCRATCH")
                        or pathlib.Path(tempfile.gettempdir()) / f"smartness-{uid}")


class Scratchpad(Addon):
    name = "scratchpad"

    def __init__(self, workspace: Workspace):
        project = project_key(workspace.root)[-40:].lstrip("-")
        session = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        base = scratch_base()
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.dir = base / f"{project}-{session}"
        self.dir.mkdir(mode=0o700)
        self.dir = workspace.add_root(self.dir)

    def prompt(self) -> str:
        return (f"SCRATCHPAD\n- {self.dir} is your private folder for this session. Use it "
                "(by absolute path) for intermediate files: throwaway scripts, drafts, saved "
                "command output, downloads. Never put those in the project or in /tmp.\n"
                "- It may be cleared once the session ends: anything the user should keep "
                "goes in the project.")
