"""
policy.py: SAFETY POLICY. What the agent may touch, and when a human is asked.

WHY A SEPARATE MODULE
---------------------
Tools EXECUTE; this file DECIDES. Production harnesses keep the two apart
(Claude Code's `permissions` settings, Codex's sandbox policy): when the
rules are plain data, I can read them in one screen, test them in
isolation, and later load them from a config file without touching any
tool. Add-ons import from here; nothing here imports an add-on.

THE THREAT MODEL IN ONE PARAGRAPH (the "lethal trifecta")
---------------------------------------------------------
An agent that has (1) private data (.env with API keys), (2) untrusted
content (web pages, files someone else wrote) and (3) an exfiltration
channel (web_fetch to any URL, bash with network) can be talked into
leaking (1) through (3) by text hidden in (2). No single rule fixes that;
layers do:
  - SECRET PATHS: file tools refuse secret files outright (data side);
  - GATED EFFECTS: every tool whose effect is write, exec, network or
    persist asks the user in default mode (addons/modes.py). Keyed by
    EFFECT, not by name, so a tool I add next year is covered on day one;
  - ENV SCRUB: bash subprocesses never inherit secret-looking variables;
  - BASH BLOCKLIST: refuses representative catastrophic commands.
Every refusal is an ERROR STRING naming the rule, so the model can adapt
(error-as-feedback) and the user can see which policy fired.

HONEST LIMITS (worth teaching)
------------------------------
Blocklists and name-based scrubbing are bypassable BY CONSTRUCTION
(`bash -c "$(echo cm0gLXJmIC8K | base64 -d)"`). They cover the documented
intent, not completeness. Completeness needs OS-level sandboxing underneath
(seatbelt / namespaces), which is on the roadmap in README.md.
"""

from __future__ import annotations

import fnmatch
import os
import pathlib
import re
import shlex

from .core.tool import EXEC, NETWORK, PERSIST, WRITE, Tool

# ---------------------------------------------------------------------------
# 1. Secret paths: file tools never read, write, grep or edit these.
# ---------------------------------------------------------------------------
SECRET_FILE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx",
    "id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*",
    ".netrc", ".pgpass", "credentials.json", "*.keystore",
)
# a path INSIDE one of these directories is secret too
SECRET_DIRS = (".ssh", ".aws", ".gnupg", ".config/gcloud", ".docker")
# templates are documentation, not secrets
SECRET_ALLOW = (".env.example", ".env.sample", ".env.template")


def secret_reason(path) -> str | None:
    """Return why `path` is off-limits, or None if it is fine."""
    p = pathlib.PurePosixPath(str(path).replace("\\", "/"))
    name = p.name
    if name in SECRET_ALLOW:
        return None
    for pat in SECRET_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return f"secret file ({pat})"
    posix = "/" + p.as_posix().lstrip("/") + "/"
    for d in SECRET_DIRS:
        if f"/{d}/" in posix:
            return f"inside a secret directory ({d})"
    return None


# ---------------------------------------------------------------------------
# 2. Gated effects: asked y/n in default mode (auto mode skips the question,
#    plan mode hides these tools entirely). The reason is shown to the user.
# ---------------------------------------------------------------------------
GATED_EFFECTS = {
    WRITE: "changes files",
    EXEC: "runs commands on this machine",
    NETWORK: "sends data to the outside world (possible exfiltration)",
    PERSIST: "writes into every future session's system prompt",
}


def approval_reason(tool: Tool, args: dict) -> str | None:
    """Why this call needs a human "y" in default mode, or None if it doesn't."""
    return GATED_EFFECTS.get(tool.effect_of(args))


# ---------------------------------------------------------------------------
# 3. Env scrub: what a bash subprocess may inherit.
# ---------------------------------------------------------------------------
SECRET_ENV = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|ACCESS_KEY|PRIVATE_KEY)",
                        re.IGNORECASE)


def scrubbed_env(environ=None) -> dict:
    """Copy of the environment without secret-looking variables. Best-effort
    by NAME (a key stored as FOO=... slips through), which is why secret
    FILES are blocked separately."""
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not SECRET_ENV.search(k)}


# ---------------------------------------------------------------------------
# 4. Bash blocklist: (regex, reason) pairs, plus a structural `rm` check.
#    Deliberately SMALL: it blocks catastrophic patterns while normal work
#    ('rm -rf build/', 'git push') stays untouched.
# ---------------------------------------------------------------------------
BASH_BLOCKLIST = [
    (r"(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b", "piping downloads into a shell"),
    (r"\bsudo\b", "sudo (privilege escalation)"),
    (r"\bmkfs(\.\w+)?\b", "mkfs (filesystem destruction)"),
    (r"\bdd\b[^|]*\bof=/dev/", "dd writing to a device"),
    (r">\s*/dev/(sd|hd|nvme|disk)\w*", "overwriting a disk device"),
    (r":\(\)\s*\{.*\}\s*;\s*:", "fork bomb"),
    (r"(^|[\s/'\"=<>|;&])\.env(?!\.(?:example|sample|template)\b)(\.[\w-]+)?($|[\s'\";|&>)])",
     "touches a secret file (.env)"),
]

# `rm` targets that mean "everything": root or home, in their common spellings
_RM_DANGEROUS_TARGETS = {"/", "/*", "~", "~/", "~/*", "$HOME", "$HOME/", "$HOME/*",
                         "${HOME}", "${HOME}/", "${HOME}/*", "/.", "/.."}


def _rm_is_catastrophic(segment: str) -> bool:
    """Structural check instead of one giant regex: parse the command, find
    `rm`, collect its flags in ANY spelling (-rf, -fr, -r -f, --recursive
    --force) and its targets, and refuse a recursive delete of root/home."""
    try:
        argv = shlex.split(segment, posix=True)
    except ValueError:
        return False
    for i, tok in enumerate(argv):
        if pathlib.PurePosixPath(tok).name != "rm":
            continue
        flags, targets = set(), []
        for a in argv[i + 1:]:
            if a == "--":
                continue
            if a.startswith("--"):
                flags.add(a)
            elif a.startswith("-") and len(a) > 1:
                flags.update(a[1:])
            else:
                targets.append(a)
        recursive = bool({"r", "R", "--recursive"} & flags)
        if recursive and any(t in _RM_DANGEROUS_TARGETS for t in targets):
            return True
    return False


def bash_refusal(cmd: str) -> str | None:
    """Return the policy reason if `cmd` must be refused, else None."""
    for pattern, why in BASH_BLOCKLIST:
        if re.search(pattern, cmd):
            return why
    # check every command in a chain: a; b && c || d | e
    for segment in re.split(r"&&|\|\||[;|\n]", cmd):
        if _rm_is_catastrophic(segment):
            return "recursive rm on / or home"
    return None
