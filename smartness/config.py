"""
config.py: CONFIGURATION. Environment + CLI flags -> a ready Provider.

WHAT THIS TEACHES
-----------------
One function, make_client(), is the single place that turns settings into a
provider. The REPL (cli.py) and the evals both call it. Before that, the
evals built their own client and quietly ignored my model setting, so "the
model the evals test" and "the model I run" had drifted apart.

SETTINGS (env or .env; CLI flags win; old GEMINI_* names still work)
--------------------------------------------------------------------
  LLM_PROVIDER          gemini | vertex | openai | anthropic   (default gemini)
  LLM_MODEL             fallback GEMINI_MODEL, then the provider's default
  LLM_API_KEY           fallback per provider: GOOGLE_API_KEY / GEMINI_API_KEY,
                        OPENAI_API_KEY, ANTHROPIC_API_KEY
  LLM_BASE_URL          openai: e.g. https://<colab-tunnel>/v1 or
                        http://localhost:11434/v1 (Ollama)
  LLM_CONTEXT_TOKENS    the MODEL's context window (history budget is derived
                        from it, see context.history_budget)
  LLM_MAX_OUTPUT_TOKENS per-reply output cap        (fallback GEMINI_MAX_OUTPUT_TOKENS)
  LLM_THINKING          minimal | low | medium | high | "" (fallback GEMINI_THINKING_LEVEL)
  LLM_INCLUDE_THOUGHTS  Gemini reasoning summaries: on by default, 0 turns them off
                        (fallback GEMINI_INCLUDE_THOUGHTS)
  LLM_REVIEWER          auto-mode reviewer: same | off | <named model> (cli.py)
  LLM_REVIEWER_FAST     its stage-1 check: auto | gemini-decision-1 | llm
  VERTEX_PROJECT, VERTEX_LOCATION, VERTEX_ACCESS_TOKEN   vertex only

KEY LOADING (no python-dotenv; we parse .env ourselves to stay dep-free)
------------------------------------------------------------------------
Two places, first match per variable wins, and real env vars beat both:
  <source checkout>/.env      when you run from a clone (python3 main.py)
  ~/.smartness/.env           when SmartNess is installed (pipx / uv tool)
NEVER the current directory's .env. That was my first version, and it is a
key leak: the folder you run in may be a stranger's repo, and its .env can
set LLM_BASE_URL to their server. The next request would carry YOUR key in
its headers to THEM. Where the keys and the endpoint come from must be
somewhere only you write.
Only this module reads configuration; everything else receives objects.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

from .ai import PROVIDERS
from .resources import user_dir

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
THINKING_LEVELS = ("minimal", "low", "medium", "high")


class ConfigError(Exception):
    """A setting is missing or invalid; the message says how to fix it."""


def load_dotenv(path: str | os.PathLike | None = None) -> list[pathlib.Path]:
    """Minimal .env parser: KEY=VALUE lines, `#` comments, optional quotes.
    Inline comments (whitespace before #) are stripped from unquoted values.
    Never overrides a variable that is already set. Returns the files read.

    Without a path it reads BOTH the checkout's .env (when you run from a
    clone) and ~/.smartness/.env, in that order: a key kept in one and a
    setting in the other must both count. The first to set a name wins,
    and your environment beats both."""
    candidates = [pathlib.Path(path)] if path else [PROJECT_ROOT / ".env", user_dir() / ".env"]
    used = []
    for p in candidates:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            k, v = line.split("=", 1)
            v = v.strip()
            if v and v[0] in "\"'":
                v = v[1:v.index(v[0], 1)] if v.count(v[0]) >= 2 else v[1:]
            else:
                v = v.split(" #", 1)[0].split("\t#", 1)[0].rstrip()
            os.environ.setdefault(k.strip(), v)
        used.append(p)
    return used


def env_first(*names: str, default: str = "") -> str:
    """First non-empty environment value among `names`."""
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return default


def env_int(*names: str, default: int | None = None) -> int | None:
    """Integer from the first set name; bad values warn and fall back."""
    raw = env_first(*names)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"[config] ignoring non-integer {names[0]}={raw!r}", file=sys.stderr)
        return default


def env_float(*names: str) -> float | None:
    """A number from the first set name; bad values warn and are ignored."""
    raw = env_first(*names)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        print(f"[config] ignoring non-number {names[0]}={raw!r}", file=sys.stderr)
        return None


def env_bool(*names: str, default: bool = False) -> bool:
    raw = env_first(*names)
    return default if not raw else raw.lower() in ("1", "true", "yes", "on")


def env_level(*names: str, default: str | None) -> str | None:
    """Thinking level. Unset -> default; set but empty -> None (omit the
    setting entirely: pure model default). Invalid values are never sent to
    a provider: warn and fall back."""
    for n in names:
        if n in os.environ:
            v = os.environ[n].strip().lower() or None
            if v is not None and v not in THINKING_LEVELS:
                print(f"[config] ignoring invalid {n}={v!r} "
                      f"(use one of: {', '.join(THINKING_LEVELS)})", file=sys.stderr)
                return default
            return v
    return default


def load_profiles() -> dict:
    """
    NAMED MODELS: ~/.smartness/models.json. One conversation can use many
    models (a local Ollama for quick steps, a Colab GPU for a big open model,
    Gemini for the hard parts), so each gets a name:

      {"ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1",
                  "model": "qwen3:1.7b", "context_tokens": 32768},
       "colab":  {"provider": "openai", "base_url": "https://<tunnel>/v1",
                  "model": "my-model", "api_key_env": "COLAB_API_KEY"},
       "flash":  {"provider": "gemini", "model": "gemini-3.1-flash-lite"}}

    Optional per model: "context_tokens", "thinking", "temperature".
    Then `smart --model ollama` or `/model colab` mid-conversation. The file
    holds no secrets: `api_key_env` names the variable (in your environment
    or ~/.smartness/.env) that holds the key.
    """
    path = user_dir() / "models.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict) or not all(isinstance(v, dict) and v.get("provider")
                                             for v in data.values()):
        raise ConfigError(f"{path}: expected {{name: {{\"provider\": ..., \"model\": ...}}}}")
    return data


def make_client(provider: str | None = None, model: str | None = None,
                base_url: str | None = None, warn=None, *, api_key: str | None = None,
                context_tokens: int | None = None, isolated: bool = False):
    """
    Build the Provider described by flags + environment (or by a named model).
    `warn(msg)` receives non-fatal advice (e.g. "set LLM_CONTEXT_TOKENS").
    Raises ConfigError with a fix-it message when something required is missing.

    ISOLATED: the generic LLM_* settings describe ONE setup, the one you start
    with. A switch to another provider or a named model must not inherit
    them: LLM_API_KEY may be your Colab server's key, and inheriting it on a
    switch to Gemini would send that key to Google. So isolated clients take
    only explicit values and the vendor's own variables (GOOGLE_API_KEY, ...).
    """
    warn = warn or (lambda msg: print(f"[config] {msg}", file=sys.stderr))
    profiles = load_profiles()
    thinking = temperature = None
    if model in profiles and provider is None and base_url is None:
        prof = profiles[model]
        provider, model, base_url = prof["provider"], prof.get("model"), prof.get("base_url")
        if prof.get("api_key_env"):
            api_key = os.environ.get(prof["api_key_env"]) or None
            if not api_key:
                raise ConfigError(f"model {model!r}: set {prof['api_key_env']} (named by its "
                                  f"api_key_env) in your environment or {user_dir() / '.env'}")
        context_tokens = prof.get("context_tokens")
        thinking = prof.get("thinking")
        temperature = prof.get("temperature")
        isolated = True
    generic = (lambda *names: None) if isolated else env_first   # LLM_* only when not isolated
    name = (provider or env_first("LLM_PROVIDER", default="gemini")).lower()
    if name not in PROVIDERS:
        raise ConfigError(f"unknown provider {name!r}; choose one of: {', '.join(PROVIDERS)}")
    cls = PROVIDERS[name]
    google = name in ("gemini", "vertex")

    model = model or generic("LLM_MODEL", *(["GEMINI_MODEL"] if google else [])) or cls.default_model
    if not model:
        raise ConfigError(f"{name}: no model set. Use --model or LLM_MODEL "
                          f"(the name your server/provider uses, e.g. `ollama list`).")
    base_url = base_url or generic("LLM_BASE_URL") or None
    api_key = api_key or (env_first(*cls.key_env) if isolated else env_first("LLM_API_KEY", *cls.key_env))
    if name in ("gemini", "anthropic") and not api_key:
        hint = ("get one at https://aistudio.google.com/apikey and set GOOGLE_API_KEY"
                if name == "gemini" else "set ANTHROPIC_API_KEY")
        raise ConfigError(f"missing API key for {name}: {hint} (or LLM_API_KEY), in your "
                          f"environment or in {user_dir() / '.env'}")
    if name == "openai" and not base_url and not api_key:
        raise ConfigError("openai provider: set LLM_BASE_URL for a local/Colab server "
                          "(e.g. http://localhost:11434/v1), or OPENAI_API_KEY for api.openai.com; "
                          "to switch to one mid-conversation, name it in ~/.smartness/models.json")

    if context_tokens is None:
        context_tokens = (None if isolated else
                          env_int("LLM_CONTEXT_TOKENS", *(["GEMINI_CONTEXT_TOKENS"] if google else [])))
    if context_tokens is None and name == "openai":
        warn(f"LLM_CONTEXT_TOKENS not set; assuming a {cls.default_context_tokens}-token "
             f"window. Set it to your server's real context size (Ollama/llama.cpp "
             f"truncate silently when it is too small).")
    kwargs = dict(
        model=model, api_key=api_key, base_url=base_url,
        max_tokens=env_int("LLM_MAX_OUTPUT_TOKENS", *(["GEMINI_MAX_OUTPUT_TOKENS"] if google else [])),
        thinking_level=thinking or env_level("LLM_THINKING", *(["GEMINI_THINKING_LEVEL"] if google else []),
                                             default=cls.default_thinking),
        # Thought SUMMARIES cost nothing extra (thinking is billed either way)
        # and make the wait readable, so Gemini streams them unless you say 0.
        include_thoughts=env_bool("LLM_INCLUDE_THOUGHTS",
                                  *(["GEMINI_INCLUDE_THOUGHTS"] if google else []), default=google),
        context_tokens=context_tokens,
        # Unset: none is sent, and the model uses its own default (see Provider).
        temperature=temperature if isolated else env_float("LLM_TEMPERATURE"),
        timeout=env_int("LLM_TIMEOUT", default=120 if name == "openai" else 60),
    )
    if name == "vertex":
        project = env_first("VERTEX_PROJECT", "GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ConfigError("vertex: set VERTEX_PROJECT (your Google Cloud project id)")
        kwargs.update(project=project, location=env_first("VERTEX_LOCATION", default="global"))
    return cls(**kwargs)
