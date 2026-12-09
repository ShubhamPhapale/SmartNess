"""
smartness/ai: LAYER 1, talking to models. Knows nothing about agents or tools.

  transcript.py     the canonical conversation format + the Reply shape
  provider.py       Provider base: HTTP, retries, SSE, auth refresh, wire log
  gemini.py         Gemini (AI Studio key) + Vertex AI (Google Cloud credits)
  openai_compat.py  Chat Completions: my Colab server, Ollama, llama.cpp,
                    vLLM, LM Studio, OpenAI, OpenRouter, Groq, ...
  anthropic.py      Messages API
  decisions.py      a DECISION model (Gemini Decision 1): yes/no probabilities,
                    no text; not a Provider, so it has its own tiny client

OPEN/CLOSED: adding a provider never edits this package's other files.
Write one codec module (encode, decode, consume_stream, auth_headers),
then call register_provider("name", MyProvider) from anywhere, and
--provider name works everywhere (REPL, evals, subagents).
"""

from .anthropic import AnthropicProvider
from .decisions import GeminiDecisions
from .gemini import GeminiProvider, VertexProvider
from .openai_compat import OpenAICompatProvider
from .provider import Provider, ProviderError

PROVIDERS: dict[str, type[Provider]] = {
    "gemini": GeminiProvider,
    "vertex": VertexProvider,
    "openai": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
}


def register_provider(name: str, cls: type[Provider]) -> None:
    """Make a new codec selectable by name (LLM_PROVIDER / --provider)."""
    PROVIDERS[name] = cls


__all__ = ["PROVIDERS", "register_provider", "Provider", "ProviderError",
           "GeminiProvider", "VertexProvider", "OpenAICompatProvider", "AnthropicProvider",
           "GeminiDecisions"]
