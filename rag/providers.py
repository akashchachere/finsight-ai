"""Embedding + LLM providers over plain HTTP (no vendor SDKs). Swap via env vars."""
import hashlib
import math
import re

import requests

from . import config


class RagError(Exception):
    """Configuration / provider problem with a human-readable message."""


def _post(url, *, json, headers=None, timeout=None, hint=""):
    try:
        r = requests.post(url, json=json, headers=headers, timeout=timeout or config.LLM_TIMEOUT)
    except requests.RequestException as exc:
        raise RagError(f"Cannot reach {url} ({exc.__class__.__name__}). {hint}".strip()) from exc
    if not r.ok:
        raise RagError(f"{url} returned {r.status_code}: {r.text[:300]}. {hint}".strip())
    return r.json()


# ------------------------------------------------------------------ embeddings
class OllamaEmbedder:
    def __init__(self, model=None, dim=None):
        self.model, self.dim = model or config.OLLAMA_EMBED_MODEL, dim or config.EMBED_DIM

    def embed(self, texts, kind="document"):
        # nomic-embed-text was trained with task prefixes
        prefix = {"document": "search_document: ", "query": "search_query: "}[kind] if "nomic" in self.model else ""
        out = []
        for i in range(0, len(texts), 16):
            body = {"model": self.model, "input": [prefix + t for t in texts[i:i + 16]]}
            data = _post(f"{config.OLLAMA_URL}/api/embed", json=body,
                         hint=f"Is Ollama running? Try `ollama serve` and `ollama pull {self.model}`.")
            out.extend(data["embeddings"])
        return _check_dim(out, self.dim, f"ollama:{self.model}")


class OpenAIEmbedder:
    def __init__(self, model=None, dim=None):
        self.model, self.dim = model or config.OPENAI_EMBED_MODEL, dim or config.EMBED_DIM

    def embed(self, texts, kind="document"):
        if not config.OPENAI_API_KEY:
            raise RagError("OPENAI_API_KEY is not set.")
        out = []
        for i in range(0, len(texts), 64):
            body = {"model": self.model, "input": texts[i:i + 64], "dimensions": self.dim}
            data = _post(f"{config.OPENAI_BASE_URL}/embeddings", json=body,
                         headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"})
            out.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
        return _check_dim(out, self.dim, f"openai:{self.model}")


class HashEmbedder:
    """Deterministic feature-hashing bag-of-words (unigrams + bigrams).
    Offline fallback for tests/demos: captures lexical overlap only, NOT semantics."""

    def __init__(self, dim=None):
        self.dim = dim or config.EMBED_DIM

    def _vec(self, text):
        toks = re.findall(r"[a-z0-9]+", text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        v = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts, kind="document"):
        return [self._vec(t) for t in texts]


def _check_dim(vectors, dim, who):
    if vectors and len(vectors[0]) != dim:
        raise RagError(f"{who} returned {len(vectors[0])}-dim vectors but EMBED_DIM={dim}. "
                       "Set EMBED_DIM to match (and re-ingest), e.g. 768 for nomic-embed-text.")
    return vectors


def get_embedder():
    p = config.EMBED_PROVIDER
    if p == "ollama":
        return OllamaEmbedder()
    if p == "openai":
        return OpenAIEmbedder()
    if p == "hash":
        return HashEmbedder()
    raise RagError(f"Unknown EMBED_PROVIDER '{p}' (use ollama | openai | hash).")


# ------------------------------------------------------------------------ LLMs
class OllamaLLM:
    def chat(self, system: str, user: str) -> str:
        body = {"model": config.OLLAMA_LLM_MODEL, "stream": False, "options": {"temperature": 0.1},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        data = _post(f"{config.OLLAMA_URL}/api/chat", json=body,
                     hint=f"Is Ollama running? Try `ollama serve` and `ollama pull {config.OLLAMA_LLM_MODEL}`.")
        return data["message"]["content"].strip()


class OpenAILLM:
    def chat(self, system: str, user: str) -> str:
        if not config.OPENAI_API_KEY:
            raise RagError("OPENAI_API_KEY is not set.")
        body = {"model": config.OPENAI_LLM_MODEL, "temperature": 0.1,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        data = _post(f"{config.OPENAI_BASE_URL}/chat/completions", json=body,
                     headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"})
        return data["choices"][0]["message"]["content"].strip()


class AnthropicLLM:
    def chat(self, system: str, user: str) -> str:
        if not config.ANTHROPIC_API_KEY:
            raise RagError("ANTHROPIC_API_KEY is not set.")
        body = {"model": config.ANTHROPIC_MODEL, "max_tokens": 1024, "temperature": 0.1, "system": system,
                "messages": [{"role": "user", "content": user}]}
        data = _post("https://api.anthropic.com/v1/messages", json=body,
                     headers={"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()


def get_llm():
    """Returns an object with .chat(system, user), or None for provider 'none' (extractive mode)."""
    p = config.LLM_PROVIDER
    if p == "ollama":
        return OllamaLLM()
    if p == "openai":
        return OpenAILLM()
    if p == "anthropic":
        return AnthropicLLM()
    if p == "none":
        return None
    raise RagError(f"Unknown LLM_PROVIDER '{p}' (use ollama | openai | anthropic | none).")
