"""TOML configuration loader for Munin LLM Distiller and Decision nodes.

Resolution order:
1. Explicit `--config <path>`
2. `<canonical_repo>/config.toml`
3. `~/.config/munin/config.toml`

API keys are NEVER required in plaintext inside `config.toml`: prefer `api_key_file`
(e.g. `~/.config/munin/decision.key`) or `api_key_env` (e.g. `OPENAI_API_KEY`).
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

EndpointAPI = Literal["openai-completions", "systemone"]


@dataclass(frozen=True, slots=True)
class LLMEndpointConfig:
    """Endpoint settings for `[distiller]`, `[decision]`, or `[writer]`."""

    enabled: bool = False
    api: EndpointAPI = "openai-completions"
    base_url: str = ""
    model: str = ""
    api_key_env: str | None = None
    api_key_file: str | None = None
    timeout_seconds: float = 90.0
    temperature: float = 0.0
    max_chunk_chars: int = 64000
    max_tokens: int = 8192
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0

    def __post_init__(self) -> None:
        if self.enabled:
            if not self.base_url.strip():
                raise ValueError("Enabled LLM endpoint requires non-empty base_url")
            if not self.model.strip():
                raise ValueError("Enabled LLM endpoint requires non-empty model")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.max_chunk_chars < 512:
            raise ValueError("max_chunk_chars must be >= 512")
        if not (0 <= self.max_retries <= 5):
            raise ValueError("max_retries must be between 0 and 5")
        if self.retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be >= 0")

    def resolve_api_key(self) -> str | None:
        """Resolve bearer token from `api_key_env` or `api_key_file` without logging it."""
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "").strip()
            if val:
                return val
        if self.api_key_file:
            key_path = Path(self.api_key_file).expanduser()
            if key_path.is_file():
                val = key_path.read_text(encoding="utf-8").strip()
                if val:
                    return val
        return None


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Optional local/OpenAI-compatible `/v1/embeddings` settings (OFF by default)."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:11435/v1"
    model: str = "mlx-community/embeddinggemma-2-bf16"
    dimensions: int = 512
    query_prefix: str = "task: search result | query: "
    doc_prefix: str = "title: none | text: "
    api_key_env: str | None = None
    api_key_file: str | None = None
    allow_remote: bool = False
    query_timeout_seconds: float = 1.5
    index_timeout_seconds: float = 30.0
    batch_size: int = 32
    max_chunk_chars: int = 2400
    min_similarity: float = 0.71

    def __post_init__(self) -> None:
        if self.enabled:
            if not self.base_url.strip():
                raise ValueError("Enabled embedding config requires non-empty base_url")
            if not self.model.strip():
                raise ValueError("Enabled embedding config requires non-empty model")
        if not (64 <= self.dimensions <= 4096):
            raise ValueError("embedding dimensions must be between 64 and 4096")
        if self.query_timeout_seconds <= 0 or self.index_timeout_seconds <= 0:
            raise ValueError("embedding timeouts must be > 0")
        if self.batch_size < 1:
            raise ValueError("embedding batch_size must be >= 1")
        if self.max_chunk_chars < 256:
            raise ValueError("embedding max_chunk_chars must be >= 256")

    def resolve_api_key(self) -> str | None:
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "").strip()
            if val:
                return val
        if self.api_key_file:
            key_path = Path(self.api_key_file).expanduser()
            if key_path.is_file():
                val = key_path.read_text(encoding="utf-8").strip()
                if val:
                    return val
        return None

    def profile_hash(self) -> str:
        """Deterministic hash of every setting that affects stored vector semantics."""
        payload = (
            f"{self.model}|{self.dimensions}|{self.doc_prefix}|{self.max_chunk_chars}"
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class RecallConfig:
    """Configurable recall token and per-hit snippet budgets (no hardcoded magic truncation)."""

    default_max_tokens: int = 8000
    max_snippet_chars: int = 8000

    def __post_init__(self) -> None:
        if self.default_max_tokens < 64:
            raise ValueError("recall default_max_tokens must be >= 64")
        if self.max_snippet_chars < 256:
            raise ValueError("recall max_snippet_chars must be >= 256")


@dataclass(frozen=True, slots=True)
class MuninConfig:
    """Top-level Munin runtime configuration loaded from `config.toml`."""

    distiller: LLMEndpointConfig = LLMEndpointConfig()
    decision: LLMEndpointConfig = LLMEndpointConfig()
    writer: LLMEndpointConfig = LLMEndpointConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    recall: RecallConfig = RecallConfig()

    def effective_writer(self) -> LLMEndpointConfig:
        """Return explicit `[writer]` if enabled, else fall back to `[distiller]`."""
        return self.writer if self.writer.enabled else self.distiller


DEFAULT_CONFIG = MuninConfig()


def _parse_recall(raw: object) -> RecallConfig:
    if raw is None:
        return RecallConfig()
    if not isinstance(raw, dict):
        raise TypeError("Recall config section must be a TOML table")
    return RecallConfig(
        default_max_tokens=int(raw.get("default_max_tokens", 8000)),
        max_snippet_chars=int(raw.get("max_snippet_chars", 8000)),
    )


def _parse_embedding(raw: object) -> EmbeddingConfig:
    if raw is None:
        return EmbeddingConfig()
    if not isinstance(raw, dict):
        raise TypeError("Embedding config section must be a TOML table")
    return EmbeddingConfig(
        enabled=bool(raw.get("enabled", False)),
        base_url=str(raw.get("base_url", "http://127.0.0.1:11435/v1")).strip().rstrip("/"),
        model=str(raw.get("model", "mlx-community/embeddinggemma-2-bf16")).strip(),
        dimensions=int(raw.get("dimensions", 512)),
        query_prefix=str(raw.get("query_prefix", "task: search result | query: ")),
        doc_prefix=str(raw.get("doc_prefix", "title: none | text: ")),
        api_key_env=str(raw["api_key_env"]).strip() if raw.get("api_key_env") else None,
        api_key_file=str(raw["api_key_file"]).strip() if raw.get("api_key_file") else None,
        allow_remote=bool(raw.get("allow_remote", False)),
        query_timeout_seconds=float(raw.get("query_timeout_seconds", 1.5)),
        index_timeout_seconds=float(raw.get("index_timeout_seconds", 30.0)),
        batch_size=int(raw.get("batch_size", 32)),
        max_chunk_chars=int(raw.get("max_chunk_chars", 2400)),
        min_similarity=float(raw.get("min_similarity", 0.71)),
    )


def _parse_endpoint(raw: object, *, default_max_tokens: int) -> LLMEndpointConfig:
    if raw is None:
        return LLMEndpointConfig(max_tokens=default_max_tokens)
    if not isinstance(raw, dict):
        raise TypeError("Endpoint config section must be a TOML table")
    api_str = str(raw.get("api", "openai-completions")).strip().lower()
    if api_str not in ("openai-completions", "systemone"):
        raise ValueError(f"Unsupported endpoint api: {api_str!r}")
    return LLMEndpointConfig(
        enabled=bool(raw.get("enabled", False)),
        api=cast(EndpointAPI, api_str),
        base_url=str(raw.get("base_url", "")).strip().rstrip("/"),
        model=str(raw.get("model", "")).strip(),
        api_key_env=str(raw["api_key_env"]).strip() if raw.get("api_key_env") else None,
        api_key_file=str(raw["api_key_file"]).strip() if raw.get("api_key_file") else None,
        timeout_seconds=float(raw.get("timeout_seconds", 90.0)),
        temperature=float(raw.get("temperature", 0.0)),
        max_chunk_chars=int(raw.get("max_chunk_chars", 64000)),
        max_tokens=int(raw.get("max_tokens", default_max_tokens)),
        max_retries=int(raw.get("max_retries", 2)),
        retry_backoff_seconds=float(raw.get("retry_backoff_seconds", 2.0)),
    )


def load_config(
    *,
    config_path: Path | None = None,
    canonical_repo_root: Path | None = None,
) -> MuninConfig:
    """Load `MuninConfig` from TOML if present, otherwise return `DEFAULT_CONFIG`."""
    candidates: list[Path] = []
    if config_path is not None:
        resolved = config_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Munin config file not found: {resolved}")
        candidates.append(resolved)
    else:
        if canonical_repo_root is not None:
            candidates.append(canonical_repo_root.resolve() / "config.toml")
        candidates.append(Path.home() / ".config" / "munin" / "config.toml")

    for path in candidates:
        if path.is_file():
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            return MuninConfig(
                distiller=_parse_endpoint(data.get("distiller"), default_max_tokens=8192),
                decision=_parse_endpoint(data.get("decision"), default_max_tokens=64),
                writer=_parse_endpoint(data.get("writer"), default_max_tokens=512),
                embedding=_parse_embedding(data.get("embedding")),
                recall=_parse_recall(data.get("recall")),
            )
    return DEFAULT_CONFIG
