"""Canonical Topic Registry (`manifests/topics.json`) for Topic-First OKF v0.3 clustering.

Prevents LLM topic explosion by:
1. Enforcing coarse-grained 1-2 word kebab-case topic slugs (fine detail stays in `component`).
2. Feeding existing canonical topics into the Phase 1 Distiller prompt ("reuse first, create only if new").
3. Recording sleep-time alias merges (`alias -> canonical`) so synonyms auto-normalize across runs.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from munin.security import pre_redact

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
RESERVED_TOPIC_SLUGS: frozenset[str] = frozenset({"index"})


def normalize_topic_slug(raw: str, *, fallback: str = "general") -> str:
    """Normalize a raw topic string into a coarse kebab-case slug (<= 3 segments, <= 40 chars)."""
    safe_fallback = fallback if fallback not in RESERVED_TOPIC_SLUGS else "general"
    cleaned = pre_redact(raw).strip().lower()
    parts = [p for p in _SLUG_CLEAN_RE.split(cleaned) if p]
    if not parts:
        return safe_fallback
    slug = "-".join(parts[:3])[:40].strip("-")
    if not slug or slug in RESERVED_TOPIC_SLUGS:
        return safe_fallback
    return slug


def default_topic_from_repo_scope(repo_scope: str) -> str:
    """Deterministic fallback topic for non-LLM extraction: last path segment of repo_scope."""
    tail = repo_scope.rstrip("/").rsplit("/", 1)[-1]
    return normalize_topic_slug(tail, fallback="general")


def _atomic_write_json(target: Path, payload: dict[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(slots=True)
class TopicRegistry:
    """Self-maintained canonical topic table stored at `<canonical_repo>/manifests/topics.json`."""

    topics: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)

    def resolve(self, raw_topic: str) -> str:
        """Normalize and follow alias chains (with cycle protection) to canonical topic slug."""
        slug = normalize_topic_slug(raw_topic)
        visited: set[str] = set()
        while slug in self.aliases and slug not in visited:
            visited.add(slug)
            slug = normalize_topic_slug(self.aliases[slug])
        return slug

    def register(self, raw_topic: str, description: str = "") -> str:
        """Ensure canonical topic exists in `topics`, returning its resolved slug."""
        canonical = self.resolve(raw_topic)
        clean_desc = pre_redact(description).strip()[:140]
        if canonical not in self.topics or (clean_desc and not self.topics[canonical]):
            self.topics[canonical] = clean_desc or f"Knowledge page for {canonical}"
        return canonical

    def add_alias(self, alias_topic: str, canonical_topic: str) -> str:
        """Map `alias_topic -> canonical_topic` and remove alias from top-level `topics`."""
        target = self.resolve(canonical_topic)
        src = normalize_topic_slug(alias_topic)
        if src == target:
            return target
        self.register(target)
        self.aliases[src] = target
        self.topics.pop(src, None)
        # Re-point any existing aliases pointing to src
        for k, v in list(self.aliases.items()):
            if v == src:
                self.aliases[k] = target
        return target

    def render_prompt_catalog(self, *, max_topics: int = 60) -> str:
        """Render a compact catalog of existing canonical topics for the Phase 1 Distiller prompt."""
        if not self.topics:
            return "(No existing canonical topics yet — create concise 1-2 word coarse slugs like 'tern', 'omp', 'munin', 'github-cli'.)"
        lines: list[str] = []
        for slug in sorted(self.topics.keys())[:max_topics]:
            desc = self.topics[slug]
            lines.append(f"- {slug}: {desc}" if desc else f"- {slug}")
        return "\n".join(lines)

    def save(self, canonical_repo_root: Path) -> Path:
        path = canonical_repo_root.resolve() / "manifests" / "topics.json"
        _atomic_write_json(
            path,
            {
                "schema_version": "munin_topics/v1",
                "topics": dict(sorted(self.topics.items())),
                "aliases": dict(sorted(self.aliases.items())),
            },
        )
        return path


def load_topic_registry(canonical_repo_root: Path) -> TopicRegistry:
    """Load `<canonical_repo>/manifests/topics.json` if present, else return an empty registry."""
    path = canonical_repo_root.resolve() / "manifests" / "topics.json"
    if not path.is_file():
        return TopicRegistry()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return TopicRegistry()
        topics_raw = raw.get("topics", {})
        aliases_raw = raw.get("aliases", {})
        topics = (
            {normalize_topic_slug(str(k)): str(v) for k, v in topics_raw.items()}
            if isinstance(topics_raw, dict)
            else {}
        )
        aliases = (
            {
                normalize_topic_slug(str(k)): normalize_topic_slug(str(v))
                for k, v in aliases_raw.items()
            }
            if isinstance(aliases_raw, dict)
            else {}
        )
    except (OSError, json.JSONDecodeError):
        return TopicRegistry()
    else:
        return TopicRegistry(topics=topics, aliases=aliases)
