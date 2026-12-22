"""Harness-agnostic extraction and consolidation policy for Munin.

Safety invariants (trust isolation, tombstone non-resurrection, secret redaction, exact-duplicate
non-self-supersede) are ALWAYS enforced in core and CANNOT be relaxed by policy.
Policy controls signal-to-noise extraction and repo/topic governance decisions across any JSONL
agentic harness (OMP, Claude Code, Codex, Cursor, OpenCode, etc.).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from munin.contracts import ORIGIN_DEFAULT_TRUST, Origin

# Origins that are strictly forbidden from ever entering OKF extraction, regardless of config.
FORBIDDEN_EXTRACTABLE_ORIGINS: frozenset[Origin] = frozenset({"munin_echo"})

TopicAction = Literal["IGNORE", "ALLOW"]


@dataclass(frozen=True, slots=True)
class TopicDecisionRule:
    """User/repo-configured governance decision for matching topics/components."""

    name: str
    pattern: str
    action: TopicAction = "IGNORE"
    repo_scope: str | None = None

    def matches(self, *, text: str, repo_scope: str, component: str) -> bool:
        if self.repo_scope is not None and self.repo_scope != repo_scope:
            return False
        return bool(
            re.search(self.pattern, text, re.IGNORECASE)
            or re.search(self.pattern, component, re.IGNORECASE)
        )


@dataclass(frozen=True, slots=True)
class MuninPolicy:
    """Configurable, harness-agnostic policy loaded from `<canonical_repo>/munin.policy.json`."""

    # By default, only user_direct and assistant turns promote into OKF claims.
    # tool_local stays in Layer 1 (recall / inspect_raw) as raw observational evidence unless opted in.
    extractable_origins: tuple[Origin, ...] = ("user_direct", "assistant")
    drop_pure_questions: bool = True
    noise_patterns: tuple[str, ...] = ()
    topic_decisions: tuple[TopicDecisionRule, ...] = ()

    def __post_init__(self) -> None:
        for origin in self.extractable_origins:
            if origin not in ORIGIN_DEFAULT_TRUST:
                raise ValueError(f"Unknown origin in extractable_origins: {origin!r}")
            if origin in FORBIDDEN_EXTRACTABLE_ORIGINS:
                raise ValueError(f"Origin {origin!r} cannot be enabled for OKF extraction")
        for pat in self.noise_patterns:
            re.compile(pat)
        for rule in self.topic_decisions:
            re.compile(rule.pattern)

    def matches_noise(self, text: str) -> bool:
        return any(re.search(pat, text, re.IGNORECASE) for pat in self.noise_patterns)

    def match_topic_decision(
        self, *, text: str, repo_scope: str, component: str
    ) -> TopicDecisionRule | None:
        for rule in self.topic_decisions:
            if rule.matches(text=text, repo_scope=repo_scope, component=component):
                return rule
        return None


DEFAULT_POLICY = MuninPolicy()


def load_policy(canonical_repo_root: Path) -> MuninPolicy:
    """Load `<canonical_repo>/munin.policy.json` if present, else return DEFAULT_POLICY."""
    policy_path = canonical_repo_root.resolve() / "munin.policy.json"
    if not policy_path.is_file():
        return DEFAULT_POLICY

    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("munin.policy.json must be a JSON object")

    origins_raw = raw.get("extractable_origins", list(DEFAULT_POLICY.extractable_origins))
    if not isinstance(origins_raw, list) or not all(isinstance(x, str) for x in origins_raw):
        raise ValueError("extractable_origins must be a list of origin strings")
    origins = tuple(cast(Origin, x) for x in origins_raw)

    drop_q = bool(raw.get("drop_pure_questions", DEFAULT_POLICY.drop_pure_questions))

    noise_raw = raw.get("noise_patterns", [])
    if not isinstance(noise_raw, list) or not all(isinstance(x, str) for x in noise_raw):
        raise ValueError("noise_patterns must be a list of regex strings")
    noise_patterns = tuple(noise_raw)

    rules_raw = raw.get("topic_decisions", [])
    if not isinstance(rules_raw, list):
        raise TypeError("topic_decisions must be a list of decision objects")
    rules: list[TopicDecisionRule] = []
    for item in rules_raw:
        if not isinstance(item, dict):
            raise TypeError("Each topic_decisions entry must be an object")
        action_str = str(item.get("action", "IGNORE"))
        if action_str not in ("IGNORE", "ALLOW"):
            raise ValueError(f"Unsupported topic decision action: {action_str!r}")
        rules.append(
            TopicDecisionRule(
                name=str(item["name"]),
                pattern=str(item["pattern"]),
                action=cast(TopicAction, action_str),
                repo_scope=str(item["repo_scope"]) if item.get("repo_scope") is not None else None,
            )
        )

    return MuninPolicy(
        extractable_origins=origins,
        drop_pure_questions=drop_q,
        noise_patterns=noise_patterns,
        topic_decisions=tuple(rules),
    )
