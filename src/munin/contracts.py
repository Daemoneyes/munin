"""Typed contracts and protocol interfaces for Munin (Verifier-First MVP-0)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol

Origin = Literal[
    "user_direct",
    "assistant",
    "tool_local",
    "external_untrusted",
    "munin_echo",
]
Trust = Literal["high", "medium", "low", "none"]
ClaimStatus = Literal["active", "deprecated", "contested", "revoked"]
MatchTier = Literal["exact_symbol", "strict_and", "relaxed_or", "semantic_only"]
InspectAvailability = Literal["available", "truncated", "unavailable"]
PromotionAction = Literal["APPEND", "SKIP", "SUPERSEDE", "PROCEDURE", "SKILL", "INJECT"]

ORIGIN_DEFAULT_TRUST: Mapping[Origin, Trust] = MappingProxyType(
    {
        "user_direct": "high",
        "assistant": "medium",
        "tool_local": "medium",
        "external_untrusted": "low",
        "munin_echo": "none",
    }
)

TRUST_RANK: Mapping[Trust, int] = MappingProxyType(
    {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
    }
)

LOW_TRUST_FORBIDDEN_ACTIONS: frozenset[PromotionAction] = frozenset(
    {"SUPERSEDE", "PROCEDURE", "SKILL", "INJECT"}
)


def compute_event_id(source_namespace: str, session_id: str, native_event_id: str) -> str:
    """Compute collision-free immutable event_id independent of line numbers."""
    canonical = json.dumps(
        [source_namespace, session_id, native_event_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def min_trust(*levels: Trust) -> Trust:
    """Return the lowest trust level among all contributing sources."""
    if not levels:
        return "none"
    return min(levels, key=lambda lvl: TRUST_RANK[lvl])


def validate_promotion_policy(action: PromotionAction, source_trusts: tuple[Trust, ...]) -> bool:
    """Deterministic trust-isolation policy: low/none trust cannot trigger privileged actions."""
    effective = min_trust(*source_trusts)
    if effective == "none":
        return False
    return not (effective == "low" and action in LOW_TRUST_FORBIDDEN_ACTIONS)


@dataclass(frozen=True)
class RawEvent:
    event_id: str
    session_id: str
    user_turn_id: str
    seq_no: int
    machine_id: str
    repo_scope: str
    origin: Origin
    trust: Trust
    event_ts: str
    observed_at: str
    role: str
    text: str
    raw_ref: str
    git_head_sha: str | None = None
    branch: str | None = None
    worktree_path: str | None = None
    touched_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        max_allowed = ORIGIN_DEFAULT_TRUST[self.origin]
        if TRUST_RANK[self.trust] > TRUST_RANK[max_allowed]:
            raise ValueError(
                f"trust {self.trust!r} exceeds maximum allowed {max_allowed!r} for origin {self.origin!r}"
            )


@dataclass(frozen=True)
class ClaimSourceLink:
    claim_id: str
    event_id: str
    relation: Literal["supports", "superseded_by", "derived_from"]
    claim_status: ClaimStatus = "active"
    superseded_by: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class SessionSummary:
    """Scoped coarse session summary keyed by (session_id, repo_scope)."""

    session_id: str
    repo_scope: str
    started_at: str
    ended_at: str
    num_events: int
    summary: str
    source_event_ids: tuple[str, ...] = ()
    source_hash: str = ""


@dataclass(frozen=True)
class SessionLead:
    """Coarse session-level lead returned alongside event hits in RecallResponse."""

    session_id: str
    repo_scope: str
    started_at: str
    ended_at: str
    num_events: int
    summary: str
    rank: int = 0


@dataclass(frozen=True)
class RecallRequest:
    queries: tuple[str, ...]
    repo_scope: str | None = None
    session_id: str | None = None
    current_session_id: str | None = None
    worktree_root: Path | None = None
    time_from: str | None = None
    time_to: str | None = None
    exclude_sessions: tuple[str, ...] = ()
    cursor: str | None = None
    max_tokens: int = 8000
    max_snippet_chars: int | None = None
    include_superseded: bool = False


@dataclass(frozen=True)
class RecallHit:
    event_id: str
    session_id: str
    user_turn_id: str
    event_ts: str
    status: ClaimStatus
    origin: Origin
    trust: Trust
    snippet: str
    raw_ref: str
    superseded_by: str | None = None
    supersede_reason: str | None = None
    stale_code_warning: str | None = None
    git_head_sha: str | None = None
    branch: str | None = None
    worktree_path: str | None = None
    rank: int = 0
    match_tier: MatchTier = "relaxed_or"
    query_term_coverage: float = 0.0


@dataclass(frozen=True)
class RecallResponse:
    untrusted_data_banner: str
    hits: tuple[RecallHit, ...]
    session_leads: tuple[SessionLead, ...] = ()
    has_more: bool = False
    next_cursor: str | None = None
    empty_reason: str | None = None
    approx_tokens: int = 0
    stale_check_status: Literal["checked", "unavailable"] = "unavailable"


@dataclass(frozen=True)
class InspectResponse:
    event_id: str
    text_availability: InspectAvailability
    thinking_availability: InspectAvailability
    text: str
    thinking: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RebuildReport:
    restored_events: int
    duplicate_extractions: int
    quarantined_chunks: tuple[str, ...] = ()


class MuninRuntimeProtocol(Protocol):
    """Protocol implemented by MVP-1/2 business code and locked by Layer 1 verifiers."""

    def sanitize_fts_query(self, raw_query: str) -> str: ...
    def normalize_search_text(self, text: str) -> str: ...
    def pre_redact(self, text: str) -> str: ...
    def ingest_event(self, event: RawEvent) -> None: ...
    def link_claim_source(self, link: ClaimSourceLink) -> None: ...
    def recall(self, req: RecallRequest) -> RecallResponse: ...
    def inspect_raw(
        self,
        event_id: str,
        *,
        allowed_repo_scope: str,
        window_user_turns: int = 1,
        max_tokens: int = 2000,
        include_thinking: bool = False,
    ) -> InspectResponse: ...
    def forget_source(self, target_id: str) -> None: ...
    def rebuild_from_repo(self, repo_root: Path) -> RebuildReport: ...
    def close(self) -> None: ...


class UnimplementedMuninRuntime:
    """MVP-0 placeholder raising NotImplementedError until MVP-1/2 implements each contract."""

    def sanitize_fts_query(self, raw_query: str) -> str:
        raise NotImplementedError(f"MVP-1: FTS5 query sanitizer ({raw_query!r})")

    def normalize_search_text(self, text: str) -> str:
        raise NotImplementedError(f"MVP-1: search_text normalizer ({len(text)} chars)")

    def pre_redact(self, text: str) -> str:
        raise NotImplementedError(f"MVP-1: pre-egress redactor ({len(text)} chars)")

    def ingest_event(self, event: RawEvent) -> None:
        raise NotImplementedError(f"MVP-1: OMP event ingestion ({event.event_id})")

    def link_claim_source(self, link: ClaimSourceLink) -> None:
        raise NotImplementedError(f"MVP-1: claim_sources link ({link.claim_id})")

    def recall(self, req: RecallRequest) -> RecallResponse:
        raise NotImplementedError(f"MVP-1: dual-bucket recall ({req.queries!r})")

    def inspect_raw(
        self,
        event_id: str,
        *,
        allowed_repo_scope: str,
        window_user_turns: int = 1,
        max_tokens: int = 2000,
        include_thinking: bool = False,
    ) -> InspectResponse:
        raise NotImplementedError(
            f"MVP-1: inspect_raw ({event_id}, scope={allowed_repo_scope}, "
            f"window={window_user_turns}, max_tokens={max_tokens}, thinking={include_thinking})"
        )

    def forget_source(self, target_id: str) -> None:
        raise NotImplementedError(f"MVP-1: cascade tombstone revocation ({target_id})")

    def rebuild_from_repo(self, repo_root: Path) -> RebuildReport:
        raise NotImplementedError(f"MVP-1: deterministic repo rebuild ({repo_root})")

    def close(self) -> None:
        return None
