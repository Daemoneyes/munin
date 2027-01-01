"""MVP-2 Subsystem B (Phase 1): Idempotent Per-Session Structured Claim Extractor.

Hardened invariants:
- Writes `inbox/<session_key>.jsonl` and `manifests/extractor_manifest.jsonl` BEFORE advancing
  `extractor_cursors.json` (keyed by resolved canonical repo path).
- Re-runs on unchanged sessions are 100% no-op ONLY if the inbox file exists and matches its SHA-256.
- Revoked/tombstoned sessions with zero live raw_events have their stale inbox files pruned.
- 100% deterministic verbatim quote verification (`evidence_quote` is an exact substring of the
  pre-redacted event text, and `evidence_span_hash == sha256(evidence_quote)`).
- Every extracted field (including precondition fields) is passed through `pre_redact` BEFORE
  any regex or persistence, preventing token/secret leakage.
- Sentence-level splitting ensures long messages with a trailing override/correction classify and
  quote the exact matching span rather than truncating to a generic first line.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from munin.config import LLMEndpointConfig, MuninConfig, load_config
from munin.contracts import (
    ORIGIN_DEFAULT_TRUST,
    TRUST_RANK,
    Origin,
    RawEvent,
    SessionSummary,
    Trust,
)
from munin.llm_client import LLMClientError, chat_json
from munin.policy import DEFAULT_POLICY, MuninPolicy, load_policy
from munin.security import UNTRUSTED_DATA_BANNER, pre_redact, sanitize_path_component
from munin.store import SqliteMuninRuntime
from munin.topics import (
    TopicRegistry,
    default_topic_from_repo_scope,
    load_topic_registry,
    normalize_topic_slug,
)

_DISTILLER_SYSTEM_PROMPT = (
    "You are Munin Phase 1 Memory Distiller for coding agent sessions.\n"
    "Extract durable, cross-session engineering knowledge from the redacted [event_id | origin | ts] transcript.\n"
    "MUST CAPTURE (when explicitly confirmed in the transcript):\n"
    "1. Architecture & system boundaries (where processes/UIs/SSH/proxies actually execute).\n"
    "2. Configuration & data sources (exact config files, paths, endpoints, limits, env vars).\n"
    "3. Confirmed root causes, resolved bug fixes, and explicit overrides of prior hypotheses.\n"
    "4. Reusable diagnostic commands, verification steps, or workflow procedures (including confirmed rate-limit, timeout, or retry troubleshooting runbooks with concrete root causes or mitigations).\n"
    "STRICTLY DISCARD:\n"
    "- Step-by-step investigation narration ('let me check...', '先查一下...', '追一下进程链...').\n"
    "- One-off transient tool, network, or environment failures/refusals ('connection refused', 'HTTP 502/503/504', 'rate limited', 'timed out', 'tool failed', 'unable to access/connect') that lack a confirmed root cause, permanent constraint, or reusable troubleshooting runbook.\n"
    "- Unanswered questions, greetings, image attachment placeholders, transient status.\n"
    "OUTPUT CONTRACT (STRICT):\n"
    '- Return ONLY a valid JSON object: {"session_summary": "<concise 2-3 sentence English summary of goals, decisions, and outcomes, <= 360 chars>", "claims": [...]}.\n'
    "- `claims` MUST be a JSON array (or [] if nothing is worth remembering).\n"
    "- `summary`: Clear, concise, self-contained ENGLISH statement (<= 220 chars), preserving exact file paths, IPs, commands, negation, "
    "and explicit subject/owner (which service, component, repo, or person performed or owns the fact — never emit subjectless statements). "
    "Resolve relative dates ('yesterday', 'last Friday', 'two weeks ago', '昨天', '上周') into absolute ISO dates (YYYY-MM-DD) using the entry's `ts`.\n"
    "- `evidence_quote`: BYTE-FOR-BYTE contiguous substring copied directly from the referenced event's text (16..200 chars, original language).\n"
    "  CRITICAL: NEVER paraphrase, NEVER strip markdown (**bold**, `code`), NEVER alter punctuation/quotes/spaces. Prefer a clean contiguous phrase.\n"
    "- `topic`: Coarse 1-2 word lowercase kebab-case subject slug (e.g. 'tern', 'omp', 'munin', 'github-cli', 'api-gateway'). "
    "MUST reuse an existing topic from the Canonical Topics catalog below if it fits; only create a new coarse slug when none fits. "
    "Do NOT blindly copy the session cwd if the discussion is about another project/tool.\n"
    '- Required keys: "source_event_id", "topic", "claim_kind" (fact|decision|procedure|override), "summary", "evidence_quote", "env_or_branch", "path_or_component".'
)


def compute_evidence_span_hash(quote: str) -> str:
    """Deterministic SHA-256 hash of a verbatim evidence span."""
    return f"sha256:{hashlib.sha256(quote.encode('utf-8')).hexdigest()[:24]}"

ClaimKind = Literal["fact", "procedure", "decision", "override"]
VALID_CLAIM_KINDS: frozenset[str] = frozenset({"fact", "procedure", "decision", "override"})

_GENERIC_PRECONDITION_VALUES: frozenset[str] = frozenset(
    {"", "all", "any", "default", "everything", "general", "global", "none", "unknown", "*"}
)

UNSCOPED_ENV = "unscoped-env"
UNSCOPED_COMPONENT = "unscoped-component"

_OVERRIDE_RE = re.compile(
    r"\b("
    r"disproved|superseded|supersedes|replaced\s+by|no\s+longer|do\s+not\s+use|"
    r"switched\s+(?:from|to)|migrated\s+(?:from|to)|raised\s+.*?\bto\b|lowered\s+.*?\bto\b|"
    r"is\s+not\s+safe|not\s+safe\s+to|reverted|rolled\s+back"
    r")\b",
    re.IGNORECASE,
)
_PROCEDURE_RE = re.compile(
    r"(?:"
    r"\b(?:always|never|must|should)\s+(?:run|use|pass|execute|call|apply|set|enable|disable|curl|bash|sh)\b"
    r"|\b(?:run|execute)\s+`?[\w./-]+"
    r"|\b(?:workflow|playbook|runbook|steps\s+to|how\s+to)\b"
    r"|\bfix\s*:"
    r"|\|\s*(?:bash|sh)\b"
    r")",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decided|decision|chose|chosen|selected|confirmed|root\s+cause|conclusion|agreed|adopted)\b",
    re.IGNORECASE,
)
_ENV_HINT_RE = re.compile(
    r"\b([a-z0-9]+-(?:us|eu|ap)-[a-z]+-\d+|prod|production|staging|dev|canary|qa|uat)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?\u3002\uff01\uff1f])\s+)")
_URL_DOMAIN_TLD_RE = re.compile(
    r"(?:^https?://|://|^(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|dev|ai|gov|edu|co|app|xyz)(?:/|$))",
    re.IGNORECASE,
)


def _looks_like_url_or_domain(value: str) -> bool:
    """Return True if a candidate component string is a web URL or bare domain path."""
    cleaned = value.strip()
    if not cleaned:
        return False
    return bool(_URL_DOMAIN_TLD_RE.search(cleaned))


def _atomic_write_text(target: Path, content: str) -> None:
    """Write text atomically using O_CREAT|O_EXCL temp file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class ClaimPrecondition:
    """Explicit applicability precondition required on every extracted claim."""

    repo_scope: str
    env_or_branch: str
    path_or_component: str

    def __post_init__(self) -> None:
        for field_name in ("repo_scope", "env_or_branch", "path_or_component"):
            val = getattr(self, field_name).strip()
            if not val or val.lower() in _GENERIC_PRECONDITION_VALUES:
                raise ValueError(
                    f"ClaimPrecondition.{field_name} must be specific, got {val!r}"
                )

    @property
    def is_specific_component(self) -> bool:
        return self.path_or_component != UNSCOPED_COMPONENT

    @property
    def is_specific_env(self) -> bool:
        return self.env_or_branch != UNSCOPED_ENV


@dataclass(frozen=True, slots=True)
class ExtractedFragment:
    """Deterministic per-event structured claim fragment emitted by Phase 1."""

    fragment_id: str
    session_id: str
    event_id: str
    event_ts_utc: str
    repo_scope: str
    origin: Origin
    trust: Trust
    claim_kind: ClaimKind
    summary: str
    evidence_quote: str
    evidence_span_hash: str
    precondition: ClaimPrecondition
    touched_files: tuple[str, ...]
    git_head_sha: str | None = None
    topic: str = "general"

    def __post_init__(self) -> None:
        if self.origin not in ORIGIN_DEFAULT_TRUST:
            raise ValueError(f"Invalid origin: {self.origin!r}")
        if self.trust not in TRUST_RANK:
            raise ValueError(f"Invalid trust: {self.trust!r}")
        max_trust = ORIGIN_DEFAULT_TRUST[self.origin]
        if TRUST_RANK[self.trust] > TRUST_RANK[max_trust]:
            raise ValueError(
                f"Trust {self.trust!r} exceeds origin {self.origin!r} ceiling {max_trust!r}"
            )
        if self.claim_kind not in VALID_CLAIM_KINDS:
            raise ValueError(f"Invalid claim_kind: {self.claim_kind!r}")
        expected_hash = compute_evidence_span_hash(self.evidence_quote)
        if self.evidence_span_hash != expected_hash:
            raise ValueError("evidence_span_hash does not match evidence_quote")


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """Summary of a Phase 1 extraction run."""

    sessions_processed: int
    sessions_skipped_unchanged: int
    sessions_pruned: int
    fragments_emitted: int
    manifest_entries_appended: int
    retry_count: int = 0
    sessions_failed: int = 0
    failure_records: tuple[str, ...] = ()


def _classify_claim_kind(text: str) -> ClaimKind:
    if _OVERRIDE_RE.search(text):
        return "override"
    if _PROCEDURE_RE.search(text):
        return "procedure"
    if _DECISION_RE.search(text):
        return "decision"
    return "fact"


def _derive_precondition(event: RawEvent, clean_text: str) -> ClaimPrecondition:
    """Derive redacted precondition strictly from pre-redacted text + event metadata."""
    safe_repo = pre_redact(event.repo_scope).strip() or "unscoped-repo"

    env_val = pre_redact(event.branch).strip() if event.branch else ""
    if not env_val or env_val.lower() in _GENERIC_PRECONDITION_VALUES:
        env_match = _ENV_HINT_RE.search(clean_text)
        env_val = pre_redact(env_match.group(1)).strip() if env_match else UNSCOPED_ENV

    comp_val = ""
    if event.touched_files:
        comp_val = pre_redact(event.touched_files[0]).strip()
    if not comp_val or comp_val.lower() in _GENERIC_PRECONDITION_VALUES or _looks_like_url_or_domain(comp_val):
        # Look for an explicit file path (never a web URL/domain like arxiv.org/abs/2612.22220).
        comp_val = UNSCOPED_COMPONENT
        for path_match in re.finditer(
            r"(?<![A-Za-z0-9_.:/-])([A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})\b",
            clean_text,
        ):
            cand = pre_redact(path_match.group(1)).strip()
            if cand and not _looks_like_url_or_domain(cand):
                comp_val = cand
                break

    return ClaimPrecondition(
        repo_scope=safe_repo,
        env_or_branch=env_val,
        path_or_component=comp_val,
    )


def _split_candidate_spans(clean_text: str) -> list[str]:
    """Split text into meaningful sentence/line spans so trailing overrides aren't lost."""
    raw_spans = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_text) if s.strip()]
    if not raw_spans:
        return []
    # Merge very short fragments (< 18 chars) or keep distinct informative spans.
    # Cap at 6 spans per event to keep extraction bounded and focused.
    selected: list[str] = []
    for sp in raw_spans:
        if len(sp) < 12:
            continue
        # Prioritize override/procedure/decision spans + first informative span.
        kind = _classify_claim_kind(sp)
        if kind in ("override", "procedure", "decision") or not selected:
            quote = sp[:240]
            if quote not in selected:
                selected.append(quote)
        if len(selected) >= 6:
            break
    if not selected:
        selected.append(raw_spans[0][:240])
    return selected


def verify_fragment_quote(fragment: ExtractedFragment, source_text: str) -> bool:
    """Deterministic quote-verification gate: quote MUST be a verbatim substring of redacted source."""
    if not fragment.evidence_quote:
        return False
    clean_source = pre_redact(source_text)
    if fragment.evidence_quote not in clean_source:
        return False
    return compute_evidence_span_hash(fragment.evidence_quote) == fragment.evidence_span_hash


_TRANSIENT_FAILURE_RE = re.compile(
    r"(?:"
    r"\b(?:(?:request|connection|read|command|tool|call)\s+timed?\s*out|timed?\s*out\s+(?:after|waiting)|timeout\s+(?:error|expired))\b"
    r"|\b(?:connection\s+(?:refused|reset|closed|timed\s*out)|econnrefused|econnreset|etimedout|epipe|broken\s+pipe)\b"
    r"|\b(?:returned|got|received|failed\s+with|error:?)\s+(?:http\s*)?(?:429|502|503|504)\b"
    r"|\b(?:rate[\s-]?limited|too\s+many\s+requests|bad\s+gateway|service\s+unavailable|gateway\s+timeout)\b"
    r"|\b(?:temporary\s+failure|transient\s+(?:error|failure|issue|outage)|network\s+(?:error|unreachable)|dns\s+(?:lookup|resolution)\s+failed)\b"
    r"|\b(?:tool\s+(?:failed|error|timed\s*out|unavailable)|command\s+not\s+found|permission\s+denied\s+temporarily|could\s+not\s+connect|unable\s+to\s+(?:connect|reach|access|fetch))\b"
    r"|\b(?:i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:access|connect|reach|run|execute|fetch|complete))\b"
    r")",
    re.IGNORECASE,
)

_RUNBOOK_PRESERVE_RE = re.compile(
    r"(?:"
    r"\b(?:runbook|playbook|workaround|mitigation|troubleshoot(?:ing)?|remediation|diagnosis|diagnostic|fix(?:ed)?\s+(?:by|via|with)|resolved\s+(?:by|via|with)|root\s+cause|confirmed\s+(?:cause|fix|mitigation|workaround|behavior))\b"
    r"|\b(?:backoff|exponential\s+backoff|jitter|circuit\s+breaker|retry\s+(?:policy|budget|limit|after|with|count|logic|strategy)|increase\s+(?:timeout|limit)|set\s+timeout|rate[\s-]?limit\s+(?:policy|config|quota|threshold|header|budget|runbook|triage))\b"
    r"|\b(?:always|never|must|should)\s+(?:retry|backoff|set|configure|increase|decrease|check|verify|use|pass|run|cap|limit)\b"
    r")",
    re.IGNORECASE,
)


def _is_transient_failure_noise(text: str, *, claim_kind: ClaimKind | None = None) -> bool:
    """Return True for one-off transient tool/env failures while preserving confirmed troubleshooting runbooks."""
    if not _TRANSIENT_FAILURE_RE.search(text):
        return False
    if claim_kind in ("procedure", "override"):
        return False
    return not (
        _RUNBOOK_PRESERVE_RE.search(text) or _PROCEDURE_RE.search(text) or _OVERRIDE_RE.search(text)
    )


def _is_pure_question(text: str) -> bool:
    stripped = text.strip()
    return stripped.endswith(("?", "\uff1f"))


def _chunk_events_for_distiller(
    events: Sequence[tuple[RawEvent, str]],
    max_chunk_chars: int,
) -> list[list[tuple[RawEvent, str]]]:
    chunks: list[list[tuple[RawEvent, str]]] = []
    current: list[tuple[RawEvent, str]] = []
    cur_len = 0
    for ev, clean_text in events:
        entry_len = len(clean_text) + 96
        if current and cur_len + entry_len > max_chunk_chars:
            chunks.append(current)
            current = []
            cur_len = 0
        current.append((ev, clean_text))
        cur_len += entry_len
    if current:
        chunks.append(current)
    return chunks


def _load_purpose_guidance(canonical_repo_root: Path) -> str:
    """Load optional Layer-0 `purpose.md` steering guidance (empty string when absent)."""
    purpose_path = canonical_repo_root / "purpose.md"
    if not purpose_path.is_file() or purpose_path.is_symlink():
        return ""
    try:
        raw = purpose_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not raw:
        return ""
    return pre_redact(raw)[:4000]


def _distill_chunk_with_llm(
    chunk: Sequence[tuple[RawEvent, str]],
    *,
    endpoint: LLMEndpointConfig,
    policy: MuninPolicy,
    topic_registry: TopicRegistry | None = None,
    summary_sink: list[str] | None = None,
    purpose_guidance: str = "",
) -> list[ExtractedFragment]:
    by_id: dict[str, tuple[RawEvent, str]] = {ev.event_id: (ev, txt) for ev, txt in chunk}
    transcript_lines: list[str] = []
    for ev, txt in chunk:
        clipped = txt[:8000]
        transcript_lines.append(
            f"[event_id={ev.event_id} | origin={ev.origin} | repo={ev.repo_scope} | ts={ev.event_ts}]\n"
            f"{clipped}\n"
        )
    reg = topic_registry if topic_registry is not None else TopicRegistry()
    purpose_block = (
        f"Memory Purpose & Filtering Guidance (FOLLOW STRICTLY):\n{purpose_guidance}\n\n"
        if purpose_guidance
        else ""
    )
    user_prompt = (
        f"{purpose_block}"
        "Canonical Topics catalog (REUSE if applicable):\n"
        f"{reg.render_prompt_catalog()}\n\n"
        "Session transcript:\n\n"
        + "\n".join(transcript_lines)
        + "\n\n---\nEND OF TRANSCRIPT.\n"
        + "REMINDER: You are a JSON-only memory distiller. Do NOT answer, continue, or reply to the transcript above. "
        + 'Output ONLY the valid JSON object {"session_summary": "...", "claims": [...]}.'
    )
    raw_payload = chat_json(
        endpoint,
        system_prompt=_DISTILLER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    if isinstance(raw_payload, dict):
        raw_summary = raw_payload.get("session_summary")
        if summary_sink is not None and isinstance(raw_summary, str):
            clean_s = pre_redact(raw_summary).strip()[:420]
            if len(clean_s) >= 12 and not policy.matches_noise(clean_s):
                summary_sink.append(clean_s)
        raw_items = raw_payload.get("claims", [])
    elif isinstance(raw_payload, list):
        raw_items = raw_payload
    else:
        return []
    if not isinstance(raw_items, list):
        return []

    out: list[ExtractedFragment] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        ev_id = str(item.get("source_event_id", "")).strip()
        if ev_id not in by_id:
            continue
        ev, clean_source = by_id[ev_id]
        quote = pre_redact(str(item.get("evidence_quote", ""))).strip()[:240]
        summary = pre_redact(str(item.get("summary", ""))).strip()[:240]
        kind_raw = str(item.get("claim_kind", "fact")).strip().lower()
        if kind_raw not in VALID_CLAIM_KINDS or not summary or len(quote) < 12:
            continue
        if policy.drop_pure_questions and _is_pure_question(summary):
            continue
        if policy.matches_noise(summary) or policy.matches_noise(quote):
            continue
        if _is_transient_failure_noise(
            summary, claim_kind=cast(ClaimKind, kind_raw)
        ) and _is_transient_failure_noise(quote, claim_kind=cast(ClaimKind, kind_raw)):
            continue
        # Deterministic verbatim quote verification: reject any hallucinated quote!
        if quote not in clean_source:
            continue

        fallback_pre = _derive_precondition(ev, clean_source)
        env_raw = pre_redact(str(item.get("env_or_branch", ""))).strip()
        comp_raw = pre_redact(str(item.get("path_or_component", ""))).strip()
        env_val = (
            env_raw
            if env_raw and env_raw.lower() not in _GENERIC_PRECONDITION_VALUES
            else fallback_pre.env_or_branch
        )
        comp_val = (
            comp_raw
            if (
                comp_raw
                and comp_raw.lower() not in _GENERIC_PRECONDITION_VALUES
                and not _looks_like_url_or_domain(comp_raw)
            )
            else fallback_pre.path_or_component
        )
        precond = ClaimPrecondition(
            repo_scope=fallback_pre.repo_scope,
            env_or_branch=env_val,
            path_or_component=comp_val,
        )
        span_hash = compute_evidence_span_hash(quote)
        dedup_key = (ev.event_id, span_hash)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        frag_id = (
            "frag_"
            + hashlib.sha256(f"{ev.event_id}|llm|{idx}|{span_hash}".encode()).hexdigest()[:24]
        )
        raw_topic = str(item.get("topic", "")).strip()
        resolved_topic = (
            reg.resolve(raw_topic)
            if raw_topic
            else reg.resolve(default_topic_from_repo_scope(precond.repo_scope))
        )
        frag = ExtractedFragment(
            fragment_id=frag_id,
            session_id=ev.session_id,
            event_id=ev.event_id,
            event_ts_utc=ev.event_ts,
            repo_scope=precond.repo_scope,
            origin=ev.origin,
            trust=ev.trust,
            claim_kind=cast(ClaimKind, kind_raw),
            summary=summary,
            evidence_quote=quote,
            evidence_span_hash=span_hash,
            precondition=precond,
            touched_files=tuple(pre_redact(p) for p in ev.touched_files),
            git_head_sha=ev.git_head_sha,
            topic=resolved_topic,
        )
        if verify_fragment_quote(frag, clean_source):
            out.append(frag)
    return out


def _build_deterministic_session_summary(
    events: Sequence[RawEvent],
    fragments: Sequence[ExtractedFragment],
) -> str:
    """Build a concise, redacted 2-3 sentence fallback summary when LLM summary is absent."""
    parts: list[str] = []
    seen: set[str] = set()
    for frag in fragments:
        s = pre_redact(frag.summary).strip()
        if s and s not in seen:
            seen.add(s)
            parts.append(s.rstrip(".") + ".")
        if len(parts) >= 3:
            break
    if not parts:
        for ev in events:
            clean = " ".join(pre_redact(ev.text).split())
            if len(clean) < 12:
                continue
            snippet = clean[:180].rstrip(".") + "."
            if snippet not in seen:
                seen.add(snippet)
                parts.append(snippet)
            if len(parts) >= 2:
                break
    return " ".join(parts)[:420].strip()


def build_scoped_session_summaries(
    events: Sequence[RawEvent],
    *,
    fragments: Sequence[ExtractedFragment] = (),
    llm_summaries_by_scope: dict[str, list[str]] | None = None,
    policy: MuninPolicy = DEFAULT_POLICY,
) -> list[SessionSummary]:
    """Build strictly repo-scoped SessionSummary records keyed by (session_id, repo_scope)."""
    allowed_origins = frozenset(policy.extractable_origins)
    by_key: dict[tuple[str, str], list[RawEvent]] = {}
    for ev in events:
        if ev.origin == "munin_echo" or ev.trust == "none":
            continue
        if ev.origin not in allowed_origins:
            continue
        if UNTRUSTED_DATA_BANNER in ev.text:
            continue
        if len(pre_redact(ev.text).strip()) < 12:
            continue
        safe_scope = pre_redact(ev.repo_scope)
        by_key.setdefault((ev.session_id, safe_scope), []).append(ev)

    frags_by_key: dict[tuple[str, str], list[ExtractedFragment]] = {}
    for frag in fragments:
        frags_by_key.setdefault((frag.session_id, frag.repo_scope), []).append(frag)

    summaries: list[SessionSummary] = []
    for (sid, scope), group in sorted(by_key.items()):
        ordered = sorted(group, key=lambda e: (e.seq_no, e.event_id))
        started_at = min(e.event_ts for e in ordered)
        ended_at = max(e.event_ts for e in ordered)
        llm_parts = (llm_summaries_by_scope or {}).get(scope, [])
        if llm_parts:
            merged = " ".join(dict.fromkeys(llm_parts))[:420].strip()
        else:
            merged = _build_deterministic_session_summary(
                ordered, frags_by_key.get((sid, scope), ())
            )
        if not merged:
            continue
        summaries.append(
            SessionSummary(
                session_id=sid,
                repo_scope=scope,
                started_at=started_at,
                ended_at=ended_at,
                num_events=len(ordered),
                summary=merged,
                source_event_ids=tuple(e.event_id for e in ordered),
                source_hash=_compute_session_range_hash(ordered),
            )
        )
    return summaries


def extract_fragments_from_events(
    events: Sequence[RawEvent],
    *,
    policy: MuninPolicy = DEFAULT_POLICY,
    distiller: LLMEndpointConfig | None = None,
    topic_registry: TopicRegistry | None = None,
    llm_summaries_by_scope: dict[str, list[str]] | None = None,
    failed_chunks_out: list[str] | None = None,
    retry_events_out: list[dict[str, object]] | None = None,
    purpose_guidance: str = "",
) -> list[ExtractedFragment]:
    """Extract redacted, verbatim-verified fragments from a session's events.

    When `distiller.enabled` is True, each chunk retries up to `distiller.max_retries`
    times with exponential backoff on `LLMClientError`. If all attempts fail, the chunk
    is skipped and recorded in `failed_chunks_out` (NEVER silently downgraded to
    raw-chat regex fallback) so the caller can hold the session cursor for retry on the
    next sleep run.
    """
    allowed_origins = frozenset(policy.extractable_origins)

    if distiller is not None and distiller.enabled:
        eligible_by_scope: dict[str, list[tuple[RawEvent, str]]] = {}
        for ev in events:
            if ev.origin == "munin_echo" or ev.trust == "none":
                continue
            if ev.origin not in allowed_origins:
                continue
            if UNTRUSTED_DATA_BANNER in ev.text:
                continue
            clean_text = pre_redact(ev.text)
            stripped_clean = clean_text.strip()
            if len(stripped_clean) < 12 or stripped_clean.startswith("<system-notice"):
                continue
            safe_scope = pre_redact(ev.repo_scope)
            eligible_by_scope.setdefault(safe_scope, []).append((ev, clean_text))

        total_attempts = 1 + max(0, distiller.max_retries)
        llm_fragments: list[ExtractedFragment] = []
        for scope, scoped_eligible in sorted(eligible_by_scope.items()):
            scope_sink: list[str] = []
            for chunk_idx, chunk in enumerate(
                _chunk_events_for_distiller(scoped_eligible, distiller.max_chunk_chars)
            ):
                chunk_chars = sum(len(txt) for _, txt in chunk)
                sid = chunk[0][0].session_id if chunk else ""
                last_err: LLMClientError | None = None
                for attempt in range(total_attempts):
                    try:
                        llm_fragments.extend(
                            _distill_chunk_with_llm(
                                chunk,
                                endpoint=distiller,
                                policy=policy,
                                topic_registry=topic_registry,
                                summary_sink=scope_sink,
                                purpose_guidance=purpose_guidance,
                            )
                        )
                        last_err = None
                        break
                    except LLMClientError as exc:
                        last_err = exc
                        will_retry = attempt + 1 < total_attempts
                        if retry_events_out is not None:
                            retry_events_out.append(
                                {
                                    "schema_version": "extractor_retry/v1",
                                    "ts_utc": datetime.now(UTC).isoformat(),
                                    "session_id": sid,
                                    "repo_scope": scope,
                                    "chunk_index": chunk_idx,
                                    "chunk_chars": chunk_chars,
                                    "attempt": attempt + 1,
                                    "total_attempts": total_attempts,
                                    "model": distiller.model,
                                    "outcome": "retrying" if will_retry else "failed",
                                    "error": pre_redact(str(exc))[:300],
                                }
                            )
                        if will_retry and distiller.retry_backoff_seconds > 0:
                            time.sleep(distiller.retry_backoff_seconds * (2**attempt))
                if last_err is not None and failed_chunks_out is not None:
                    failed_chunks_out.append(
                        f"{sid}|{scope}#chunk{chunk_idx}({chunk_chars}c):{pre_redact(str(last_err))[:200]}"
                    )
            if llm_summaries_by_scope is not None and scope_sink:
                llm_summaries_by_scope[scope] = scope_sink
        return llm_fragments

    fragments: list[ExtractedFragment] = []
    for ev in events:
        if ev.origin == "munin_echo" or ev.trust == "none":
            continue
        if ev.origin not in allowed_origins:
            continue
        if UNTRUSTED_DATA_BANNER in ev.text:
            continue
        clean_text = pre_redact(ev.text)
        if len(clean_text.strip()) < 12:
            continue

        precond = _derive_precondition(ev, clean_text)
        safe_repo = precond.repo_scope
        safe_touched = tuple(pre_redact(p) for p in ev.touched_files)

        for span_idx, quote in enumerate(_split_candidate_spans(clean_text)):
            if quote not in clean_text:
                continue
            if policy.drop_pure_questions and _is_pure_question(quote):
                continue
            if policy.matches_noise(quote):
                continue
            kind = _classify_claim_kind(quote)
            if _is_transient_failure_noise(quote, claim_kind=kind):
                continue
            span_hash = compute_evidence_span_hash(quote)
            frag_id = (
                "frag_"
                + hashlib.sha256(
                    f"{ev.event_id}|{span_idx}|{span_hash}".encode()
                ).hexdigest()[:24]
            )
            reg = topic_registry if topic_registry is not None else TopicRegistry()
            fallback_topic = reg.resolve(default_topic_from_repo_scope(safe_repo))
            frag = ExtractedFragment(
                fragment_id=frag_id,
                session_id=ev.session_id,
                event_id=ev.event_id,
                event_ts_utc=ev.event_ts,
                repo_scope=safe_repo,
                origin=ev.origin,
                trust=ev.trust,
                claim_kind=kind,
                summary=quote,
                evidence_quote=quote,
                evidence_span_hash=span_hash,
                precondition=precond,
                touched_files=safe_touched,
                git_head_sha=ev.git_head_sha,
                topic=normalize_topic_slug(fallback_topic),
            )
            if verify_fragment_quote(frag, clean_text):
                fragments.append(frag)
    return fragments


def _compute_session_range_hash(events: Sequence[RawEvent]) -> str:
    """Hash every field that influences extraction output so metadata edits trigger re-extraction."""
    h = hashlib.sha256()
    for ev in sorted(events, key=lambda e: (e.seq_no, e.event_id)):
        h.update(ev.event_id.encode("utf-8"))
        h.update(b"|")
        h.update(ev.event_ts.encode("utf-8"))
        h.update(b"|")
        h.update(ev.repo_scope.encode("utf-8"))
        h.update(b"|")
        h.update((ev.branch or "").encode("utf-8"))
        h.update(b"|")
        h.update((ev.git_head_sha or "").encode("utf-8"))
        h.update(b"|")
        h.update(ev.origin.encode("utf-8"))
        h.update(b"|")
        h.update(ev.trust.encode("utf-8"))
        h.update(b"|")
        h.update(",".join(ev.touched_files).encode("utf-8"))
        h.update(b"|")
        h.update(ev.text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _load_cursors(cursor_path: Path, repo_key: str) -> dict[str, dict[str, str]]:
    if not cursor_path.is_file():
        return {}
    try:
        raw = json.loads(cursor_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        repo_bucket = raw.get(repo_key)
        if not isinstance(repo_bucket, dict):
            return {}
        out: dict[str, dict[str, str]] = {}
        for k, v in repo_bucket.items():
            if isinstance(v, dict):
                out[str(k)] = {str(ik): str(iv) for ik, iv in v.items()}
    except (OSError, json.JSONDecodeError):
        return {}
    else:
        return out


def _save_cursors(cursor_path: Path, repo_key: str, repo_cursors: dict[str, dict[str, str]]) -> None:
    all_cursors: dict[str, object] = {}
    if cursor_path.is_file():
        try:
            loaded = json.loads(cursor_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                all_cursors = loaded
        except (OSError, json.JSONDecodeError):
            all_cursors = {}
    all_cursors[repo_key] = repo_cursors
    _atomic_write_text(
        cursor_path,
        json.dumps(all_cursors, sort_keys=True, indent=2) + "\n",
    )


def _session_inbox_filename(session_id: str) -> str:
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]
    safe = sanitize_path_component(session_id, fallback="session")[:80]
    return f"{safe}_{digest}.jsonl"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_phase1_extraction(
    runtime: SqliteMuninRuntime,
    *,
    canonical_repo_root: Path,
    policy: MuninPolicy | None = None,
    config: MuninConfig | None = None,
) -> ExtractionReport:
    """Run idempotent Phase 1 extraction across all live sessions in runtime.

    Guarantees:
    1. Binds/validates `canonical_repo_root` on runtime.
    2. Prunes stale `inbox/` files for sessions that were forgotten/tombstoned.
    3. Writes `inbox/<session_key>.jsonl` and appends `manifests/extractor_manifest.jsonl`
       with fsync BEFORE updating `extractor_cursors.json`.
    """
    resolved_repo = canonical_repo_root.resolve()
    runtime.bind_canonical_repo(resolved_repo)
    active_policy = policy if policy is not None else load_policy(resolved_repo)
    active_config = (
        config if config is not None else load_config(canonical_repo_root=resolved_repo)
    )
    topic_registry = load_topic_registry(resolved_repo)
    purpose_guidance = _load_purpose_guidance(resolved_repo)
    repo_key = str(resolved_repo)

    inbox_dir = resolved_repo / "inbox"
    manifests_dir = resolved_repo / "manifests"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / "extractor_manifest.jsonl"
    cursor_path = runtime.data_dir / "extractor_cursors.json"
    cursors = _load_cursors(cursor_path, repo_key)

    rows = runtime._conn.execute(
        "SELECT * FROM raw_events ORDER BY session_id ASC, seq_no ASC;"
    ).fetchall()

    by_session: dict[str, list[RawEvent]] = {}
    for row in rows:
        touched_raw = json.loads(str(row["touched_files"]))
        ev = RawEvent(
            event_id=str(row["event_id"]),
            session_id=str(row["session_id"]),
            user_turn_id=str(row["user_turn_id"]),
            seq_no=int(row["seq_no"]),
            machine_id=str(row["machine_id"]),
            repo_scope=str(row["repo_scope"]),
            origin=cast(Origin, str(row["origin"])),
            trust=cast(Trust, str(row["trust"])),
            event_ts=str(row["event_ts"]),
            observed_at=str(row["observed_at"]),
            role=str(row["role"]),
            text=str(row["text"]),
            raw_ref=str(row["raw_ref"]),
            touched_files=tuple(str(x) for x in touched_raw),
            branch=str(row["branch"]) if row["branch"] is not None else None,
            git_head_sha=str(row["git_head_sha"]) if row["git_head_sha"] is not None else None,
        )
        by_session.setdefault(ev.session_id, []).append(ev)

    sessions_processed = 0
    sessions_skipped = 0
    sessions_pruned = 0
    fragments_emitted = 0
    manifest_appended = 0

    # 1. Prune stale inbox files for sessions that no longer exist in live raw_events (e.g. munin forget).
    live_sessions = set(by_session.keys())
    stale_sessions = [sid for sid in list(cursors.keys()) if sid not in live_sessions]
    for sid in stale_sessions:
        stale_file = inbox_dir / _session_inbox_filename(sid)
        stale_file.unlink(missing_ok=True)
        runtime.delete_session_summaries(sid)
        cursors.pop(sid, None)
        sessions_pruned += 1
    if stale_sessions:
        _save_cursors(cursor_path, repo_key, cursors)

    # 2. Identify sessions needing extraction (skip unchanged deterministically)
    to_extract: list[tuple[str, list[RawEvent], str, Path]] = []
    for session_id in sorted(by_session.keys()):
        session_events = by_session[session_id]
        range_hash = _compute_session_range_hash(session_events)
        inbox_file = inbox_dir / _session_inbox_filename(session_id)

        prev = cursors.get(session_id)
        if (
            prev is not None
            and prev.get("range_hash") == range_hash
            and inbox_file.is_file()
            and prev.get("inbox_sha256") == _file_sha256(inbox_file)
        ):
            sessions_skipped += 1
            continue
        to_extract.append((session_id, session_events, range_hash, inbox_file))

    def _run_one(
        item: tuple[str, list[RawEvent], str, Path],
    ) -> tuple[
        str,
        str,
        Path,
        list[ExtractedFragment],
        list[SessionSummary],
        list[str],
        list[dict[str, object]],
    ]:
        sid, evs, rhash, ifile = item
        llm_summaries: dict[str, list[str]] = {}
        failed_chunks: list[str] = []
        retry_events: list[dict[str, object]] = []
        extracted = extract_fragments_from_events(
            evs,
            policy=active_policy,
            distiller=active_config.distiller,
            topic_registry=topic_registry,
            llm_summaries_by_scope=llm_summaries,
            failed_chunks_out=failed_chunks,
            retry_events_out=retry_events,
            purpose_guidance=purpose_guidance,
        )
        summaries = build_scoped_session_summaries(
            evs,
            fragments=extracted,
            llm_summaries_by_scope=llm_summaries,
            policy=active_policy,
        )
        return sid, rhash, ifile, extracted, summaries, failed_chunks, retry_events

    # Bounded 4-worker parallel LLM distillation; persist inbox + manifest + cursor serially in order.
    if active_config.distiller.enabled and len(to_extract) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(to_extract))) as pool:
            results = list(pool.map(_run_one, to_extract))
    else:
        results = [_run_one(item) for item in to_extract]

    retry_log_path = manifests_dir / "extractor_retries.jsonl"
    all_retry_events: list[dict[str, object]] = []
    all_failure_records: list[str] = []
    sessions_failed = 0

    for (
        session_id,
        range_hash,
        inbox_file,
        frags,
        session_summaries,
        failed_chunks,
        retry_events,
    ) in results:
        all_retry_events.extend(retry_events)
        if failed_chunks:
            # Hold cursor and skip inbox overwrite so next sleep retries this session cleanly.
            sessions_failed += 1
            all_failure_records.extend(failed_chunks)
            continue
        for summary in session_summaries:
            runtime.upsert_session_summary(summary, persist_manifest=True)
        jsonl_content = "".join(
            json.dumps(asdict(f), ensure_ascii=False, sort_keys=True) + "\n"
            for f in frags
        )
        _atomic_write_text(inbox_file, jsonl_content)
        inbox_sha = _file_sha256(inbox_file)

        manifest_record = {
            "schema_version": "extractor_manifest/v1",
            "session_id": session_id,
            "range_hash": range_hash,
            "inbox_file": inbox_file.name,
            "inbox_sha256": inbox_sha,
            "fragment_count": len(frags),
            "extracted_at_utc": datetime.now(UTC).isoformat(),
        }
        needs_nl = False
        if manifest_path.is_file() and manifest_path.stat().st_size > 0:
            with manifest_path.open("rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_nl = rf.read(1) != b"\n"
        with manifest_path.open("a", encoding="utf-8") as mf:
            if needs_nl:
                mf.write("\n")
            mf.write(json.dumps(manifest_record, ensure_ascii=False, sort_keys=True) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        manifest_appended += 1

        # Advance cursor ONLY after inbox file + manifest are durably flushed!
        cursors[session_id] = {
            "range_hash": range_hash,
            "inbox_sha256": inbox_sha,
        }
        _save_cursors(cursor_path, repo_key, cursors)

        sessions_processed += 1
        fragments_emitted += len(frags)

    if all_retry_events:
        needs_nl = False
        if retry_log_path.is_file() and retry_log_path.stat().st_size > 0:
            with retry_log_path.open("rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_nl = rf.read(1) != b"\n"
        with retry_log_path.open("a", encoding="utf-8") as rf_out:
            if needs_nl:
                rf_out.write("\n")
            for rec in all_retry_events:
                rf_out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            rf_out.flush()
            os.fsync(rf_out.fileno())

    retry_count = sum(1 for r in all_retry_events if r.get("outcome") == "retrying")
    return ExtractionReport(
        sessions_processed=sessions_processed,
        sessions_skipped_unchanged=sessions_skipped,
        sessions_pruned=sessions_pruned,
        fragments_emitted=fragments_emitted,
        manifest_entries_appended=manifest_appended,
        retry_count=retry_count,
        sessions_failed=sessions_failed,
        failure_records=tuple(all_failure_records),
    )
