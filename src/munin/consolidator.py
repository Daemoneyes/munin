"""MVP-2 Subsystem C (Phase 2): Sleep Consolidator & OKF v0.3 Proposal Engine.

Hardened invariants:
- Single Consolidator Lease with unique per-acquisition token (blocks same-host concurrent runs,
  verifies ownership on release, and atomically renames expired leases before unlink).
- Strict tombstone filtering (`manifests/tombstones.jsonl`) in BOTH consolidation and approval.
- Zero low-trust smuggling: `trust == "low"` (`external_untrusted`) fragments are NEVER appended,
  merged, superseded, or promoted into Active Conclusions.
- Correct 6-op precedence: `override` (`SUPERSEDE`) evaluated BEFORE duplicate `SKIP`; lower-trust
  fragments can NEVER skip or supersede higher-trust claims; negation/number polarity diffs block
  false `SKIP`; `SUPERSEDE` requires same repo + same env + specific component + subject overlap.
- All supporting event IDs are tracked on each claim so superseding a claim deprecates all
  corroborating/duplicate events too.
- Collision-resistant repo slugs (`<sanitized>_<sha256[:12]>`), YAML-safe `json.dumps` frontmatter,
  Markdown-safe single-line escaping, and SHA-256 tamper-evident proposal sidecars.
- `apply_approved_proposal` acquires the lease, confines paths strictly inside `<repo>/proposals`,
  verifies exact frontmatter pending status + SHA-256 digest + redaction + tombstones, binds the
  canonical repo, links all supporting events, and atomically promotes to `okf/`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

from munin.config import LLMEndpointConfig, MuninConfig, load_config
from munin.contracts import (
    ORIGIN_DEFAULT_TRUST,
    TRUST_RANK,
    ClaimSourceLink,
    MuninRuntimeProtocol,
    Origin,
    Trust,
    validate_promotion_policy,
)
from munin.extractor import ClaimKind, ClaimPrecondition, ExtractedFragment
from munin.llm_client import LLMClientError, chat_json, chat_text, systemone_choice
from munin.policy import MuninPolicy, load_policy
from munin.security import UNTRUSTED_DATA_BANNER, pre_redact, sanitize_path_component
from munin.store import SqliteMuninRuntime
from munin.topics import (
    TopicRegistry,
    default_topic_from_repo_scope,
    load_topic_registry,
    normalize_topic_slug,
)

_TOPIC_MERGE_SYSTEM_PROMPT = (
    "You are Munin Phase 2 Topic Registry Classifier (smart if/else).\n"
    "Given two topic slugs and sample claims from each, decide if they represent the SAME subject "
    "and should be merged into one canonical topic page.\n"
    'Return ONLY JSON: {"decision": "MERGE_TOPIC" | "KEEP_SEPARATE"}'
)

_DECISION_SYSTEM_PROMPT = (
    "You are Munin Phase 2 Decision Classifier (smart if/else).\n"
    "Compare EXISTING and NEW claims from the same repository and pick ONE label:\n"
    "- SKIP: NEW duplicates or paraphrases EXISTING with no new facts.\n"
    "- MERGE: NEW adds complementary detail to EXISTING on the same topic without contradicting it.\n"
    "- SUPERSEDE: NEW explicitly corrects, reverses, or replaces EXISTING for the SAME environment.\n"
    "- APPEND: NEW is a distinct topic or applies to a different environment.\n"
    'Return ONLY JSON: {"op": "SKIP"|"MERGE"|"SUPERSEDE"|"APPEND"}'
)

_WRITER_MERGE_SYSTEM_PROMPT = (
    "You are Munin Phase 2 OKF Summary Writer.\n"
    "Merge two complementary claims into ONE concise, self-contained ENGLISH sentence (<= 220 chars).\n"
    "Preserve every exact file path, IP, command, number, precondition, and negation. Never invent facts.\n"
    'Return ONLY JSON: {"summary": "<merged English summary>"}'
)

_WRITER_WIKI_SYSTEM_PROMPT = (
    "You are Munin Phase 2 Obsidian Wiki Writer.\n"
    "Rewrite the verified claims below into a clean, scannable, human-readable English Obsidian concept page.\n"
    "STRICT RULES:\n"
    "- Use ONLY facts present in the provided claims. NEVER invent commands, paths, numbers, or conclusions.\n"
    "- Do NOT print claim IDs (clm_...), sha256 hashes, or 'trust=medium' metadata in the body (those live in YAML frontmatter).\n"
    "- Organize with clear ## headings (e.g. ## Overview, ## Architecture & Key Facts, ## Runbooks & Procedures, ## Superseded / Historical Notes if any).\n"
    "- Preserve exact file paths, CLI commands, IP addresses, branch names, and negations verbatim.\n"
    "- Where another canonical topic from the Related Topics list is naturally mentioned, you may link it as [[topic]].\n"
    "- Return ONLY the Markdown body starting from `## Overview` (no YAML frontmatter, no top `# Title`)."
)

_SYSTEMONE_OP_CRITERIA: dict[str, str] = {
    "SKIP": "NEW duplicates or paraphrases EXISTING with no new facts.",
    "MERGE": "NEW adds complementary detail to EXISTING on the same topic without contradicting it.",
    "SUPERSEDE": "NEW explicitly corrects, reverses, or replaces EXISTING for the same environment.",
    "APPEND": "NEW is a distinct, independent topic or applies to a different environment.",
}

_SYSTEMONE_TOPIC_CRITERIA: dict[str, str] = {
    "MERGE_TOPIC": "TOPIC A and TOPIC B describe the exact same project/tool/subject and should share one concept page.",
    "KEEP_SEPARATE": "TOPIC A and TOPIC B are distinct subjects that belong on separate concept pages.",
}

SPLIT_ACTIVE_CLAIM_THRESHOLD = 30

ConsolidationOp = Literal["SKIP", "APPEND", "SUPERSEDE", "SPLIT", "MERGE", "IGNORE"]

_WORD_RE = re.compile(r"[a-z0-9_./-]{2,}", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NEGATION_RE = re.compile(
    r"\b(not|no|never|cannot|can't|won't|don't|doesn't|isn't|aren't|disabled|disproved|reverted)\b",
    re.IGNORECASE,
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "were", "have",
        "been", "will", "should", "must", "only", "when", "then", "than", "about",
        "after", "before", "under", "over", "using", "used", "also", "just", "very",
    }
)


class ConsolidatorLeaseError(RuntimeError):
    """Raised when the Single Consolidator Lease is held by another active run."""


class ProposalVerificationError(ValueError):
    """Raised when an approval proposal fails confinement, integrity, or status checks."""


def _atomic_write_text(target: Path, content: str) -> None:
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


def _repo_slug(repo_scope: str) -> str:
    digest = hashlib.sha256(repo_scope.encode("utf-8")).hexdigest()[:12]
    safe = sanitize_path_component(repo_scope, fallback="repo")[:80]
    return f"{safe}_{digest}"


def _md_inline_safe(text: str) -> str:
    """Make text safe for single-line Markdown bullets/blockquotes (no newlines, escaped backticks)."""
    cleaned = pre_redact(text)
    single = re.sub(r"[\r\n]+", " ", cleaned).strip()
    return single.replace("`", "'")


class ConsolidatorLease:
    """Single Consolidator Lease backed by atomic `O_CREAT | O_EXCL` with unique owner token."""

    def __init__(self, canonical_repo_root: Path, holder_id: str, ttl_seconds: int = 600) -> None:
        self._lease_dir = canonical_repo_root.resolve() / "manifests"
        self._lease_path = self._lease_dir / "consolidator.lease.json"
        self._holder_id = holder_id
        self._owner_token = f"{holder_id}:{os.getpid()}:{uuid.uuid4().hex[:10]}"
        self._ttl_seconds = ttl_seconds
        self._acquired = False

    def acquire(self) -> None:
        self._lease_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        payload = {
            "holder_id": self._holder_id,
            "owner_token": self._owner_token,
            "acquired_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=self._ttl_seconds)).isoformat(),
        }

        if self._lease_path.is_file():
            holder: str | None = None
            exp: datetime | None = None
            try:
                existing = json.loads(self._lease_path.read_text(encoding="utf-8"))
                exp = datetime.fromisoformat(str(existing["expires_at"]))
                holder = str(existing.get("holder_id", ""))
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                exp = None
            if exp is not None and exp > now:
                raise ConsolidatorLeaseError(
                    f"consolidator lease held by {holder!r} until {exp.isoformat()}"
                )
            # Atomic stale-lease reclaim: rename to unique tombstone before unlink so two
            # contenders cannot unlink each other's newly created lease.
            reclaim_path = self._lease_dir / f".consolidator.lease.reclaim.{uuid.uuid4().hex[:8]}"
            try:
                self._lease_path.replace(reclaim_path)
            except FileNotFoundError:
                pass
            else:
                reclaim_path.unlink(missing_ok=True)

        try:
            fd = os.open(str(self._lease_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ConsolidatorLeaseError("consolidator lease concurrently acquired") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._acquired = True

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self._lease_path.is_file():
                existing = json.loads(self._lease_path.read_text(encoding="utf-8"))
                if existing.get("owner_token") == self._owner_token:
                    self._lease_path.unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            pass
        self._acquired = False

    def __enter__(self) -> ConsolidatorLease:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class ConsolidationDecision:
    fragment_id: str
    event_id: str
    repo_scope: str
    op: ConsolidationOp
    claim_id: str | None
    target_claim_id: str | None
    reason: str


@dataclass(slots=True)
class ConsolidatedClaim:
    claim_id: str
    repo_scope: str
    topic: str
    claim_kind: ClaimKind
    summary: str
    evidence_quote: str
    evidence_span_hash: str
    source_event_id: str
    supporting_event_ids: list[str]
    origin: Origin
    trust: Trust
    precondition: ClaimPrecondition
    touched_files: tuple[str, ...]
    git_head_sha: str | None
    status: Literal["active", "deprecated"] = "active"
    superseded_by: str | None = None
    supersede_reason: str | None = None
    usage_count: int = 1
    _tokens: frozenset[str] = dataclasses.field(default_factory=frozenset, repr=False)
    _numbers: frozenset[str] = dataclasses.field(default_factory=frozenset, repr=False)
    _negated: bool = dataclasses.field(default=False, repr=False)


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    fragments_evaluated: int
    corrupt_records_quarantined: int
    tombstoned_fragments_skipped: int
    op_counts: dict[str, int]
    ignore_rate: float
    ignore_rate_alert: bool
    proposal_paths: tuple[str, ...]
    decisions: tuple[ConsolidationDecision, ...]


def _tokens(text: str) -> frozenset[str]:
    """Multilingual tokenization: ASCII words + CJK character bigrams."""
    toks = {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}
    for run in _CJK_RUN_RE.findall(text):
        for i in range(len(run) - 1):
            toks.add(run[i : i + 2])
    return frozenset(toks)


def _numbers(text: str) -> frozenset[str]:
    return frozenset(_NUM_RE.findall(text))


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


def _jaccard_sets(ta: frozenset[str], tb: frozenset[str]) -> float:
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _compute_claim_id(repo_scope: str, event_id: str, span_hash: str) -> str:
    return "clm_" + hashlib.sha256(
        f"{repo_scope}|{event_id}|{span_hash}".encode()
    ).hexdigest()[:20]


def _load_tombstones(canonical_repo_root: Path) -> set[str]:
    """Strictly load all tombstoned target IDs (event_id, session_id, claim_id)."""
    tomb_path = canonical_repo_root / "manifests" / "tombstones.jsonl"
    ids: set[str] = set()
    if not tomb_path.is_file():
        return ids
    for raw_line in tomb_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        tid = obj.get("target_id")
        if isinstance(tid, str) and tid:
            ids.add(tid)
    return ids


def _load_inbox_fragments(
    canonical_repo_root: Path,
    tombstones: set[str],
) -> tuple[list[ExtractedFragment], int, int]:
    """Load and strictly validate inbox fragments, quarantining malformed lines and skipping tombstones."""
    inbox_dir = (canonical_repo_root / "inbox").resolve()
    if not inbox_dir.is_dir():
        return [], 0, 0

    frags: list[ExtractedFragment] = []
    corrupt_count = 0
    tombstoned_count = 0

    for path in sorted(inbox_dir.glob("*.jsonl")):
        try:
            resolved = path.resolve()
            resolved.relative_to(inbox_dir)
        except (OSError, ValueError):
            corrupt_count += 1
            continue
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except OSError:
            corrupt_count += 1
            continue

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    corrupt_count += 1
                    continue
                ev_id = str(obj["event_id"])
                sess_id = str(obj["session_id"])
                if ev_id in tombstones or sess_id in tombstones:
                    tombstoned_count += 1
                    continue
                pre = obj["precondition"]
                precond = ClaimPrecondition(
                    repo_scope=pre_redact(str(pre["repo_scope"])),
                    env_or_branch=pre_redact(str(pre["env_or_branch"])),
                    path_or_component=pre_redact(str(pre["path_or_component"])),
                )
                origin_str = str(obj["origin"])
                trust_str = str(obj["trust"])
                kind_str = str(obj["claim_kind"])
                if origin_str not in ORIGIN_DEFAULT_TRUST or trust_str not in TRUST_RANK:
                    corrupt_count += 1
                    continue
                frags.append(
                    ExtractedFragment(
                        fragment_id=str(obj["fragment_id"]),
                        session_id=sess_id,
                        event_id=ev_id,
                        event_ts_utc=str(obj["event_ts_utc"]),
                        repo_scope=pre_redact(str(obj["repo_scope"])),
                        origin=cast(Origin, origin_str),
                        trust=cast(Trust, trust_str),
                        claim_kind=cast(ClaimKind, kind_str),
                        summary=pre_redact(str(obj["summary"])),
                        evidence_quote=pre_redact(str(obj["evidence_quote"])),
                        evidence_span_hash=str(obj["evidence_span_hash"]),
                        precondition=precond,
                        touched_files=tuple(pre_redact(str(x)) for x in obj.get("touched_files", ())),
                        git_head_sha=(
                            str(obj["git_head_sha"]) if obj.get("git_head_sha") is not None else None
                        ),
                        topic=normalize_topic_slug(
                            str(obj["topic"])
                            if obj.get("topic")
                            else default_topic_from_repo_scope(str(obj["repo_scope"]))
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                corrupt_count += 1
                continue

    return frags, corrupt_count, tombstoned_count


def _yaml_scalar(val: str) -> str:
    """Safely encode a YAML 1.2 double-quoted scalar using json.dumps (blocks newline/quote injection)."""
    return json.dumps(pre_redact(val), ensure_ascii=False)


def _find_related_topics(
    topic: str,
    claims: list[ConsolidatedClaim],
    all_topics: set[str],
) -> list[str]:
    """Detect canonical sibling topics mentioned in this page's claims for Obsidian [[wikilinks]]."""
    corpus = " ".join(
        f"{c.summary} {c.precondition.path_or_component} {c.precondition.env_or_branch}"
        for c in claims
    ).lower()
    related: list[str] = []
    for other in sorted(all_topics):
        if other == topic or len(other) < 3:
            continue
        if re.search(rf"(?<![a-z0-9-]){re.escape(other)}(?![a-z0-9-])", corpus):
            related.append(other)
    return related


def _synthesize_human_wiki_body(
    writer_ep: LLMEndpointConfig,
    *,
    topic: str,
    claims: list[ConsolidatedClaim],
    related_topics: list[str],
) -> str | None:
    """Ask `[writer]` to synthesize a clean, human-first Obsidian Wiki body from verified claims."""
    if not writer_ep.enabled or not claims:
        return None
    active_claims = [c for c in claims if c.status == "active"]
    superseded_claims = [c for c in claims if c.status == "deprecated"]
    prompt_lines = [f"Topic: {topic}"]
    if related_topics:
        prompt_lines.append(
            "Related canonical topics (link as [[topic]] where natural): "
            + ", ".join(related_topics)
        )
    prompt_lines.append("\nActive verified claims:")
    for c in active_claims:
        prompt_lines.append(
            f"- ({c.claim_kind} | env={c.precondition.env_or_branch} | "
            f"component={c.precondition.path_or_component}) {c.summary}"
        )
    if superseded_claims:
        prompt_lines.append("\nSuperseded historical claims:")
        for c in superseded_claims:
            prompt_lines.append(f"- [superseded] {c.summary}")
    try:
        body = chat_text(
            writer_ep,
            system_prompt=_WRITER_WIKI_SYSTEM_PROMPT,
            user_prompt="\n".join(prompt_lines),
            max_tokens=writer_ep.max_tokens,
        )
    except LLMClientError:
        return None
    cleaned = pre_redact(body).strip()
    if len(cleaned) < 20 or cleaned.startswith("---"):
        return None
    return cleaned


def _render_okf_v03_proposal(
    topic: str,
    claims: list[ConsolidatedClaim],
    *,
    generated_at: str,
    all_topics: set[str] | None = None,
    writer_ep: LLMEndpointConfig | None = None,
    parent_topic: str | None = None,
) -> str:
    """Render Obsidian-ready OKF v0.3: AI/Machine YAML frontmatter on top + Human-first Wiki body below."""
    active_claims = [c for c in claims if c.status == "active"]
    superseded_claims = [c for c in claims if c.status == "deprecated"]
    all_touched = sorted({f for c in claims for f in c.touched_files})
    repo_tags = sorted({c.repo_scope for c in claims if c.repo_scope})
    related_topics = _find_related_topics(topic, claims, all_topics or set())
    latest_sha = next((c.git_head_sha for c in reversed(claims) if c.git_head_sha), "unknown")

    # Obsidian-native tags
    obs_tags = ["okf", f"topic/{topic}"]
    if parent_topic:
        obs_tags.append(f"topic/{parent_topic}")
    for rt_scope in repo_tags:
        short_repo = normalize_topic_slug(rt_scope.rsplit("/", 1)[-1], fallback="workspace")
        tag = f"repo/{short_repo}"
        if tag not in obs_tags:
            obs_tags.append(tag)

    display_title = f"{parent_topic} / {topic}" if parent_topic else topic
    lines: list[str] = [
        "---",
        'schema: "okf/v0.3"',
        f"title: {_yaml_scalar(display_title)}",
        f"topic: {_yaml_scalar(topic)}",
        'status: "proposed"',
        "approval_status: pending_human_review",
        f"updated_at: {_yaml_scalar(generated_at)}",
        f"git_head_sha: {_yaml_scalar(latest_sha)}",
        f"active_claim_count: {len(active_claims)}",
        f"superseded_claim_count: {len(superseded_claims)}",
        "tags:",
    ]
    for t in obs_tags:
        lines.append(f"  - {_yaml_scalar(t)}")
    lines.append("repo_tags:")
    if repo_tags:
        for rt_tag in repo_tags:
            lines.append(f"  - {_yaml_scalar(rt_tag)}")
    else:
        lines.append("  []")
    lines.append("related:")
    if related_topics:
        for rel in related_topics:
            lines.append(f"  - {_yaml_scalar(f'[[{rel}]]')}")
    else:
        lines.append("  []")
    # OKF v0.3 §4.1 namespaced epistemic edges (deterministic from consolidation state)
    extends_edges: list[str] = []
    if parent_topic:
        extends_edges.append(f"[[{parent_topic}/index|{parent_topic}]]")
    for rel in related_topics:
        edge = f"[[{rel}]]"
        if edge not in extends_edges:
            extends_edges.append(edge)
    supersedes_edges = [
        c.claim_id for c in superseded_claims if c.superseded_by
    ]
    if extends_edges:
        lines.append("x-munin-extends:")
        for edge in extends_edges:
            lines.append(f"  - {_yaml_scalar(edge)}")
    if supersedes_edges:
        lines.append("x-munin-supersedes:")
        for old_cid in supersedes_edges:
            lines.append(f"  - {_yaml_scalar(old_cid)}")
    lines.append("touched_files:")
    if all_touched:
        for tf in all_touched:
            lines.append(f"  - {_yaml_scalar(tf)}")
    else:
        lines.append("  []")
    # Machine-readable AI index: full claim provenance + verbatim evidence_quote for inspect_raw tracing!
    lines.append("claims:")
    for c in claims:
        lines.append(f"  - claim_id: {_yaml_scalar(c.claim_id)}")
        lines.append(f"    status: {_yaml_scalar(c.status)}")
        lines.append(f"    kind: {_yaml_scalar(c.claim_kind)}")
        lines.append(f"    source_event_id: {_yaml_scalar(c.source_event_id)}")
        lines.append(f"    evidence_quote: {_yaml_scalar(c.evidence_quote)}")
        lines.append(f"    repo_tag: {_yaml_scalar(c.repo_scope)}")
        lines.append(f"    supporting_event_count: {len(c.supporting_event_ids)}")
        lines.append(f"    origin: {_yaml_scalar(c.origin)}")
        lines.append(f"    trust: {_yaml_scalar(c.trust)}")
        lines.append(f"    usage_count: {c.usage_count}")
        lines.append(
            f"    precondition: {{env: {_yaml_scalar(c.precondition.env_or_branch)}, "
            f"component: {_yaml_scalar(c.precondition.path_or_component)}}}"
        )
        if c.superseded_by:
            lines.append(f"    superseded_by: {_yaml_scalar(c.superseded_by)}")
    lines.extend(["---", "", f"# {_md_inline_safe(display_title)}", ""])
    if parent_topic:
        lines.extend([f"> Up: [[{parent_topic}/index|{parent_topic}]] · [[index|All Topics]]", ""])
    else:
        lines.extend(["> Up: [[index|All Topics]]", ""])

    # Bottom section: Human-first Obsidian Concept Wiki (synthesized by [writer] if enabled,
    # otherwise clean human-readable bullets without machine claim_id/sha256 clutter).
    wiki_body = (
        _synthesize_human_wiki_body(
            writer_ep,
            topic=display_title,
            claims=claims,
            related_topics=related_topics,
        )
        if writer_ep is not None and writer_ep.enabled
        else None
    )

    if wiki_body:
        lines.append(wiki_body)
    else:
        def _emit_clean_section(heading: str, subset: list[ConsolidatedClaim]) -> None:
            if not subset:
                return
            lines.extend([f"## {heading}", ""])
            for c in sorted(
                subset, key=lambda x: (x.precondition.path_or_component.lower(), x.claim_id)
            ):
                scope_lbl = _md_inline_safe(c.precondition.path_or_component)
                prefix = f"**{scope_lbl}**: " if scope_lbl != "unscoped-component" else ""
                lines.append(f"- {prefix}{_md_inline_safe(c.summary)}")
            lines.append("")

        if active_claims:
            decisions_sub = [c for c in active_claims if c.claim_kind in ("decision", "override")]
            facts_sub = [c for c in active_claims if c.claim_kind == "fact"]
            procs_sub = [c for c in active_claims if c.claim_kind == "procedure"]
            _emit_clean_section("Decisions & Overrides", decisions_sub)
            _emit_clean_section("Key Facts & Architecture", facts_sub)
            _emit_clean_section("Procedures & Runbooks", procs_sub)
        else:
            lines.extend(["_No active conclusions._", ""])

        if superseded_claims:
            lines.extend(["## Historical Changes (Superseded)", ""])
            for c in superseded_claims:
                lines.append(f"- ~~{_md_inline_safe(c.summary)}~~")
            lines.append("")

    if related_topics and "## Related Topics" not in (wiki_body or ""):
        lines.extend(["", "## Related Topics", ""])
        for rel in related_topics:
            lines.append(f"- [[{rel}]]")

    lines.append("")
    return "\n".join(lines)


def _find_supersede_target(
    frag: ExtractedFragment,
    frag_tokens: frozenset[str],
    existing: list[ConsolidatedClaim],
) -> ConsolidatedClaim | None:
    """Find best-scoring eligible active claim to supersede, enforcing strict scope & trust rules."""
    best: ConsolidatedClaim | None = None
    best_score = 0.0
    for c in existing:
        if c.status != "active":
            continue
        # H5: Lower-trust sources CANNOT override higher-trust claims (e.g. assistant vs user_direct).
        if TRUST_RANK[frag.trust] < TRUST_RANK[c.trust]:
            continue
        # C3: Same environment required when either side has a specific env.
        if (
            frag.precondition.is_specific_env
            and c.precondition.is_specific_env
            and frag.precondition.env_or_branch.lower() != c.precondition.env_or_branch.lower()
        ):
            continue
        # C3 / H12: Compute subject overlap; require specific component match + overlap, OR strong overlap.
        sim = _jaccard_sets(frag_tokens, c._tokens)
        same_specific_comp = (
            frag.precondition.is_specific_component
            and c.precondition.is_specific_component
            and frag.precondition.path_or_component == c.precondition.path_or_component
        )
        if same_specific_comp and sim >= 0.15:
            score = sim + 0.50
        elif sim >= 0.35 and (
            frag.precondition.env_or_branch.lower() == c.precondition.env_or_branch.lower()
        ):
            score = sim
        else:
            continue

        if score > best_score:
            best_score = score
            best = c
    return best


def _normalize_exact(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _query_decision_node(
    endpoint: LLMEndpointConfig,
    *,
    existing_claim: ConsolidatedClaim,
    new_frag: ExtractedFragment,
) -> tuple[ConsolidationOp, str] | None:
    """Query `[decision]` node: native `/v1/systemone` (Decision) or OpenAI-compatible JSON."""
    state_text = (
        f"EXISTING ({existing_claim.claim_kind}, env={existing_claim.precondition.env_or_branch}, "
        f"component={existing_claim.precondition.path_or_component}):\n"
        f"{existing_claim.summary}\n\n"
        f"NEW ({new_frag.claim_kind}, env={new_frag.precondition.env_or_branch}, "
        f"component={new_frag.precondition.path_or_component}):\n"
        f"{new_frag.summary}\n"
    )
    if endpoint.api == "systemone":
        try:
            choice, confidence = systemone_choice(
                endpoint,
                state=state_text,
                criteria=_SYSTEMONE_OP_CRITERIA,
                question_key="op",
            )
        except LLMClientError:
            return None
        op_raw = choice.upper()
        if op_raw not in ("SKIP", "MERGE", "SUPERSEDE", "APPEND") or confidence < 0.55:
            return None
        return cast(ConsolidationOp, op_raw), f"systemone:{op_raw.lower()}(conf={confidence:.2f})"

    try:
        raw = chat_json(
            endpoint,
            system_prompt=_DECISION_SYSTEM_PROMPT,
            user_prompt=state_text,
            max_tokens=endpoint.max_tokens,
        )
    except LLMClientError:
        return None
    if not isinstance(raw, dict):
        return None
    op_raw = str(raw.get("op", "")).strip().upper()
    if op_raw not in ("SKIP", "MERGE", "SUPERSEDE", "APPEND"):
        return None
    reason = pre_redact(str(raw.get("reason", op_raw.lower()))).strip()[:120] or op_raw.lower()
    return cast(ConsolidationOp, op_raw), f"decision_node:{reason}"


def _synthesize_merged_summary(
    endpoint: LLMEndpointConfig,
    *,
    existing_claim: ConsolidatedClaim,
    new_frag: ExtractedFragment,
) -> str | None:
    """Invoke `[writer]` (NEVER Decision) to synthesize a tighter English summary on MERGE."""
    if not endpoint.enabled:
        return None
    user_prompt = (
        f"CLAIM A: {existing_claim.summary}\n"
        f"CLAIM B: {new_frag.summary}\n"
    )
    try:
        raw = chat_json(
            endpoint,
            system_prompt=_WRITER_MERGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=endpoint.max_tokens,
        )
    except LLMClientError:
        return None
    if not isinstance(raw, dict):
        return None
    merged = pre_redact(str(raw.get("summary", ""))).strip()[:240]
    return merged if len(merged) >= 12 else None


def _consolidate_topic_aliases(
    fragments: list[ExtractedFragment],
    registry: TopicRegistry,
    decision_ep: LLMEndpointConfig,
) -> None:
    """Sleep-time alias consolidation: fold overlapping topic slugs into canonical topics via Decision."""
    if not decision_ep.enabled:
        return
    samples_by_topic: dict[str, list[str]] = {}
    for f in fragments:
        resolved = registry.resolve(f.topic)
        samples_by_topic.setdefault(resolved, []).append(f.summary)

    # Sort shorter (more canonical) slugs first so e.g. 'tern' absorbs 'tern-proxy'.
    slugs = sorted(samples_by_topic.keys(), key=lambda s: (len(s), s))
    for i, base_slug in enumerate(slugs):
        if registry.resolve(base_slug) != base_slug:
            continue
        base_parts = set(base_slug.split("-"))
        for cand_slug in slugs[i + 1 :]:
            if registry.resolve(cand_slug) != cand_slug:
                continue
            cand_parts = set(cand_slug.split("-"))
            if not (base_parts & cand_parts):
                continue
            user_prompt = (
                f"TOPIC A: {base_slug}\n"
                f"Sample A: {'; '.join(samples_by_topic[base_slug][:2])}\n\n"
                f"TOPIC B: {cand_slug}\n"
                f"Sample B: {'; '.join(samples_by_topic[cand_slug][:2])}\n"
            )
            if decision_ep.api == "systemone":
                try:
                    choice, conf = systemone_choice(
                        decision_ep,
                        state=user_prompt,
                        criteria=_SYSTEMONE_TOPIC_CRITERIA,
                        question_key="topic_merge",
                    )
                except LLMClientError:
                    continue
                if choice.upper() == "MERGE_TOPIC" and conf >= 0.70:
                    registry.add_alias(cand_slug, base_slug)
                continue
            try:
                raw = chat_json(
                    decision_ep,
                    system_prompt=_TOPIC_MERGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=decision_ep.max_tokens,
                )
            except LLMClientError:
                continue
            if isinstance(raw, dict) and str(raw.get("decision", "")).upper() == "MERGE_TOPIC":
                registry.add_alias(cand_slug, base_slug)


def run_phase2_consolidation(
    canonical_repo_root: Path,
    *,
    holder_id: str = "local-consolidator",
    ttl_seconds: int = 600,
    policy: MuninPolicy | None = None,
    config: MuninConfig | None = None,
) -> ConsolidationReport:
    """Execute Phase 2 Sleep Consolidation under the Single Consolidator Lease."""
    resolved_repo = canonical_repo_root.resolve()
    active_policy = policy if policy is not None else load_policy(resolved_repo)
    active_config = (
        config if config is not None else load_config(canonical_repo_root=resolved_repo)
    )
    decision_ep = active_config.decision
    writer_ep = active_config.effective_writer()
    topic_registry = load_topic_registry(resolved_repo)
    tombstones = _load_tombstones(resolved_repo)

    with ConsolidatorLease(resolved_repo, holder_id=holder_id, ttl_seconds=ttl_seconds):
        raw_fragments, corrupt_count, tombstoned_count = _load_inbox_fragments(
            resolved_repo, tombstones
        )
        # Deterministic ordering: strictly (event_ts_utc, event_id, fragment_id).
        pending = sorted(
            raw_fragments,
            key=lambda f: (f.event_ts_utc, f.event_id, f.fragment_id),
        )
        _consolidate_topic_aliases(pending, topic_registry, decision_ep)

        op_counts: dict[str, int] = {
            "SKIP": 0,
            "APPEND": 0,
            "SUPERSEDE": 0,
            "SPLIT": 0,
            "MERGE": 0,
            "IGNORE": 0,
        }
        decisions: list[ConsolidationDecision] = []
        claims_by_topic: dict[str, list[ConsolidatedClaim]] = {}

        for frag in pending:
            # 1. Defense-in-depth echo & trust isolation check
            if (
                frag.origin == "munin_echo"
                or frag.trust == "none"
                or UNTRUSTED_DATA_BANNER in frag.evidence_quote
            ):
                op_counts["IGNORE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="IGNORE",
                        claim_id=None,
                        target_claim_id=None,
                        reason="echo_or_none_trust",
                    )
                )
                continue

            # SEC-F1 / H4: Quarantine ALL low-trust (external_untrusted) fragments from Active OKF!
            if frag.trust == "low":
                op_counts["IGNORE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="IGNORE",
                        claim_id=None,
                        target_claim_id=None,
                        reason="blocked_by_trust_policy:low_trust_quarantined",
                    )
                )
                continue

            if frag.claim_kind == "procedure" and not validate_promotion_policy(
                "PROCEDURE", (frag.trust,)
            ):
                op_counts["IGNORE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="IGNORE",
                        claim_id=None,
                        target_claim_id=None,
                        reason="blocked_by_trust_policy:procedure",
                    )
                )
                continue

            if frag.claim_kind == "override" and not validate_promotion_policy(
                "SUPERSEDE", (frag.trust,)
            ):
                op_counts["IGNORE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="IGNORE",
                        claim_id=None,
                        target_claim_id=None,
                        reason="blocked_by_trust_policy:supersede",
                    )
                )
                continue

            # 1b. Policy-configured Topic Decision governance (harness-agnostic)
            topic_rule = active_policy.match_topic_decision(
                text=frag.summary,
                repo_scope=frag.repo_scope,
                component=frag.precondition.path_or_component,
            )
            if topic_rule is not None and topic_rule.action == "IGNORE":
                op_counts["IGNORE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="IGNORE",
                        claim_id=None,
                        target_claim_id=None,
                        reason=f"policy_topic_decision:{topic_rule.name}",
                    )
                )
                continue

            canonical_topic = topic_registry.resolve(frag.topic)
            existing = claims_by_topic.setdefault(canonical_topic, [])
            frag_tokens = _tokens(frag.summary)
            frag_numbers = _numbers(frag.summary)
            frag_negated = _has_negation(frag.summary)
            frag_norm = _normalize_exact(frag.summary)

            # 2a. Exact normalized duplicate short-circuit BEFORE SUPERSEDE:
            #     An identical statement can NEVER supersede itself, while negated corrections
            #     (e.g. "is safe" vs "is not safe") still differ and proceed to SUPERSEDE.
            exact_dup: ConsolidatedClaim | None = None
            for c in existing:
                if (
                    c.status == "active"
                    and TRUST_RANK[c.trust] >= TRUST_RANK[frag.trust]
                    and c.precondition == frag.precondition
                    and _normalize_exact(c.summary) == frag_norm
                ):
                    exact_dup = c
                    break
            if exact_dup is not None:
                if frag.event_id not in exact_dup.supporting_event_ids:
                    exact_dup.supporting_event_ids.append(frag.event_id)
                exact_dup.usage_count += 1
                op_counts["SKIP"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="SKIP",
                        claim_id=exact_dup.claim_id,
                        target_claim_id=exact_dup.claim_id,
                        reason="exact_duplicate_match",
                    )
                )
                continue

            # 2b. Optional LLM Decision Node (e.g. Decision) for ambiguous same-repo candidate pairs.
            #     Hard trust-rank invariants STILL enforced deterministically in Python!
            if decision_ep.enabled and existing:
                best_cand: ConsolidatedClaim | None = None
                best_sim = 0.0
                for c in existing:
                    if c.status != "active":
                        continue
                    sim = _jaccard_sets(frag_tokens, c._tokens)
                    if sim >= 0.22 and sim > best_sim:
                        best_sim = sim
                        best_cand = c
                if best_cand is not None:
                    llm_dec = _query_decision_node(
                        decision_ep, existing_claim=best_cand, new_frag=frag
                    )
                    if llm_dec is not None:
                        dec_op, dec_reason = llm_dec
                        same_env_or_unscoped = not (
                            frag.precondition.is_specific_env
                            and best_cand.precondition.is_specific_env
                            and frag.precondition.env_or_branch.lower()
                            != best_cand.precondition.env_or_branch.lower()
                        )
                        if (
                            dec_op == "SUPERSEDE"
                            and same_env_or_unscoped
                            and TRUST_RANK[frag.trust] >= TRUST_RANK[best_cand.trust]
                        ):
                            new_claim_id = _compute_claim_id(
                                frag.repo_scope, frag.event_id, frag.evidence_span_hash
                            )
                            best_cand.status = "deprecated"
                            best_cand.superseded_by = new_claim_id
                            best_cand.supersede_reason = dec_reason
                            existing.append(
                                ConsolidatedClaim(
                                    claim_id=new_claim_id,
                                    repo_scope=frag.repo_scope,
                                    topic=canonical_topic,
                                    claim_kind=frag.claim_kind,
                                    summary=frag.summary,
                                    evidence_quote=frag.evidence_quote,
                                    evidence_span_hash=frag.evidence_span_hash,
                                    source_event_id=frag.event_id,
                                    supporting_event_ids=[frag.event_id],
                                    origin=frag.origin,
                                    trust=frag.trust,
                                    precondition=frag.precondition,
                                    touched_files=frag.touched_files,
                                    git_head_sha=frag.git_head_sha,
                                    status="active",
                                    _tokens=frag_tokens,
                                    _numbers=frag_numbers,
                                    _negated=frag_negated,
                                )
                            )
                            op_counts["SUPERSEDE"] += 1
                            decisions.append(
                                ConsolidationDecision(
                                    fragment_id=frag.fragment_id,
                                    event_id=frag.event_id,
                                    repo_scope=frag.repo_scope,
                                    op="SUPERSEDE",
                                    claim_id=new_claim_id,
                                    target_claim_id=best_cand.claim_id,
                                    reason=dec_reason,
                                )
                            )
                            continue
                        if dec_op in ("SKIP", "MERGE") and TRUST_RANK[best_cand.trust] >= TRUST_RANK[frag.trust]:
                            if dec_op == "MERGE":
                                merged_txt = _synthesize_merged_summary(
                                    writer_ep,
                                    existing_claim=best_cand,
                                    new_frag=frag,
                                )
                                if merged_txt:
                                    best_cand.summary = merged_txt
                                    best_cand._tokens = _tokens(merged_txt)
                                    best_cand._numbers = _numbers(merged_txt)
                                    best_cand._negated = _has_negation(merged_txt)
                            if frag.event_id not in best_cand.supporting_event_ids:
                                best_cand.supporting_event_ids.append(frag.event_id)
                            best_cand.usage_count += 1
                            op_counts[dec_op] += 1
                            decisions.append(
                                ConsolidationDecision(
                                    fragment_id=frag.fragment_id,
                                    event_id=frag.event_id,
                                    repo_scope=frag.repo_scope,
                                    op=dec_op,
                                    claim_id=best_cand.claim_id,
                                    target_claim_id=best_cand.claim_id,
                                    reason=dec_reason,
                                )
                            )
                            continue

            # 2c. C2: Evaluate deterministic SUPERSEDE BEFORE near-duplicate SKIP so negations/corrections are never swallowed!
            if frag.claim_kind == "override":
                target = _find_supersede_target(frag, frag_tokens, existing)
                if target is not None:
                    new_claim_id = _compute_claim_id(
                        frag.repo_scope, frag.event_id, frag.evidence_span_hash
                    )
                    reason = f"superseded by {frag.event_id} ({frag.origin}/{frag.trust})"
                    target.status = "deprecated"
                    target.superseded_by = new_claim_id
                    target.supersede_reason = reason
                    existing.append(
                        ConsolidatedClaim(
                            claim_id=new_claim_id,
                            repo_scope=frag.repo_scope,
                            topic=canonical_topic,
                            claim_kind=frag.claim_kind,
                            summary=frag.summary,
                            evidence_quote=frag.evidence_quote,
                            evidence_span_hash=frag.evidence_span_hash,
                            source_event_id=frag.event_id,
                            supporting_event_ids=[frag.event_id],
                            origin=frag.origin,
                            trust=frag.trust,
                            precondition=frag.precondition,
                            touched_files=frag.touched_files,
                            git_head_sha=frag.git_head_sha,
                            status="active",
                            _tokens=frag_tokens,
                            _numbers=frag_numbers,
                            _negated=frag_negated,
                        )
                    )
                    op_counts["SUPERSEDE"] += 1
                    decisions.append(
                        ConsolidationDecision(
                            fragment_id=frag.fragment_id,
                            event_id=frag.event_id,
                            repo_scope=frag.repo_scope,
                            op="SUPERSEDE",
                            claim_id=new_claim_id,
                            target_claim_id=target.claim_id,
                            reason=reason,
                        )
                    )
                    continue

            # 3. Exact/near-duplicate check (SKIP) — requires same precondition, same negation polarity,
            #    same numbers, AND existing trust >= new trust (never let lower trust absorb higher trust).
            duplicate_match: ConsolidatedClaim | None = None
            merge_match: ConsolidatedClaim | None = None
            for c in existing:
                if c.status != "active":
                    continue
                if TRUST_RANK[c.trust] < TRUST_RANK[frag.trust]:
                    continue
                if c.precondition != frag.precondition:
                    continue
                if c._negated != frag_negated or c._numbers != frag_numbers:
                    continue
                sim = _jaccard_sets(frag_tokens, c._tokens)
                if sim >= 0.92 or c.summary.strip().lower() == frag.summary.strip().lower():
                    duplicate_match = c
                    break
                if sim >= 0.55 and merge_match is None:
                    merge_match = c

            if duplicate_match is not None:
                if frag.event_id not in duplicate_match.supporting_event_ids:
                    duplicate_match.supporting_event_ids.append(frag.event_id)
                duplicate_match.usage_count += 1
                op_counts["SKIP"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="SKIP",
                        claim_id=duplicate_match.claim_id,
                        target_claim_id=duplicate_match.claim_id,
                        reason="duplicate_match",
                    )
                )
                continue

            if merge_match is not None:
                if frag.event_id not in merge_match.supporting_event_ids:
                    merge_match.supporting_event_ids.append(frag.event_id)
                merge_match.usage_count += 1
                op_counts["MERGE"] += 1
                decisions.append(
                    ConsolidationDecision(
                        fragment_id=frag.fragment_id,
                        event_id=frag.event_id,
                        repo_scope=frag.repo_scope,
                        op="MERGE",
                        claim_id=merge_match.claim_id,
                        target_claim_id=merge_match.claim_id,
                        reason="corroborated_same_precondition",
                    )
                )
                continue

            # 4. APPEND new active claim
            new_claim_id = _compute_claim_id(
                frag.repo_scope, frag.event_id, frag.evidence_span_hash
            )
            existing.append(
                ConsolidatedClaim(
                    claim_id=new_claim_id,
                    repo_scope=frag.repo_scope,
                    topic=canonical_topic,
                    claim_kind=frag.claim_kind,
                    summary=frag.summary,
                    evidence_quote=frag.evidence_quote,
                    evidence_span_hash=frag.evidence_span_hash,
                    source_event_id=frag.event_id,
                    supporting_event_ids=[frag.event_id],
                    origin=frag.origin,
                    trust=frag.trust,
                    precondition=frag.precondition,
                    touched_files=frag.touched_files,
                    git_head_sha=frag.git_head_sha,
                    status="active",
                    _tokens=frag_tokens,
                    _numbers=frag_numbers,
                    _negated=frag_negated,
                )
            )
            op_counts["APPEND"] += 1
            decisions.append(
                ConsolidationDecision(
                    fragment_id=frag.fragment_id,
                    event_id=frag.event_id,
                    repo_scope=frag.repo_scope,
                    op="APPEND",
                    claim_id=new_claim_id,
                    target_claim_id=None,
                    reason="new_active_claim",
                )
            )

        # 5. Emit Obsidian-ready OKF v0.3 proposals (flat `<topic>.md` when <30 active claims,
        #    two-level `<topic>/index.md` + `<topic>/<subtopic>.md` SPLIT when >=30) + Root MOC `index.md`!
        proposals_dir = resolved_repo / "proposals"
        proposals_dir.mkdir(parents=True, exist_ok=True)
        generated_at = datetime.now(UTC).isoformat()
        proposal_paths: list[str] = []
        live_rel_paths: set[Path] = set()
        all_topic_slugs = {t for t, cs in claims_by_topic.items() if cs}
        moc_entries: list[tuple[str, str, int, str]] = []

        def _claims_fingerprint(page_claims: list[ConsolidatedClaim]) -> str:
            h = hashlib.sha256()
            for c in sorted(page_claims, key=lambda x: x.claim_id):
                h.update(
                    f"{c.claim_id}|{c.status}|{c.summary}|{c.superseded_by}|{c.usage_count}\n".encode()
                )
            return h.hexdigest()[:24]

        def _write_proposal_pair(
            rel_md: Path,
            page_topic: str,
            page_claims: list[ConsolidatedClaim],
            *,
            parent_topic: str | None = None,
        ) -> None:
            md_path = proposals_dir / rel_md
            meta_path = md_path.with_suffix(".proposal.json")
            claims_fp = _claims_fingerprint(page_claims)

            # Incremental sleep optimization: if this topic's claims are unchanged since the
            # last sleep run and its rendered Markdown exists, reuse it with ZERO [writer] LLM calls!
            if md_path.is_file() and meta_path.is_file():
                try:
                    prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if prev_meta.get("claims_fingerprint") == claims_fp:
                        live_rel_paths.add(rel_md)
                        proposal_paths.append(str(md_path))
                        return
                except (OSError, json.JSONDecodeError):
                    pass

            md_content = _render_okf_v03_proposal(
                page_topic,
                page_claims,
                generated_at=generated_at,
                all_topics=all_topic_slugs,
                writer_ep=writer_ep,
                parent_topic=parent_topic,
            )
            md_sha256 = hashlib.sha256(md_content.encode("utf-8")).hexdigest()
            _atomic_write_text(md_path, md_content)
            meta_payload = {
                "schema_version": "okf_proposal_meta/v2",
                "topic": page_topic,
                "parent_topic": parent_topic,
                "claims_fingerprint": claims_fp,
                "repo_tags": sorted({c.repo_scope for c in page_claims if c.repo_scope}),
                "slug": rel_md.stem,
                "generated_at": generated_at,
                "approval_status": "pending_human_review",
                "proposal_md_sha256": md_sha256,
                "claims": [
                    {
                        "claim_id": c.claim_id,
                        "summary": c.summary,
                        "repo_scope": c.repo_scope,
                        "source_event_id": c.source_event_id,
                        "supporting_event_ids": list(c.supporting_event_ids),
                        "evidence_span_hash": c.evidence_span_hash,
                        "status": c.status,
                        "origin": c.origin,
                        "trust": c.trust,
                        "superseded_by": c.superseded_by,
                        "supersede_reason": c.supersede_reason,
                    }
                    for c in page_claims
                ],
            }
            _atomic_write_text(meta_path, json.dumps(meta_payload, indent=2, sort_keys=True) + "\n")
            live_rel_paths.add(rel_md)
            proposal_paths.append(str(md_path))

        bad_subtopic_slugs = frozenset(
            {
                "com",
                "org",
                "net",
                "io",
                "dev",
                "ai",
                "gov",
                "edu",
                "www",
                "http",
                "https",
                "fact",
                "decision",
                "procedure",
                "override",
            }
        )
        url_subtopic_re = re.compile(
            r"(?:^https?://|://|^(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|dev|ai|gov|edu|co|app|xyz)(?:/|$))",
            re.IGNORECASE,
        )

        def _is_valid_subtopic(slug: str) -> bool:
            if not slug or slug in bad_subtopic_slugs:
                return False
            return not slug.isdigit()

        def _derive_subtopic(c: ConsolidatedClaim) -> str:
            comp = c.precondition.path_or_component.strip()
            if comp and comp != "unscoped-component" and not url_subtopic_re.search(comp):
                segments = [seg for seg in comp.strip("/").split("/") if seg]
                if segments:
                    stem = segments[-1].split(".")[0]
                    cand = normalize_topic_slug(stem, fallback="")
                    if _is_valid_subtopic(cand):
                        return cand
                    # Reserved/invalid filename stem (e.g. `connectors/omp/index.ts` -> `omp`)
                    for parent in reversed(segments[:-1]):
                        parent_slug = normalize_topic_slug(parent, fallback="")
                        if _is_valid_subtopic(parent_slug):
                            return parent_slug
            return "general"

        for topic_slug, claims in sorted(claims_by_topic.items()):
            if not claims:
                continue
            topic_registry.register(topic_slug, description=claims[0].summary[:120])
            active_in_topic = [c for c in claims if c.status == "active"]

            if len(active_in_topic) >= SPLIT_ACTIVE_CLAIM_THRESHOLD:
                # Two-level SPLIT: `<topic>/index.md` (Hub MOC) + `<topic>/<subtopic>.md`
                buckets: dict[str, list[ConsolidatedClaim]] = {}
                for c in claims:
                    sub = _derive_subtopic(c)
                    buckets.setdefault(sub, []).append(c)
                # Fold tiny 1-claim buckets into 'general' so we don't emit fragmented 1-line files.
                grouped: dict[str, list[ConsolidatedClaim]] = {}
                for sub, sub_claims in buckets.items():
                    target_sub = sub if len(sub_claims) >= 2 else "general"
                    grouped.setdefault(target_sub, []).extend(sub_claims)

                hub_lines = [
                    "---",
                    'schema: "okf/v0.3"',
                    f"title: {_yaml_scalar(topic_slug)}",
                    f"topic: {_yaml_scalar(topic_slug)}",
                    'kind: "moc"',
                    f"updated_at: {_yaml_scalar(generated_at)}",
                    f"active_claim_count: {len(active_in_topic)}",
                    "tags:",
                    '  - "okf"',
                    '  - "moc"',
                    f"  - {_yaml_scalar(f'topic/{topic_slug}')}",
                    "---",
                    "",
                    f"# {topic_slug}",
                    "",
                    "> Up: [[index|All Topics]]",
                    "",
                    f"This topic grew to {len(active_in_topic)} active conclusions and was automatically split into sub-pages:",
                    "",
                ]
                for sub_slug, sub_claims in sorted(grouped.items()):
                    rel_sub = Path(topic_slug) / f"{sub_slug}.md"
                    _write_proposal_pair(
                        rel_sub, sub_slug, sub_claims, parent_topic=topic_slug
                    )
                    sub_active = sum(1 for x in sub_claims if x.status == "active")
                    hub_lines.append(
                        f"- [[{topic_slug}/{sub_slug}|{sub_slug}]] ({sub_active} active) — "
                        f"{_md_inline_safe(sub_claims[0].summary)[:110]}"
                    )
                hub_lines.append("")
                hub_rel = Path(topic_slug) / "index.md"
                _atomic_write_text(proposals_dir / hub_rel, "\n".join(hub_lines))
                live_rel_paths.add(hub_rel)
                op_counts["SPLIT"] += 1
                moc_entries.append(
                    (
                        topic_slug,
                        f"[[{topic_slug}/index|{topic_slug}]]",
                        len(active_in_topic),
                        _md_inline_safe(claims[0].summary)[:110],
                    )
                )
            else:
                rel_flat = Path(f"{topic_slug}.md")
                _write_proposal_pair(rel_flat, topic_slug, claims)
                moc_entries.append(
                    (
                        topic_slug,
                        f"[[{topic_slug}]]",
                        len(active_in_topic),
                        _md_inline_safe(claims[0].summary)[:110],
                    )
                )

        # Emit Root Obsidian MOC `proposals/index.md` when any topic exists
        if moc_entries:
            root_moc = [
                "---",
                'schema: "okf/v0.3"',
                'title: "Munin Knowledge Index"',
                'kind: "moc"',
                f"updated_at: {_yaml_scalar(generated_at)}",
                f"topic_count: {len(moc_entries)}",
                "tags:",
                '  - "okf"',
                '  - "moc"',
                "---",
                "",
                "# Munin Knowledge Index",
                "",
                "| Topic | Active Claims | Summary |",
                "|---|---:|---|",
            ]
            for _t, link, cnt, desc in moc_entries:
                root_moc.append(f"| {link} | {cnt} | {desc.replace('|', '/')} |")
            root_moc.append("")
            _atomic_write_text(proposals_dir / "index.md", "\n".join(root_moc))
            live_rel_paths.add(Path("index.md"))

        # C1: Remove stale proposals (both flat and split sub-pages) that no longer have live claims.
        for existing_md in sorted(proposals_dir.rglob("*.md")):
            rel = existing_md.relative_to(proposals_dir)
            if rel not in live_rel_paths:
                existing_md.unlink(missing_ok=True)
                existing_md.with_suffix(".proposal.json").unlink(missing_ok=True)

        # Persist updated self-maintained canonical topic registry (`manifests/topics.json`).
        topic_registry.save(resolved_repo)

        # Write decision ledger
        ledger_path = resolved_repo / "manifests" / "consolidation_decisions.jsonl"
        ledger_content = "".join(
            json.dumps(dataclasses.asdict(d), ensure_ascii=False, sort_keys=True) + "\n"
            for d in decisions
        )
        _atomic_write_text(ledger_path, ledger_content)

        total = len(pending)
        ignore_rate = (op_counts["IGNORE"] / total) if total > 0 else 0.0

        return ConsolidationReport(
            fragments_evaluated=total,
            corrupt_records_quarantined=corrupt_count,
            tombstoned_fragments_skipped=tombstoned_count,
            op_counts=op_counts,
            ignore_rate=round(ignore_rate, 4),
            ignore_rate_alert=total > 0 and ignore_rate > 0.85,
            proposal_paths=tuple(proposal_paths),
            decisions=tuple(decisions),
        )


def _promote_frontmatter_status(md_text: str) -> str:
    """Replace `approval_status: pending_human_review` strictly inside the YAML frontmatter."""
    if not md_text.startswith("---\n"):
        raise ProposalVerificationError("Proposal missing YAML frontmatter opening '---'")
    end_idx = md_text.find("\n---\n", 4)
    if end_idx == -1:
        raise ProposalVerificationError("Proposal missing YAML frontmatter closing '---'")
    frontmatter = md_text[:end_idx]
    body = md_text[end_idx:]
    needle = "\napproval_status: pending_human_review"
    if needle not in frontmatter:
        raise ProposalVerificationError(
            "Proposal frontmatter does not have 'approval_status: pending_human_review'"
        )
    new_frontmatter = frontmatter.replace(
        needle, "\napproval_status: human_approved", 1
    )
    if '\nstatus: "proposed"' in new_frontmatter:
        new_frontmatter = new_frontmatter.replace(
            '\nstatus: "proposed"', '\nstatus: "active"', 1
        )
    return new_frontmatter + body


def apply_approved_proposal(
    proposal_path: Path,
    runtime: MuninRuntimeProtocol,
    *,
    canonical_repo_root: Path,
    expected_digest: str | None = None,
    holder_id: str = "local-approver",
) -> int:
    """Explicit human-approval step: verify integrity, promote to `okf/`, and link `claim_sources`."""
    resolved_repo = canonical_repo_root.resolve()
    proposals_dir = (resolved_repo / "proposals").resolve()

    if proposal_path.is_symlink():
        raise ProposalVerificationError("Symlink proposal paths are rejected")
    resolved_proposal = proposal_path.resolve()
    try:
        resolved_proposal.relative_to(proposals_dir)
    except ValueError as exc:
        raise ProposalVerificationError(
            f"Proposal {resolved_proposal} is outside {proposals_dir}"
        ) from exc
    if resolved_proposal.suffix != ".md" or not resolved_proposal.is_file():
        raise ProposalVerificationError(f"Proposal markdown not found: {resolved_proposal}")

    meta_path = resolved_proposal.with_suffix(".proposal.json")
    if meta_path.is_symlink() or not meta_path.is_file():
        raise ProposalVerificationError(f"Proposal metadata sidecar missing: {meta_path}")

    if isinstance(runtime, SqliteMuninRuntime):
        runtime.bind_canonical_repo(resolved_repo)

    tombstones = _load_tombstones(resolved_repo)

    with ConsolidatorLease(resolved_repo, holder_id=holder_id):
        md_text = resolved_proposal.read_text(encoding="utf-8")
        actual_sha = hashlib.sha256(md_text.encode("utf-8")).hexdigest()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if meta.get("approval_status") != "pending_human_review":
            raise ProposalVerificationError("Proposal sidecar is not in pending_human_review status")
        expected_sidecar_sha = meta.get("proposal_md_sha256")
        if expected_sidecar_sha != actual_sha:
            raise ProposalVerificationError(
                "Proposal Markdown digest does not match sidecar (edited or swapped out-of-band)"
            )
        if expected_digest is not None and expected_digest != actual_sha:
            raise ProposalVerificationError(
                f"Proposal digest mismatch: expected {expected_digest}, got {actual_sha}"
            )

        # Verify frontmatter status and redact before promotion
        promoted_md = pre_redact(_promote_frontmatter_status(md_text))

        # Validate & filter claims before linking
        raw_claims = meta.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ProposalVerificationError("Malformed sidecar claims list")

        # Link all non-tombstoned supporting events FIRST, then publish OKF page atomically last (H7).
        linked = 0
        for c in raw_claims:
            claim_id = str(c["claim_id"])
            status = str(c["status"])
            trust_str = str(c.get("trust", "low"))
            origin_str = str(c.get("origin", "external_untrusted"))
            if trust_str == "low" or origin_str in ("external_untrusted", "munin_echo"):
                raise ProposalVerificationError(
                    f"Refusing to promote untrusted claim {claim_id} ({origin_str}/{trust_str})"
                )
            if status not in ("active", "deprecated"):
                raise ProposalVerificationError(f"Invalid claim status {status!r}")
            if claim_id in tombstones:
                continue

            supporting = c.get("supporting_event_ids") or [c["source_event_id"]]
            for ev_id_raw in supporting:
                ev_id = str(ev_id_raw)
                if ev_id in tombstones:
                    continue
                runtime.link_claim_source(
                    ClaimSourceLink(
                        claim_id=claim_id,
                        event_id=ev_id,
                        relation="superseded_by" if status == "deprecated" else "supports",
                        claim_status="deprecated" if status == "deprecated" else "active",
                        superseded_by=str(c["superseded_by"]) if c.get("superseded_by") else None,
                        reason=(
                            pre_redact(str(c["supersede_reason"]))
                            if c.get("supersede_reason")
                            else None
                        ),
                    )
                )
                linked += 1
            if (
                status == "active"
                and isinstance(runtime, SqliteMuninRuntime)
                and c.get("summary")
                and str(c["source_event_id"]) not in tombstones
            ):
                runtime.index_okf_claim(
                    claim_id=claim_id,
                    event_id=str(c["source_event_id"]),
                    topic=str(meta.get("topic", "general")),
                    summary=str(c["summary"]),
                    repo_scope=str(c.get("repo_scope", "unscoped")),
                    origin=cast(Origin, origin_str),
                    trust=cast(Trust, trust_str),
                    status="active",
                )

        okf_dir = resolved_repo / "okf"
        rel_proposal = resolved_proposal.relative_to(proposals_dir)
        dest = okf_dir / rel_proposal
        dest.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(dest, promoted_md)

        # Mark sidecar approved so re-approving the exact same pending proposal is explicit.
        meta["approval_status"] = "human_approved"
        meta["approved_at_utc"] = datetime.now(UTC).isoformat()
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")

        return linked


def promote_all_proposals_to_okf(
    runtime: MuninRuntimeProtocol,
    *,
    canonical_repo_root: Path,
    holder_id: str = "nightly-sleep",
) -> tuple[int, int]:
    """Auto-promote all pending proposals + MOC `index.md` pages into `okf/` for nightly sleep."""
    resolved_repo = canonical_repo_root.resolve()
    proposals_dir = (resolved_repo / "proposals").resolve()
    okf_dir = resolved_repo / "okf"
    okf_dir.mkdir(parents=True, exist_ok=True)

    promoted_pages = 0
    total_linked = 0
    if not proposals_dir.is_dir():
        return 0, 0

    live_rel_md: set[Path] = set()
    for md_path in sorted(proposals_dir.rglob("*.md")):
        if md_path.is_symlink():
            continue
        live_rel_md.add(md_path.relative_to(proposals_dir))

    # Prune stale okf/*.md files no longer present in proposals/ (e.g. old flat <topic>.md after SPLIT).
    for existing_md in sorted(okf_dir.rglob("*.md")):
        if existing_md.is_symlink():
            continue
        if existing_md.relative_to(okf_dir) not in live_rel_md:
            existing_md.unlink(missing_ok=True)
            parent = existing_md.parent
            while parent != okf_dir and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent

    for md_path in sorted(proposals_dir.rglob("*.md")):
        if md_path.is_symlink():
            continue
        rel = md_path.relative_to(proposals_dir)
        meta_path = md_path.with_suffix(".proposal.json")
        if md_path.name == "index.md" and not meta_path.is_file():
            # Copy Root / Topic Hub MOC directly into okf/
            dest = okf_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(dest, pre_redact(md_path.read_text(encoding="utf-8")))
            continue
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("approval_status") != "pending_human_review":
            continue
        linked = apply_approved_proposal(
            md_path,
            runtime,
            canonical_repo_root=resolved_repo,
            holder_id=holder_id,
        )
        promoted_pages += 1
        total_linked += linked

    return promoted_pages, total_linked
