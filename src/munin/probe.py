"""L0 directory builder and per-turn `[decision]`-gated pointer probe for IDE connectors.

Core invariant: NEVER emit concrete facts, code snippets, or schema conclusions into prompts.
Emits ONLY compact navigation pointers (topic slugs, dates, matched terms, event_ids) so host
agents pull details on demand via read-only MCP and verify against live code/DB state.
"""

from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass
from pathlib import Path

from munin.config import LLMEndpointConfig
from munin.contracts import MuninRuntimeProtocol, RecallHit, RecallRequest
from munin.llm_client import LLMClientError, chat_json, systemone_choice
from munin.security import pre_redact
from munin.store import SqliteMuninRuntime
from munin.topics import load_topic_registry

_TRIVIAL_PROMPTS: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "yes",
        "no",
        "y",
        "n",
        "continue",
        "go",
        "go ahead",
        "proceed",
        "done",
        "thanks",
        "thank you",
        "好",
        "好的",
        "可以",
        "继续",
        "行",
        "嗯",
        "谢谢",
        "开始",
    }
)
_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---", re.DOTALL)
_UPDATED_AT_RE = re.compile(r'^updated_at:\s*"?([^"\n]+)"?', re.MULTILINE)
_CLAIM_ID_RE = re.compile(r"^\s*-\s+claim_id:", re.MULTILINE)
_REPO_TAG_RE = re.compile(r'^\s*-\s+"?([^"\n]+)"?', re.MULTILINE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]{3,}|[\u4e00-\u9fff]{2,}")


@dataclass(frozen=True)
class TopicMeta:
    slug: str
    description: str
    updated_at: str
    claim_count: int
    repo_tags: tuple[str, ...]


@dataclass(frozen=True)
class ProbeResult:
    inject: bool
    reason: str
    decision_label: str | None
    decision_confidence: float | None
    pointer_text: str
    candidate_count: int


def parse_okf_frontmatter_meta(md_text: str) -> tuple[str, int, tuple[str, ...]]:
    """Extract (updated_at, claim_count, repo_tags) strictly from YAML frontmatter (never file mtime)."""
    m = _FRONTMATTER_RE.match(md_text)
    if not m:
        return ("unknown", 0, ())
    fm = m.group(1)
    up_m = _UPDATED_AT_RE.search(fm)
    updated_at = up_m.group(1).strip() if up_m else "unknown"
    claim_count = len(_CLAIM_ID_RE.findall(fm))

    repo_tags: list[str] = []
    rt_idx = fm.find("repo_tags:")
    if rt_idx != -1:
        tail = fm[rt_idx + len("repo_tags:") :]
        lines = tail.splitlines()
        for ln in lines[1:]:
            if ln and not ln.startswith((" ", "\t")):
                break
            rm = _REPO_TAG_RE.match(ln)
            if rm:
                repo_tags.append(rm.group(1).strip())
    return (updated_at, claim_count, tuple(repo_tags))


def _extract_yaml_field(block: str, key: str) -> str:
    m = re.search(rf'^\s*(?:-\s+)?{re.escape(key)}:\s*"?([^\n"]+)"?', block, re.MULTILINE)
    return m.group(1).strip().strip('"') if m else ""


def render_compact_okf_reference(
    raw_md: str,
    *,
    topic: str,
    tombstones: set[str] | None = None,
    include_wiki: bool = False,
    max_tokens: int = 1800,
) -> str:
    """Render OKF v0.3 page as a compact 1-line-per-claim AI reference (zero disk migration).

    Preserves on-disk AI-Top YAML + Human-Bottom Obsidian Wiki untouched while cutting MCP
    prompt tokens by ~75-85%. Falls back to Markdown body for hub/MOC pages without `claims:`.
    """
    tomb = tombstones or set()
    updated_at, claim_count, _ = parse_okf_frontmatter_meta(raw_md)
    banner = (
        f"<!-- munin: topic={topic.strip()} updated_at={updated_at} claims={claim_count} | "
        "HISTORICAL SUMMARY: verify against current code/DB before acting -->"
    )

    m = _FRONTMATTER_RE.match(raw_md)
    fm = m.group(1) if m else ""
    wiki_body = raw_md[m.end() :].strip() if m else raw_md.strip()
    if tomb and wiki_body:
        wiki_body = "\n".join(
            ln for ln in wiki_body.splitlines() if not any(tid in ln for tid in tomb)
        ).strip()

    claim_lines: list[str] = []
    claims_idx = fm.find("claims:")
    if claims_idx != -1:
        claims_section = fm[claims_idx + len("claims:") :]
        blocks = re.split(r"\n(?=\s*-\s+claim_id:)", claims_section)
        for blk in blocks:
            if "claim_id:" not in blk:
                continue
            cid = _extract_yaml_field(blk, "claim_id")
            eid = _extract_yaml_field(blk, "source_event_id")
            if (cid and cid in tomb) or (eid and eid in tomb):
                continue
            status = _extract_yaml_field(blk, "status") or "active"
            if status in ("revoked", "deprecated"):
                continue
            kind = _extract_yaml_field(blk, "kind") or "fact"
            trust = _extract_yaml_field(blk, "trust") or "medium"
            sup_cnt = _extract_yaml_field(blk, "supporting_event_count") or "1"
            summary = _extract_yaml_field(blk, "summary")
            quote = _extract_yaml_field(blk, "evidence_quote")
            text_val = summary or quote
            if not text_val:
                continue
            comp_m = re.search(r'component:\s*"?([^"\n,}]+)"?', blk)
            comp = comp_m.group(1).strip().strip('"') if comp_m else ""
            comp_part = f" ({comp})" if comp else ""
            eid_part = f" | event_id: {eid}" if eid else ""
            claim_lines.append(
                f"- [{kind}|{trust}|x{sup_cnt}]{comp_part} {text_val}{eid_part}"
            )

    parts: list[str] = [banner]
    if claim_lines:
        parts.append("\n".join(claim_lines))
        if include_wiki and wiki_body:
            parts.append("---\n" + wiki_body)
    elif wiki_body:
        parts.append(wiki_body)

    rendered = "\n".join(parts)
    # Approximate token cap (~4 chars/token for ASCII, ~1 char/token for CJK; conservative 3.5x)
    max_chars = max(256, int(max_tokens * 3.5))
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars].rstrip() + "\n...[truncated to max_tokens]"
    return rendered


def _scan_okf_topics(canonical_repo_root: Path) -> list[TopicMeta]:
    okf_dir = (canonical_repo_root / "okf").resolve()
    if not okf_dir.is_dir():
        return []
    reg = load_topic_registry(canonical_repo_root)
    metas: list[TopicMeta] = []

    for child in sorted(okf_dir.iterdir()):
        if child.is_symlink():
            continue
        if child.is_file() and child.suffix == ".md" and child.name != "index.md":
            slug = child.stem
            text = child.read_text(encoding="utf-8", errors="replace")
            updated_at, claim_count, repo_tags = parse_okf_frontmatter_meta(text)
            metas.append(
                TopicMeta(
                    slug=slug,
                    description=reg.topics.get(slug, ""),
                    updated_at=updated_at[:10] if updated_at != "unknown" else "unknown",
                    claim_count=claim_count,
                    repo_tags=repo_tags,
                )
            )
        elif child.is_dir():
            hub = child / "index.md"
            if hub.is_file() and not hub.is_symlink():
                slug = child.name
                text = hub.read_text(encoding="utf-8", errors="replace")
                updated_at, claim_count, repo_tags = parse_okf_frontmatter_meta(text)
                metas.append(
                    TopicMeta(
                        slug=slug,
                        description=reg.topics.get(slug, ""),
                        updated_at=updated_at[:10] if updated_at != "unknown" else "unknown",
                        claim_count=claim_count,
                        repo_tags=repo_tags,
                    )
                )
    return metas


def normalize_repo_scope(repo_scope: str | None) -> str | None:
    """Canonical repo_scope matching `ingest_omp._derive_repo_scope` (no leading/trailing '/')."""
    if not repo_scope:
        return None
    cleaned = repo_scope.strip().replace("\\", "/").strip("/")
    return cleaned or None


def _scope_matches(repo_scope: str | None, repo_tags: tuple[str, ...]) -> bool:
    norm = normalize_repo_scope(repo_scope)
    if not norm:
        return False
    norm_low = norm.lower()
    tail = norm_low.rsplit("/", 1)[-1]
    for tag in repo_tags:
        t = (normalize_repo_scope(tag) or "").lower()
        if t in (norm_low, tail) or t.endswith(f"/{tail}"):
            return True
    return False


def build_l0_directory(
    canonical_repo_root: Path | None,
    *,
    repo_scope: str | None = None,
    max_topics: int = 6,
) -> str:
    """Build a <=200-token L0 directory card (topic pointers only, zero concrete facts)."""
    if canonical_repo_root is None or not canonical_repo_root.is_dir():
        return ""
    metas = _scan_okf_topics(canonical_repo_root)
    if not metas:
        return ""

    matched = [m for m in metas if _scope_matches(repo_scope, m.repo_tags)]
    others = [m for m in metas if m not in matched]
    matched.sort(key=lambda m: (m.updated_at, m.claim_count), reverse=True)
    others.sort(key=lambda m: (m.updated_at, m.claim_count), reverse=True)
    selected = (matched + others)[: max(1, min(max_topics, 12))]

    lines = [
        "[Munin L0 Memory Index — pointers only, NOT live ground truth]",
        "Available local memory topics (use munin_read_topic / munin_recall / munin_inspect_raw if relevant; always verify against current code/DB):",
    ]
    for m in selected:
        count_part = f"{m.claim_count} claims, " if m.claim_count > 0 else ""
        lines.append(f"- `{m.slug}` ({count_part}updated {m.updated_at})")
    return "\n".join(lines)


def _is_trivial_prompt(prompt: str) -> bool:
    clean = prompt.strip().lower()
    if len(clean) < 8:
        return True
    return clean in _TRIVIAL_PROMPTS


def _matched_keywords(prompt: str, snippet: str, *, limit: int = 4) -> list[str]:
    p_toks = {t.lower() for t in _TOKEN_RE.findall(prompt)}
    s_low = snippet.lower()
    hits = [t for t in sorted(p_toks) if t in s_low]
    return hits[:limit]


def _classify_pointer_relevance(
    decision_endpoint: LLMEndpointConfig,
    *,
    prompt: str,
    repo_scope: str | None,
    candidate_lines: list[str],
    timeout_seconds: float,
) -> tuple[str, float]:
    ep = dataclasses.replace(decision_endpoint, timeout_seconds=timeout_seconds)
    safe_prompt = pre_redact(prompt)[:400]
    safe_cands = pre_redact("\n".join(candidate_lines))[:900]

    sys_prompt = (
        "You are a strict memory gatekeeper for a Coding Agent. "
        "Decide whether surfacing local memory POINTERS (topic names & event IDs, NOT answers) "
        "will materially help the user's current turn.\n"
        "Choose INJECT only if the user's prompt references project-specific history, prior bugs/decisions, "
        "environment/config conventions, or ongoing work clearly related to the candidates.\n"
        "Choose DROP for generic coding/syntax questions, incidental keyword overlap ('config', 'test', 'error'), "
        "or unrelated topics."
    )
    user_prompt = (
        f"REPO_SCOPE: {repo_scope or '(unspecified)'}\n"
        f"USER_PROMPT: {safe_prompt}\n\n"
        f"MEMORY_CANDIDATES:\n{safe_cands}"
    )

    if ep.api == "systemone":
        return systemone_choice(
            ep,
            state=user_prompt,
            criteria={
                "INJECT": (
                    "User prompt references project-specific history, prior bugs/decisions, "
                    "environment/config conventions, or ongoing work clearly related to the candidates."
                ),
                "DROP": (
                    "Generic coding/syntax question, incidental keyword overlap ('config', 'test', 'error'), "
                    "or unrelated historical topics."
                ),
            },
            question_key="gate",
        )

    parsed = chat_json(
        ep,
        system_prompt=sys_prompt + '\nReturn ONLY JSON: {"choice":"INJECT"|"DROP","confidence":0.0-1.0}',
        user_prompt=user_prompt,
        max_tokens=48,
    )
    if not isinstance(parsed, dict):
        raise LLMClientError("Non-object JSON from decision classifier")
    raw_choice = str(parsed.get("choice", "DROP")).strip().upper()
    choice = "INJECT" if raw_choice == "INJECT" else "DROP"
    raw_conf = parsed.get("confidence", 0.7)
    try:
        conf = float(raw_conf)
    except (TypeError, ValueError):
        conf = 0.7
    return choice, max(0.0, min(1.0, conf))


def _format_pointer_card(
    prompt: str,
    hits: tuple[RecallHit, ...],
    *,
    max_pointers: int,
) -> str:
    lines = [
        "[Munin Turn Pointers — leads only, NOT verified live truth]",
        "Relevant local history detected (call munin_recall / munin_inspect_raw for details; verify against live code/DB):",
    ]
    seen_keys: set[str] = set()
    added = 0
    for h in hits:
        if added >= max_pointers:
            break
        key = h.event_id or h.session_id
        if key in seen_keys:
            continue
        seen_keys.add(key)
        date_str = h.event_ts[:10] if len(h.event_ts) >= 10 else "unknown"
        kws = _matched_keywords(prompt, h.snippet)
        kw_part = f", terms: {', '.join(kws)}" if kws else ""
        stale_part = " [git-stale]" if h.stale_code_warning else ""
        lines.append(
            f"- {date_str} (session `{h.session_id}`{kw_part}){stale_part} → event_id: `{h.event_id}`"
        )
        added += 1
    return "\n".join(lines) if added > 0 else ""


def run_turn_probe(
    runtime: MuninRuntimeProtocol,
    *,
    prompt: str,
    repo_scope: str | None = None,
    current_session_id: str | None = None,
    canonical_repo_root: Path | None = None,
    decision_endpoint: LLMEndpointConfig | None = None,
    decision_timeout_s: float = 1.5,
    min_confidence: float = 0.65,
    max_pointers: int = 3,
) -> ProbeResult:
    """Run fast local FTS5 probe + optional `[decision]` gatekeeper; emit pointer-only card."""
    _ = canonical_repo_root  # Reserved for future OKF topic-index direct boost
    t0 = time.monotonic()
    norm_scope = normalize_repo_scope(repo_scope)

    def _finish(res: ProbeResult) -> ProbeResult:
        if isinstance(runtime, SqliteMuninRuntime):
            runtime.record_telemetry(
                "probe",
                {
                    "inject": res.inject,
                    "reason": res.reason,
                    "decision_label": res.decision_label,
                    "decision_confidence": res.decision_confidence,
                    "candidate_count": res.candidate_count,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                },
                repo_scope=norm_scope,
                session_id=current_session_id,
            )
        return res

    if _is_trivial_prompt(prompt):
        return _finish(ProbeResult(False, "trivial_prompt", None, None, "", 0))

    resp = runtime.recall(
        RecallRequest(
            queries=(prompt[:400],),
            repo_scope=norm_scope,
            current_session_id=current_session_id,
            max_tokens=600,
        )
    )
    if not resp.hits:
        return _finish(ProbeResult(False, "no_fts_hits", None, None, "", 0))

    # recall() returns hits chronologically; sort by relevance rank before selecting top pointers!
    by_relevance = tuple(sorted(resp.hits, key=lambda h: h.rank if h.rank > 0 else 9999))
    top_hits = by_relevance[: max(1, min(max_pointers, 5))]
    cand_lines = [
        f"- [{h.event_ts[:10]}] (session {h.session_id}) {h.snippet[:180].replace(chr(10), ' ')}"
        for h in top_hits
    ]

    if decision_endpoint is not None and decision_endpoint.enabled:
        try:
            choice, conf = _classify_pointer_relevance(
                decision_endpoint,
                prompt=prompt,
                repo_scope=repo_scope,
                candidate_lines=cand_lines,
                timeout_seconds=decision_timeout_s,
            )
        except LLMClientError:
            # Fail-open fallback: require >=2 distinct matched terms to inject without decision LLM.
            best_overlap = max(len(_matched_keywords(prompt, h.snippet)) for h in top_hits)
            if best_overlap < 2:
                return _finish(
                    ProbeResult(False, "decision_timeout_low_overlap", None, None, "", len(top_hits))
                )
            card = _format_pointer_card(prompt, top_hits, max_pointers=max_pointers)
            return _finish(
                ProbeResult(bool(card), "decision_timeout_fallback", None, None, card, len(top_hits))
            )

        if choice != "INJECT" or conf < min_confidence:
            return _finish(ProbeResult(False, "blocked_by_decision", choice, conf, "", len(top_hits)))

        card = _format_pointer_card(prompt, top_hits, max_pointers=max_pointers)
        return _finish(ProbeResult(bool(card), "approved_by_decision", choice, conf, card, len(top_hits)))

    # No [decision] configured: deterministic lexical overlap threshold (>=2 distinct terms).
    best_overlap = max(len(_matched_keywords(prompt, h.snippet)) for h in top_hits)
    if best_overlap < 2:
        return _finish(ProbeResult(False, "low_lexical_overlap", None, None, "", len(top_hits)))
    card = _format_pointer_card(prompt, top_hits, max_pointers=max_pointers)
    return _finish(ProbeResult(bool(card), "local_fts_threshold", None, None, card, len(top_hits)))
