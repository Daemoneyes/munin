"""SQLite3 + FTS5 local runtime implementing MuninRuntimeProtocol (MVP-1)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import weakref
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self, cast

from munin.config import EmbeddingConfig, RecallConfig
from munin.contracts import (
    TRUST_RANK,
    ClaimSourceLink,
    ClaimStatus,
    InspectAvailability,
    InspectResponse,
    MatchTier,
    Origin,
    RawEvent,
    RebuildReport,
    RecallHit,
    RecallRequest,
    RecallResponse,
    SessionLead,
    SessionSummary,
    Trust,
)
from munin.embeddings import EmbeddingClientError, cosine_top_k, embed_texts
from munin.fts import (
    _EN_STOPWORDS,
    build_relaxed_fts_queries,
    normalize_search_text,
    sanitize_fts_query,
)
from munin.git_stale import check_stale_code
from munin.security import UNTRUSTED_DATA_BANNER, pre_redact, sanitize_utf8, validate_event_id

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runtime_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_events (
    event_id      TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    user_turn_id  TEXT NOT NULL,
    seq_no        INTEGER NOT NULL,
    machine_id    TEXT NOT NULL,
    repo_scope    TEXT NOT NULL,
    git_head_sha  TEXT,
    branch        TEXT,
    worktree_path TEXT,
    touched_files TEXT NOT NULL DEFAULT '[]',
    origin        TEXT NOT NULL,
    trust         TEXT NOT NULL,
    event_ts      TEXT NOT NULL,
    observed_at   TEXT NOT NULL,
    role          TEXT NOT NULL,
    text          TEXT NOT NULL,
    raw_ref       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_raw_events_session_seq ON raw_events(session_id, seq_no);
CREATE INDEX IF NOT EXISTS idx_raw_events_repo_ts ON raw_events(repo_scope, event_ts DESC);

CREATE TABLE IF NOT EXISTS claim_sources (
    claim_id      TEXT NOT NULL,
    event_id      TEXT NOT NULL,
    relation      TEXT NOT NULL,
    claim_status  TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT,
    reason        TEXT,
    PRIMARY KEY (claim_id, event_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_claim_sources_event ON claim_sources(event_id);

CREATE TABLE IF NOT EXISTS check_events (
    check_id      TEXT PRIMARY KEY,
    event_id      TEXT NOT NULL,
    command       TEXT NOT NULL,
    scope         TEXT NOT NULL,
    commit_sha    TEXT,
    env           TEXT,
    exit_code     INTEGER NOT NULL,
    checked_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_docs (
    doc_id        TEXT PRIMARY KEY,
    layer         TEXT NOT NULL,
    origin        TEXT NOT NULL,
    trust         TEXT NOT NULL,
    repo_scope    TEXT NOT NULL,
    session_id    TEXT,
    event_id      TEXT,
    event_ts      TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'active',
    title         TEXT NOT NULL DEFAULT '',
    tags          TEXT NOT NULL DEFAULT '',
    body          TEXT NOT NULL,
    search_text   TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    title, tags, search_text,
    content='memory_docs', content_rowid='rowid',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS memory_docs_ai AFTER INSERT ON memory_docs BEGIN
    INSERT INTO memory_fts(rowid, title, tags, search_text)
    VALUES (new.rowid, new.title, new.tags, new.search_text);
END;
CREATE TRIGGER IF NOT EXISTS memory_docs_ad AFTER DELETE ON memory_docs BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, title, tags, search_text)
    VALUES ('delete', old.rowid, old.title, old.tags, old.search_text);
END;
CREATE TRIGGER IF NOT EXISTS memory_docs_au AFTER UPDATE ON memory_docs BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, title, tags, search_text)
    VALUES ('delete', old.rowid, old.title, old.tags, old.search_text);
    INSERT INTO memory_fts(rowid, title, tags, search_text)
    VALUES (new.rowid, new.title, new.tags, new.search_text);
END;

CREATE TABLE IF NOT EXISTS skill_docs (
    skill_id       TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    path           TEXT NOT NULL,
    repo_scopes    TEXT NOT NULL DEFAULT '["*"]',
    os_scopes      TEXT NOT NULL DEFAULT '["*"]',
    required_tools TEXT NOT NULL DEFAULT '[]',
    description    TEXT NOT NULL,
    search_text    TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS skill_fts USING fts5(
    name, description, search_text,
    content='skill_docs', content_rowid='rowid',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS skill_docs_ai AFTER INSERT ON skill_docs BEGIN
    INSERT INTO skill_fts(rowid, name, description, search_text)
    VALUES (new.rowid, new.name, new.description, new.search_text);
END;
CREATE TRIGGER IF NOT EXISTS skill_docs_ad AFTER DELETE ON skill_docs BEGIN
    INSERT INTO skill_fts(skill_fts, rowid, name, description, search_text)
    VALUES ('delete', old.rowid, old.name, old.description, old.search_text);
END;
CREATE TRIGGER IF NOT EXISTS skill_docs_au AFTER UPDATE ON skill_docs BEGIN
    INSERT INTO skill_fts(skill_fts, rowid, name, description, search_text)
    VALUES ('delete', old.rowid, old.name, old.description, old.search_text);
    INSERT INTO skill_fts(rowid, name, description, search_text)
    VALUES (new.rowid, new.name, new.description, new.search_text);
END;

CREATE TABLE IF NOT EXISTS session_summaries (
    session_id       TEXT NOT NULL,
    repo_scope       TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    ended_at         TEXT NOT NULL,
    num_events       INTEGER NOT NULL,
    summary          TEXT NOT NULL,
    search_text      TEXT NOT NULL,
    source_event_ids TEXT NOT NULL DEFAULT '[]',
    source_hash      TEXT NOT NULL DEFAULT '',
    updated_at       TEXT NOT NULL,
    PRIMARY KEY (session_id, repo_scope)
);
CREATE INDEX IF NOT EXISTS idx_session_summaries_repo_end
    ON session_summaries(repo_scope, ended_at DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
    summary, search_text,
    content='session_summaries', content_rowid='rowid',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS session_summaries_ai AFTER INSERT ON session_summaries BEGIN
    INSERT INTO sessions_fts(rowid, summary, search_text)
    VALUES (new.rowid, new.summary, new.search_text);
END;
CREATE TRIGGER IF NOT EXISTS session_summaries_ad AFTER DELETE ON session_summaries BEGIN
    INSERT INTO sessions_fts(sessions_fts, rowid, summary, search_text)
    VALUES ('delete', old.rowid, old.summary, old.search_text);
END;
CREATE TRIGGER IF NOT EXISTS session_summaries_au AFTER UPDATE ON session_summaries BEGIN
    INSERT INTO sessions_fts(sessions_fts, rowid, summary, search_text)
    VALUES ('delete', old.rowid, old.summary, old.search_text);
    INSERT INTO sessions_fts(rowid, summary, search_text)
    VALUES (new.rowid, new.summary, new.search_text);
END;

CREATE TABLE IF NOT EXISTS events_vec (
    event_id      TEXT NOT NULL,
    chunk_ix      INTEGER NOT NULL DEFAULT 0,
    content_hash  TEXT NOT NULL,
    profile_hash  TEXT NOT NULL,
    dims          INTEGER NOT NULL,
    vec           BLOB NOT NULL,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (event_id, chunk_ix)
);
CREATE INDEX IF NOT EXISTS idx_events_vec_profile ON events_vec(profile_hash);

CREATE TABLE IF NOT EXISTS sessions_vec (
    session_id    TEXT NOT NULL,
    repo_scope    TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    profile_hash  TEXT NOT NULL,
    dims          INTEGER NOT NULL,
    vec           BLOB NOT NULL,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (session_id, repo_scope)
);
CREATE INDEX IF NOT EXISTS idx_sessions_vec_profile ON sessions_vec(profile_hash);

CREATE TABLE IF NOT EXISTS telemetry_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    repo_scope    TEXT,
    session_id    TEXT,
    payload_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_recall_telemetry (
    claim_id         TEXT NOT NULL,
    session_id       TEXT NOT NULL,
    repo_scope       TEXT,
    first_recalled_at TEXT NOT NULL,
    last_recalled_at TEXT NOT NULL,
    hit_count        INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (claim_id, session_id)
);
CREATE INDEX IF NOT EXISTS idx_claim_recall_telemetry_claim
    ON claim_recall_telemetry(claim_id);
CREATE INDEX IF NOT EXISTS idx_claim_recall_telemetry_session
    ON claim_recall_telemetry(session_id);
"""

_EXACT_SYMBOL_RE = re.compile(r"[A-Za-z0-9_./:-]*[-_/.:0-9][A-Za-z0-9_./:-]*")

_RRF_K = 60.0
_LEXICAL_BUCKET_LIMIT = 30
_RECENCY_BUCKET_LIMIT = 10
_CJK_CHAR_RE = re.compile(r"[\u3000-\u9fff\uf900-\ufaff]")


def _approx_tokens(text: str) -> int:
    """Estimate tokens accounting for CJK (~1 token/char) and ASCII/Latin (~4 chars/token)."""
    if not text:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk = len(text) - cjk_count
    return max(1, cjk_count + (non_cjk + 3) // 4)


def _extract_centered_snippet(
    text: str,
    query_tokens: set[str],
    *,
    max_chars: int = 1000,
) -> str:
    """Extract a keyword-centered window when a raw turn exceeds `max_chars`."""
    if len(text) <= max_chars:
        return text
    if not query_tokens:
        return text[:max_chars] + "…"

    lower = text.lower()
    best_pos = -1
    best_hits = 0
    # Find candidate positions of matched query tokens and pick the densest window center.
    positions: list[int] = []
    for tok in query_tokens:
        if len(tok) < 2:
            continue
        idx = lower.find(tok)
        if idx != -1:
            positions.append(idx)
    if not positions:
        return text[:max_chars] + "…"

    half = max_chars // 2
    for pos in positions:
        win_start = max(0, pos - half)
        win_end = min(len(text), win_start + max_chars)
        window_low = lower[win_start:win_end]
        hits = sum(1 for tok in query_tokens if len(tok) >= 2 and tok in window_low)
        if hits > best_hits:
            best_hits = hits
            best_pos = pos

    center = best_pos if best_pos != -1 else positions[0]
    start = max(0, center - half)
    end = min(len(text), start + max_chars)
    if end - start < max_chars:
        start = max(0, end - max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _truncate_to_tokens(text: str, max_tokens: int) -> tuple[str, bool]:
    if max_tokens <= 0:
        return "", bool(text)
    if _approx_tokens(text) <= max_tokens:
        return text, False
    # Binary search on character prefix so CJK and ASCII both respect max_tokens accurately.
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _approx_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo], True


def _normalize_utc_ts(ts: str, *, strict: bool = False) -> str:
    """Normalize an RFC 3339 / ISO-8601 timestamp to fixed-precision UTC YYYY-MM-DDTHH:MM:SS.ffffffZ."""
    raw = ts.strip()
    if not raw:
        if strict:
            raise ValueError("empty timestamp")
        return ts
    try:
        iso = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
        dt = datetime.fromisoformat(iso)
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        if strict:
            raise ValueError(f"invalid RFC 3339 timestamp: {ts!r}") from None
        return ts


def _parse_jsonl_chunk(chunk_path: Path) -> list[RawEvent]:
    """Read a JSONL chunk strictly on LF/CRLF boundaries (never splitting on U+2028/U+2029)."""
    parsed: list[RawEvent] = []
    with chunk_path.open("r", encoding="utf-8", newline="") as fh:
        for raw_line in fh:
            stripped = raw_line.rstrip("\r\n").strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise TypeError("JSONL line must be a JSON object")
            parsed.append(_parse_event_dict(obj))
    return parsed


def _parse_event_dict(raw: dict[str, Any]) -> RawEvent:
    touched_raw = raw.get("touched_files", ())
    if isinstance(touched_raw, list | tuple):
        touched = tuple(str(x) for x in touched_raw)
    else:
        raise TypeError("touched_files must be a list or tuple")

    return RawEvent(
        event_id=str(raw["event_id"]),
        session_id=str(raw["session_id"]),
        user_turn_id=str(raw["user_turn_id"]),
        seq_no=int(raw["seq_no"]),
        machine_id=str(raw["machine_id"]),
        repo_scope=str(raw["repo_scope"]),
        origin=cast(Origin, raw["origin"]),
        trust=cast(Trust, raw["trust"]),
        event_ts=str(raw["event_ts"]),
        observed_at=str(raw["observed_at"]),
        role=str(raw["role"]),
        text=sanitize_utf8(str(raw["text"])),
        raw_ref=str(raw["raw_ref"]),
        git_head_sha=str(raw["git_head_sha"]) if raw.get("git_head_sha") is not None else None,
        branch=str(raw["branch"]) if raw.get("branch") is not None else None,
        worktree_path=str(raw["worktree_path"]) if raw.get("worktree_path") is not None else None,
        touched_files=touched,
    )


def _append_jsonl_durable(path: Path, line: str) -> None:
    """Append one JSONL record with trailing-newline repair and fsync durability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_leading_nl = False
    if path.is_file() and path.stat().st_size > 0:
        with path.open("rb") as rfh:
            rfh.seek(-1, os.SEEK_END)
            needs_leading_nl = rfh.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if needs_leading_nl:
            fh.write("\n")
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _hit_token_cost(hit: RecallHit) -> int:
    serialized = (
        f"{hit.event_id} {hit.session_id} {hit.user_turn_id} {hit.event_ts} "
        f"{hit.status} {hit.origin} {hit.trust} {hit.raw_ref} "
        f"{hit.superseded_by or ''} {hit.supersede_reason or ''} "
        f"{hit.stale_code_warning or ''} {hit.snippet}"
    )
    return _approx_tokens(serialized)


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    """Deterministic Munin data directory: explicit arg > MUNIN_DATA_DIR > ~/.local/share/munin."""
    if data_dir is not None:
        return data_dir.expanduser().resolve()
    env_dir = os.environ.get("MUNIN_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".local" / "share" / "munin").resolve()


def legacy_data_dir_has_events() -> Path | None:
    """Return legacy `~/.munin/munin.db` ONLY if it contains >=1 ingested raw event."""
    legacy_db = (Path.home() / ".munin" / "munin.db").resolve()
    if not legacy_db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{legacy_db}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT count(*) FROM raw_events").fetchone()
            if row is not None and int(row[0]) > 0:
                return legacy_db
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return None
    return None


class SqliteMuninRuntime:
    """Local SQLite3 FTS5 implementation of MuninRuntimeProtocol."""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        embedding_config: EmbeddingConfig | None = None,
        recall_config: RecallConfig | None = None,
    ) -> None:
        self._data_dir = resolve_data_dir(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir.chmod(0o700)
        self._embedding_config = embedding_config or EmbeddingConfig()
        self._recall_config = recall_config or RecallConfig()
        self._db_path = self._data_dir / "munin.db"
        self._conn = sqlite3.connect(str(self._db_path))
        self._finalizer = weakref.finalize(self, self._conn.close)
        if self._db_path.exists():
            self._db_path.chmod(0o600)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA_SQL)
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(raw_events);").fetchall()
        }
        if "worktree_path" not in cols:
            self._conn.execute("ALTER TABLE raw_events ADD COLUMN worktree_path TEXT;")
        self._conn.commit()

    def set_embedding_config(self, cfg: EmbeddingConfig) -> None:
        """Attach or update optional local embedding configuration on this runtime."""
        self._embedding_config = cfg

    def set_recall_config(self, cfg: RecallConfig) -> None:
        """Attach or update configurable recall token/snippet budgets on this runtime."""
        self._recall_config = cfg

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def sanitize_fts_query(self, raw_query: str) -> str:
        return sanitize_fts_query(raw_query)

    def normalize_search_text(self, text: str) -> str:
        return normalize_search_text(text)

    def pre_redact(self, text: str) -> str:
        return pre_redact(text)

    def bind_canonical_repo(self, repo_root: Path) -> None:
        """Bind a canonical repo root so tombstones and claim links persist there."""
        self._set_canonical_repo_root(repo_root)
        self._conn.commit()

    def _get_canonical_repo_root(self) -> Path | None:
        row = self._conn.execute(
            "SELECT value FROM runtime_meta WHERE key = 'canonical_repo_root';"
        ).fetchone()
        if row is None:
            return None
        return Path(str(row["value"]))

    def _set_canonical_repo_root(self, repo_root: Path) -> None:
        self._conn.execute(
            "INSERT INTO runtime_meta(key, value) VALUES ('canonical_repo_root', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            (str(repo_root.resolve()),),
        )

    def _manifest_paths(self, filename: str, repo_root: Path | None = None) -> list[Path]:
        paths: list[Path] = [self._data_dir / "manifests" / filename]
        bound_root = repo_root or self._get_canonical_repo_root()
        if bound_root is not None:
            repo_manifest = bound_root.resolve() / "manifests" / filename
            if repo_manifest not in paths:
                paths.append(repo_manifest)
        return paths

    def load_tombstones(
        self,
        repo_root: Path | None = None,
        *,
        strict: bool = False,
    ) -> set[str]:
        revoked: set[str] = set()
        for path in self._manifest_paths("tombstones.jsonl", repo_root):
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", newline="") as fh:
                for lineno, raw_line in enumerate(fh, start=1):
                    stripped = raw_line.rstrip("\r\n").strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        if strict:
                            raise ValueError(
                                f"malformed tombstone record in {path}:{lineno}"
                            ) from exc
                        continue
                    if not isinstance(obj, dict):
                        if strict:
                            raise ValueError(f"malformed tombstone object in {path}:{lineno}")
                        continue
                    if isinstance(obj.get("target_id"), str):
                        revoked.add(obj["target_id"])
                    related = obj.get("revoked_event_ids")
                    if isinstance(related, list):
                        for eid in related:
                            if isinstance(eid, str):
                                revoked.add(eid)
        return revoked

    def _ingest_event_in_tx(self, event: RawEvent, tombstones: set[str]) -> bool:
        if event.event_id in tombstones or event.session_id in tombstones:
            return False

        redacted_text = pre_redact(event.text)
        redacted_files = tuple(pre_redact(f) for f in event.touched_files)
        touched_json = json.dumps(list(redacted_files), ensure_ascii=False)
        norm_event_ts = _normalize_utc_ts(event.event_ts)

        self._conn.execute(
            """
            INSERT INTO raw_events (
                event_id, session_id, user_turn_id, seq_no, machine_id, repo_scope,
                git_head_sha, branch, worktree_path, touched_files, origin, trust,
                event_ts, observed_at, role, text, raw_ref
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO UPDATE SET
                session_id = excluded.session_id,
                user_turn_id = excluded.user_turn_id,
                seq_no = excluded.seq_no,
                machine_id = excluded.machine_id,
                repo_scope = excluded.repo_scope,
                git_head_sha = excluded.git_head_sha,
                branch = excluded.branch,
                worktree_path = excluded.worktree_path,
                touched_files = excluded.touched_files,
                origin = excluded.origin,
                trust = excluded.trust,
                event_ts = excluded.event_ts,
                observed_at = excluded.observed_at,
                role = excluded.role,
                text = excluded.text,
                raw_ref = excluded.raw_ref;
            """,
            (
                event.event_id,
                event.session_id,
                event.user_turn_id,
                event.seq_no,
                event.machine_id,
                event.repo_scope,
                event.git_head_sha,
                event.branch,
                event.worktree_path,
                touched_json,
                event.origin,
                event.trust,
                event.event_ts,
                event.observed_at,
                event.role,
                redacted_text,
                event.raw_ref,
            ),
        )

        # Anti-echo invariant (SEC-04): munin_echo / trust=none is NEVER indexed into FTS5,
        # and reclassifying an existing event as echo deletes any prior FTS/memory_docs row.
        if event.origin == "munin_echo" or event.trust == "none":
            self._conn.execute("DELETE FROM memory_docs WHERE event_id = ?;", (event.event_id,))
            return True

        tags_str = " ".join(redacted_files)
        search_text = normalize_search_text(f"{redacted_text} {tags_str}")
        doc_id = f"raw:{event.event_id}"
        self._conn.execute(
            """
            INSERT INTO memory_docs (
                doc_id, layer, origin, trust, repo_scope, session_id, event_id,
                event_ts, status, title, tags, body, search_text
            ) VALUES (?, 'raw_turn', ?, ?, ?, ?, ?, ?, 'active', '', ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                origin = excluded.origin,
                trust = excluded.trust,
                repo_scope = excluded.repo_scope,
                session_id = excluded.session_id,
                event_ts = excluded.event_ts,
                tags = excluded.tags,
                body = excluded.body,
                search_text = excluded.search_text;
            """,
            (
                doc_id,
                event.origin,
                event.trust,
                event.repo_scope,
                event.session_id,
                event.event_id,
                norm_event_ts,
                tags_str,
                redacted_text,
                search_text,
            ),
        )
        return True

    def ingest_event(self, event: RawEvent) -> None:
        tombstones = self.load_tombstones()
        self._ingest_event_in_tx(event, tombstones)
        self._conn.commit()

    def replace_session_events(
        self,
        session_id: str,
        machine_id: str,
        events: list[RawEvent],
    ) -> int:
        """Transactionally replace a session's active events in SQLite + FTS5."""
        tombstones = self.load_tombstones()
        live_ids: list[str] = []
        ingested = 0
        try:
            for ev in events:
                if self._ingest_event_in_tx(ev, tombstones):
                    live_ids.append(ev.event_id)
                    ingested += 1
            if live_ids:
                placeholders = ", ".join("?" for _ in live_ids)
                self._conn.execute(
                    "DELETE FROM memory_docs WHERE session_id = ? AND event_id IN ("  # noqa: S608
                    "  SELECT event_id FROM raw_events WHERE session_id = ? AND machine_id = ? "
                    f"  AND event_id NOT IN ({placeholders})"
                    ");",
                    [session_id, session_id, machine_id, *live_ids],
                )
                self._conn.execute(
                    "DELETE FROM raw_events WHERE session_id = ? AND machine_id = ? "  # noqa: S608
                    f"AND event_id NOT IN ({placeholders});",
                    [session_id, machine_id, *live_ids],
                )
            else:
                self._conn.execute(
                    "DELETE FROM memory_docs WHERE session_id = ? AND event_id IN ("
                    "  SELECT event_id FROM raw_events WHERE session_id = ? AND machine_id = ?"
                    ");",
                    (session_id, session_id, machine_id),
                )
                self._conn.execute(
                    "DELETE FROM raw_events WHERE session_id = ? AND machine_id = ?;",
                    (session_id, machine_id),
                )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return ingested

    def _upsert_claim_source_in_tx(self, link: ClaimSourceLink) -> None:
        self._conn.execute(
            """
            INSERT INTO claim_sources (
                claim_id, event_id, relation, claim_status, superseded_by, reason
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(claim_id, event_id, relation) DO UPDATE SET
                claim_status = excluded.claim_status,
                superseded_by = excluded.superseded_by,
                reason = excluded.reason;
            """,
            (
                link.claim_id,
                link.event_id,
                link.relation,
                link.claim_status,
                link.superseded_by,
                link.reason,
            ),
        )
        self._conn.execute(
            "UPDATE memory_docs SET status = ? WHERE event_id = ?;",
            (link.claim_status, link.event_id),
        )

    def index_okf_claim(
        self,
        *,
        claim_id: str,
        event_id: str,
        topic: str,
        summary: str,
        repo_scope: str,
        origin: Origin,
        trust: Trust,
        status: ClaimStatus = "active",
    ) -> None:
        """Index an approved OKF v0.3 claim into `memory_docs` (layer='okf') for FTS5 recall."""
        if origin == "munin_echo" or trust in ("none", "low"):
            return
        tombstones = self.load_tombstones()
        if claim_id in tombstones or event_id in tombstones:
            return
        row = self._conn.execute(
            "SELECT session_id, event_ts FROM raw_events WHERE event_id = ?;",
            (event_id,),
        ).fetchone()
        if row is None:
            return
        redacted_summary = pre_redact(sanitize_utf8(summary))
        redacted_topic = pre_redact(sanitize_utf8(topic))
        search_text = normalize_search_text(f"{redacted_topic} {redacted_summary}")
        doc_id = f"okf:{claim_id}"
        self._conn.execute(
            """
            INSERT INTO memory_docs (
                doc_id, layer, origin, trust, repo_scope, session_id, event_id,
                event_ts, status, title, tags, body, search_text
            ) VALUES (?, 'okf', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                origin = excluded.origin,
                trust = excluded.trust,
                repo_scope = excluded.repo_scope,
                status = excluded.status,
                title = excluded.title,
                tags = excluded.tags,
                body = excluded.body,
                search_text = excluded.search_text;
            """,
            (
                doc_id,
                origin,
                trust,
                pre_redact(sanitize_utf8(repo_scope)),
                str(row["session_id"]),
                event_id,
                str(row["event_ts"]),
                status,
                redacted_topic,
                redacted_topic,
                redacted_summary,
                search_text,
            ),
        )
        self._conn.commit()

    def link_claim_source(self, link: ClaimSourceLink) -> None:
        tombstones = self.load_tombstones()
        if link.claim_id in tombstones or link.event_id in tombstones:
            return
        redacted_reason = pre_redact(link.reason) if link.reason is not None else None
        clean_link = ClaimSourceLink(
            claim_id=link.claim_id,
            event_id=link.event_id,
            relation=link.relation,
            claim_status=link.claim_status,
            superseded_by=link.superseded_by,
            reason=redacted_reason,
        )
        self._upsert_claim_source_in_tx(clean_link)
        self._conn.commit()

        entry = json.dumps(
            {
                "claim_id": clean_link.claim_id,
                "event_id": clean_link.event_id,
                "relation": clean_link.relation,
                "claim_status": clean_link.claim_status,
                "superseded_by": clean_link.superseded_by,
                "reason": clean_link.reason,
            },
            ensure_ascii=False,
        )
        for path in self._manifest_paths("claim_sources.jsonl"):
            _append_jsonl_durable(path, entry)

    def _claim_state_for_event(self, event_id: str) -> tuple[ClaimStatus, str | None, str | None]:
        rows = self._conn.execute(
            """
            SELECT claim_status, superseded_by, reason
            FROM claim_sources
            WHERE event_id = ?;
            """,
            (event_id,),
        ).fetchall()
        if not rows:
            return "active", None, None

        for target_status in ("revoked", "deprecated", "contested", "active"):
            for row in rows:
                if row["claim_status"] == target_status:
                    return (
                        cast(ClaimStatus, row["claim_status"]),
                        str(row["superseded_by"]) if row["superseded_by"] is not None else None,
                        str(row["reason"]) if row["reason"] is not None else None,
                    )
        return "active", None, None

    def _follow_supersede_chain(
        self,
        start_claim_id: str,
        where_sql: str,
        where_params: list[Any],
    ) -> list[str]:
        """Follow multi-hop supersede chain (A -> B -> C) unfiltered, then enforce ACL on terminal events."""
        visited_claims: set[str] = set()
        queue: list[str] = [start_claim_id]
        candidate_terminal_ids: list[str] = []

        while queue:
            cid = queue.pop(0)
            if cid in visited_claims:
                continue
            visited_claims.add(cid)
            rows = self._conn.execute(
                "SELECT event_id, claim_status, superseded_by FROM claim_sources WHERE claim_id = ?;",
                (cid,),
            ).fetchall()
            for row in rows:
                if row["claim_status"] == "deprecated" and row["superseded_by"]:
                    next_cid = str(row["superseded_by"])
                    if next_cid not in visited_claims:
                        queue.append(next_cid)
                elif row["claim_status"] != "revoked":
                    eid = str(row["event_id"])
                    if eid not in candidate_terminal_ids:
                        candidate_terminal_ids.append(eid)

        if not candidate_terminal_ids:
            return []

        placeholders = ", ".join("?" for _ in candidate_terminal_ids)
        sql = (
            "SELECT d.event_id FROM memory_docs d "  # noqa: S608
            f"WHERE d.event_id IN ({placeholders}) AND {where_sql};"
        )
        allowed_rows = self._conn.execute(sql, [*candidate_terminal_ids, *where_params]).fetchall()
        allowed_set = {str(r["event_id"]) for r in allowed_rows}
        return [eid for eid in candidate_terminal_ids if eid in allowed_set]

    def _filter_where(
        self,
        req: RecallRequest,
        *,
        alias: str = "d",
    ) -> tuple[str, list[Any]]:
        clauses = [
            f"{alias}.origin != 'munin_echo'",
            f"{alias}.trust != 'none'",
            f"{alias}.status != 'revoked'",
        ]
        params: list[Any] = []
        if req.repo_scope is not None:
            clauses.append(f"{alias}.repo_scope = ?")
            params.append(req.repo_scope)
        if req.session_id is not None:
            clauses.append(f"{alias}.session_id = ?")
            params.append(req.session_id)
        if req.time_from is not None:
            clauses.append(f"{alias}.event_ts >= ?")
            params.append(_normalize_utc_ts(req.time_from, strict=True))
        if req.time_to is not None:
            clauses.append(f"{alias}.event_ts <= ?")
            params.append(_normalize_utc_ts(req.time_to, strict=True))
        excluded = set(req.exclude_sessions)
        if req.current_session_id:
            excluded.add(req.current_session_id)
        if excluded:
            placeholders = ", ".join("?" for _ in excluded)
            clauses.append(f"{alias}.session_id NOT IN ({placeholders})")
            params.extend(sorted(excluded))
        return " AND ".join(clauses), params

    def _upsert_session_summary_in_tx(
        self,
        summary: SessionSummary,
        tombstones: set[str],
    ) -> bool:
        if summary.session_id in tombstones:
            return False
        if any(eid in tombstones for eid in summary.source_event_ids):
            return False
        clean_summary = sanitize_utf8(pre_redact(summary.summary)).strip()
        if not clean_summary:
            return False
        search_text = normalize_search_text(clean_summary)
        if not search_text:
            return False
        norm_start = _normalize_utc_ts(summary.started_at)
        norm_end = _normalize_utc_ts(summary.ended_at)
        now_utc = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO session_summaries (
                session_id, repo_scope, started_at, ended_at, num_events,
                summary, search_text, source_event_ids, source_hash, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, repo_scope) DO UPDATE SET
                started_at = excluded.started_at,
                ended_at = excluded.ended_at,
                num_events = excluded.num_events,
                summary = excluded.summary,
                search_text = excluded.search_text,
                source_event_ids = excluded.source_event_ids,
                source_hash = excluded.source_hash,
                updated_at = excluded.updated_at;
            """,
            (
                summary.session_id,
                summary.repo_scope,
                norm_start,
                norm_end,
                max(0, int(summary.num_events)),
                clean_summary,
                search_text,
                json.dumps(list(summary.source_event_ids), ensure_ascii=False),
                summary.source_hash,
                now_utc,
            ),
        )
        return True

    def upsert_session_summary(
        self,
        summary: SessionSummary,
        *,
        persist_manifest: bool = True,
    ) -> bool:
        """Upsert a scoped session summary into SQLite + sessions_fts and optionally canonical manifest."""
        tombstones = self.load_tombstones()
        stored = self._upsert_session_summary_in_tx(summary, tombstones)
        self._conn.commit()
        if stored and persist_manifest:
            clean_summary = sanitize_utf8(pre_redact(summary.summary)).strip()
            record = json.dumps(
                {
                    "schema_version": "session_summary/v1",
                    "session_id": summary.session_id,
                    "repo_scope": summary.repo_scope,
                    "started_at": _normalize_utc_ts(summary.started_at),
                    "ended_at": _normalize_utc_ts(summary.ended_at),
                    "num_events": max(0, int(summary.num_events)),
                    "summary": clean_summary,
                    "source_event_ids": list(summary.source_event_ids),
                    "source_hash": summary.source_hash,
                    "updated_at": datetime.now(UTC).isoformat(),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for path in self._manifest_paths("session_summaries.jsonl"):
                _append_jsonl_durable(path, record)
        return stored

    def delete_session_summaries(self, session_id: str) -> None:
        """Remove all scoped summaries for a pruned or revoked session."""
        self._conn.execute(
            "DELETE FROM session_summaries WHERE session_id = ?;",
            (session_id,),
        )
        self._conn.commit()

    def _session_filter_where(self, req: RecallRequest) -> tuple[str, list[Any]]:
        clauses: list[str] = ["1 = 1"]
        params: list[Any] = []
        if req.repo_scope is not None:
            clauses.append("s.repo_scope = ?")
            params.append(req.repo_scope)
        if req.session_id is not None:
            clauses.append("s.session_id = ?")
            params.append(req.session_id)
        if req.time_from is not None:
            clauses.append("s.ended_at >= ?")
            params.append(_normalize_utc_ts(req.time_from, strict=True))
        if req.time_to is not None:
            clauses.append("s.started_at <= ?")
            params.append(_normalize_utc_ts(req.time_to, strict=True))
        excluded = set(req.exclude_sessions)
        if req.current_session_id:
            excluded.add(req.current_session_id)
        if excluded:
            placeholders = ", ".join("?" for _ in excluded)
            clauses.append(f"s.session_id NOT IN ({placeholders})")
            params.extend(sorted(excluded))
        return " AND ".join(clauses), params

    def _browse_session_leads(
        self,
        req: RecallRequest,
        *,
        max_leads: int = 10,
    ) -> tuple[SessionLead, ...]:
        where_sql, params = self._session_filter_where(req)
        rows = self._conn.execute(
            "SELECT s.session_id, s.repo_scope, s.started_at, s.ended_at, "  # noqa: S608
            "       s.num_events, s.summary "
            "FROM session_summaries s "
            f"WHERE {where_sql} "
            "ORDER BY s.ended_at DESC "
            "LIMIT ?;",
            [*params, max_leads],
        ).fetchall()
        return tuple(
            SessionLead(
                session_id=str(row["session_id"]),
                repo_scope=str(row["repo_scope"]),
                started_at=str(row["started_at"]),
                ended_at=str(row["ended_at"]),
                num_events=int(row["num_events"]),
                summary=str(row["summary"]),
                rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        )

    def _recall_session_leads(
        self,
        req: RecallRequest,
        *,
        query_vec: list[float] | None = None,
        max_leads: int = 5,
    ) -> tuple[SessionLead, ...]:
        where_sql, params = self._session_filter_where(req)
        lead_scores: dict[tuple[str, str], float] = {}
        lead_rows: dict[tuple[str, str], sqlite3.Row] = {}
        for q in req.queries:
            if not q.strip():
                continue
            for expr, weight in build_relaxed_fts_queries(q):
                sql = (
                    "SELECT s.session_id, s.repo_scope, s.started_at, s.ended_at, "  # noqa: S608
                    "       s.num_events, s.summary, bm25(sessions_fts) AS bm25_score "
                    "FROM sessions_fts "
                    "JOIN session_summaries s ON s.rowid = sessions_fts.rowid "
                    f"WHERE sessions_fts MATCH ? AND {where_sql} "
                    "ORDER BY bm25_score ASC, s.ended_at DESC "
                    "LIMIT ?;"
                )
                rows = self._conn.execute(sql, [expr, *params, max_leads * 3]).fetchall()
                for idx, row in enumerate(rows, start=1):
                    key = (str(row["session_id"]), str(row["repo_scope"]))
                    lead_scores[key] = lead_scores.get(key, 0.0) + (weight / (_RRF_K + idx))
                    if key not in lead_rows:
                        lead_rows[key] = row
                if len(rows) >= max_leads:
                    break

        # Optional semantic session-vector fusion (sessions_vec) with weighted RRF
        if query_vec is not None and self._embedding_config.enabled:
            prof_hash = self._embedding_config.profile_hash()
            vec_rows = self._conn.execute(
                "SELECT s.session_id, s.repo_scope, s.started_at, s.ended_at, "  # noqa: S608
                "       s.num_events, s.summary, v.vec "
                "FROM sessions_vec v "
                "JOIN session_summaries s "
                "  ON s.session_id = v.session_id AND s.repo_scope = v.repo_scope "
                f"WHERE v.profile_hash = ? AND v.dims = ? AND {where_sql};",
                [prof_hash, self._embedding_config.dimensions, *params],
            ).fetchall()
            if vec_rows:
                row_map: dict[str, sqlite3.Row] = {}
                cands: list[tuple[str, bytes]] = []
                for vr in vec_rows:
                    ckey = f"{vr['session_id']}\x00{vr['repo_scope']}"
                    row_map[ckey] = vr
                    cands.append((ckey, bytes(vr["vec"])))
                top_vec = cosine_top_k(
                    query_vec,
                    cands,
                    dims=self._embedding_config.dimensions,
                    min_similarity=self._embedding_config.min_similarity,
                    top_k=max_leads * 2,
                )
                for vrank, (ckey, _sim) in enumerate(top_vec, start=1):
                    vr = row_map[ckey]
                    key = (str(vr["session_id"]), str(vr["repo_scope"]))
                    lead_scores[key] = lead_scores.get(key, 0.0) + (0.5 / (_RRF_K + vrank))
                    if key not in lead_rows:
                        lead_rows[key] = vr

        ordered = sorted(
            lead_scores.items(),
            key=lambda kv: (kv[1], str(lead_rows[kv[0]]["ended_at"])),
            reverse=True,
        )[:max_leads]
        return tuple(
            SessionLead(
                session_id=str(lead_rows[key]["session_id"]),
                repo_scope=str(lead_rows[key]["repo_scope"]),
                started_at=str(lead_rows[key]["started_at"]),
                ended_at=str(lead_rows[key]["ended_at"]),
                num_events=int(lead_rows[key]["num_events"]),
                summary=str(lead_rows[key]["summary"]),
                rank=rank,
            )
            for rank, (key, _) in enumerate(ordered, start=1)
        )

    def _embed_query_if_enabled(self, queries: tuple[str, ...]) -> list[float] | None:
        if not self._embedding_config.enabled:
            return None
        joined = " ; ".join(q.strip() for q in queries if q.strip())
        if not joined:
            return None
        try:
            vecs = embed_texts([joined], self._embedding_config, is_query=True)
            return vecs[0] if vecs else None
        except EmbeddingClientError:
            return None

    def _recall_event_vectors(
        self,
        query_vec: list[float],
        where_sql: str,
        where_params: list[Any],
        *,
        top_k: int = _LEXICAL_BUCKET_LIMIT,
    ) -> tuple[list[tuple[str, float]], float]:
        """Scan pre-filtered events_vec BLOBs; returns (top_k (event_id, sim), coverage)."""
        prof_hash = self._embedding_config.profile_hash()
        dims = self._embedding_config.dimensions
        rows = self._conn.execute(
            "SELECT v.event_id, v.vec "  # noqa: S608
            "FROM events_vec v "
            "JOIN raw_events d ON d.event_id = v.event_id "
            "WHERE v.profile_hash = ? AND v.dims = ? "
            f"  AND {where_sql.replace('d.status != \'revoked\'', '1 = 1')} "
            "  AND NOT EXISTS ("
            "      SELECT 1 FROM claim_sources c "
            "      WHERE c.event_id = d.event_id AND c.claim_status = 'revoked'"
            "  );",
            [prof_hash, dims, *where_params],
        ).fetchall()
        if not rows:
            return [], 0.0
        indexed_ids = {str(r["event_id"]) for r in rows}
        total_row = self._conn.execute(
            "SELECT COUNT(DISTINCT d.event_id) AS cnt FROM memory_docs d "  # noqa: S608
            f"WHERE {where_sql};",
            where_params,
        ).fetchone()
        total_cnt = int(total_row["cnt"]) if total_row is not None else len(indexed_ids)
        coverage = min(1.0, len(indexed_ids) / max(1, total_cnt))
        cands = [(str(r["event_id"]), bytes(r["vec"])) for r in rows]
        hits = cosine_top_k(
            query_vec,
            cands,
            dims=dims,
            min_similarity=self._embedding_config.min_similarity,
            top_k=top_k,
        )
        return hits, coverage

    def recall(self, req: RecallRequest) -> RecallResponse:
        non_empty_queries = tuple(q for q in req.queries if q.strip())
        if not non_empty_queries:
            # Time-range / session_id browse mode: return recent scoped session_leads cleanly!
            if req.time_from is not None or req.time_to is not None or req.session_id is not None:
                browsed = self._browse_session_leads(req, max_leads=10)
                return RecallResponse(
                    untrusted_data_banner=UNTRUSTED_DATA_BANNER,
                    hits=(),
                    session_leads=browsed,
                    empty_reason=None if browsed else "no_matches",
                )
            return RecallResponse(
                untrusted_data_banner=UNTRUSTED_DATA_BANNER,
                hits=(),
                empty_reason="empty_queries",
            )

        query_vec = self._embed_query_if_enabled(non_empty_queries)
        session_leads = self._recall_session_leads(req, query_vec=query_vec)

        where_sql, where_params = self._filter_where(req, alias="d")
        all_query_tokens: set[str] = set()
        for q in req.queries:
            all_query_tokens.update(
                tok for tok in normalize_search_text(q).split() if tok not in _EN_STOPWORDS
            )

        # Bucket 1: Lexical FTS5 with source-family event_id deduplication (collapsing raw_turn/okf)
        # and capped per-session hits (<=3/session) ordered by BM25 + distinct query-term coverage.
        event_rrf: dict[str, float] = {}
        event_best_lex_weight: dict[str, float] = {}
        for q in req.queries:
            if not q.strip():
                continue
            q_content_tokens = {
                tok for tok in normalize_search_text(q).split() if tok not in _EN_STOPWORDS
            }
            stages = build_relaxed_fts_queries(q)
            # Union across relaxation stages until >=8 distinct sessions are found so a single
            # strict-AND hit in an older session never starves newer/updated partial-match sessions.
            merged_rows: dict[str, tuple[sqlite3.Row, float]] = {}
            seen_stage_sessions: set[str] = set()
            for expr, weight in stages:
                sql = (
                    "WITH fts_hits AS MATERIALIZED ( "  # noqa: S608
                    "  SELECT d.event_id, d.session_id, d.search_text, d.layer, bm25(memory_fts) AS bm25_score "
                    "  FROM memory_fts "
                    "  JOIN memory_docs d ON d.rowid = memory_fts.rowid "
                    f"  WHERE memory_fts MATCH ? AND {where_sql} "
                    "), dedup_ev AS ( "
                    "  SELECT event_id, session_id, "
                    "         MAX(search_text) AS search_text, "
                    "         MIN(bm25_score) AS bm25_score, "
                    "         MAX(CASE WHEN layer = 'okf' THEN 1 ELSE 0 END) AS has_okf "
                    "  FROM fts_hits "
                    "  GROUP BY event_id, session_id "
                    "), ranked AS ( "
                    "  SELECT event_id, session_id, search_text, bm25_score, has_okf, "
                    "         ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY bm25_score ASC) AS sess_rank "
                    "  FROM dedup_ev "
                    ") "
                    "SELECT event_id, session_id, search_text, bm25_score, has_okf, sess_rank "
                    "FROM ranked "
                    "WHERE sess_rank <= 3 "
                    "ORDER BY bm25_score ASC "
                    "LIMIT ?;"
                )
                rows = self._conn.execute(
                    sql, [expr, *where_params, _LEXICAL_BUCKET_LIMIT * 4]
                ).fetchall()
                for row in rows:
                    ev_id = str(row["event_id"])
                    # Prune noisy single-token Stage-3 OR matches (e.g. 'top' in unrelated recipes)
                    # on multi-term queries once we already have stronger matches.
                    if weight < 0.8 and len(q_content_tokens) >= 2:
                        row_toks = set(str(row["search_text"]).split())
                        if len(row_toks & q_content_tokens) < 2 and len(merged_rows) >= 2:
                            continue
                    seen_stage_sessions.add(str(row["session_id"]))
                    if ev_id not in merged_rows:
                        merged_rows[ev_id] = (row, weight)
                    if weight > event_best_lex_weight.get(ev_id, 0.0):
                        event_best_lex_weight[ev_id] = weight
                if len(seen_stage_sessions) >= 8:
                    break

            # Rerank fetched candidates by distinct content-token coverage + BM25 rank + OKF boost
            reranked: list[tuple[float, str, float]] = []
            denom = max(1, len(q_content_tokens))
            for bm25_rank, (row, row_weight) in enumerate(merged_rows.values(), start=1):
                ev_id = str(row["event_id"])
                sess_rank = int(row["sess_rank"])
                has_okf = int(row["has_okf"])
                doc_tokens = set(str(row["search_text"]).split())
                coverage = len(doc_tokens & q_content_tokens) / denom
                dedup_factor = 1.0 if sess_rank == 1 else (0.85 if sess_rank == 2 else 0.70)
                okf_boost = 1.08 if has_okf else 1.0
                combined = (
                    row_weight
                    * dedup_factor
                    * okf_boost
                    * (coverage * 0.70 + (1.0 / (_RRF_K + bm25_rank)) * 18.0)
                )
                reranked.append((combined, ev_id, row_weight))

            reranked.sort(key=lambda x: x[0], reverse=True)
            for final_rank, (score_val, ev_id, row_weight) in enumerate(
                reranked[: _LEXICAL_BUCKET_LIMIT * 2], start=1
            ):
                event_rrf[ev_id] = event_rrf.get(ev_id, 0.0) + score_val + (
                    row_weight / (_RRF_K + final_rank)
                )

        # Bucket 1b: Optional Semantic Vector lane (events_vec) with weighted RRF + coverage damping
        vec_scores: dict[str, float] = {}
        if query_vec is not None and self._embedding_config.enabled:
            vec_hits, coverage = self._recall_event_vectors(
                query_vec, where_sql, where_params, top_k=_LEXICAL_BUCKET_LIMIT
            )
            cov_weight = 0.60 * max(0.25, coverage)
            for vrank, (ev_id, sim) in enumerate(vec_hits, start=1):
                vec_scores[ev_id] = sim
                event_rrf[ev_id] = event_rrf.get(ev_id, 0.0) + (cov_weight / (_RRF_K + vrank))

        merged_ids = [
            ev_id
            for ev_id, _ in sorted(event_rrf.items(), key=lambda kv: kv[1], reverse=True)[
                :_LEXICAL_BUCKET_LIMIT
            ]
        ]

        # Bucket 2: Reserved Same-Repo Recency bucket (only items overlapping query tokens)
        candidate_ids: list[str] = list(merged_ids)
        candidate_set = set(candidate_ids)
        if req.repo_scope is not None and all_query_tokens:
            recency_sql = (
                "SELECT d.event_id, d.search_text "  # noqa: S608
                "FROM memory_docs d "
                f"WHERE {where_sql} "
                "ORDER BY d.event_ts DESC "
                "LIMIT ?;"
            )
            rec_rows = self._conn.execute(
                recency_sql, [*where_params, _RECENCY_BUCKET_LIMIT * 2]
            ).fetchall()
            added_recency = 0
            for row in rec_rows:
                ev_id = str(row["event_id"])
                if ev_id in candidate_set:
                    continue
                doc_tokens = set(str(row["search_text"]).split())
                if doc_tokens & all_query_tokens:
                    candidate_ids.append(ev_id)
                    candidate_set.add(ev_id)
                    event_rrf[ev_id] = event_rrf.get(ev_id, 0.0) + (
                        0.4 / (_RRF_K + added_recency + 1)
                    )
                    added_recency += 1
                    if added_recency >= _RECENCY_BUCKET_LIMIT:
                        break

        # Multi-hop supersede resolution filtered by exact request ACL/time/session predicates
        extra_replacements: list[str] = []
        for ev_id in list(candidate_ids):
            status, sup_by, _ = self._claim_state_for_event(ev_id)
            if status == "deprecated" and sup_by:
                for rep_id in self._follow_supersede_chain(sup_by, where_sql, where_params):
                    if rep_id not in candidate_set:
                        extra_replacements.append(rep_id)
                        candidate_set.add(rep_id)
                        event_rrf[rep_id] = max(
                            event_rrf.get(rep_id, 0.0), event_rrf.get(ev_id, 0.0) + 0.01
                        )
        candidate_ids.extend(extra_replacements)

        if not candidate_ids:
            return RecallResponse(
                untrusted_data_banner=UNTRUSTED_DATA_BANNER,
                hits=(),
                session_leads=session_leads,
                empty_reason=None if session_leads else "no_matches",
            )

        placeholders = ", ".join("?" for _ in candidate_ids)
        raw_rows = self._conn.execute(
            f"SELECT * FROM raw_events WHERE event_id IN ({placeholders});",  # noqa: S608
            candidate_ids,
        ).fetchall()
        row_by_id = {str(r["event_id"]): r for r in raw_rows}

        exact_symbols: set[str] = set()
        for q in non_empty_queries:
            for m in _EXACT_SYMBOL_RE.finditer(q):
                tok = m.group(0).strip(".,:;()[]{}\"'").lower()
                if len(tok) >= 3:
                    exact_symbols.add(tok)

        hit_match_strength: dict[str, tuple[MatchTier, float]] = {}
        scored: list[tuple[float, sqlite3.Row, ClaimStatus, str | None, str | None]] = []
        for ev_id in candidate_ids:
            raw_row = row_by_id.get(ev_id)
            if raw_row is None:
                continue
            # End-to-end repo_scope ACL check on the actual backing raw_event row.
            if req.repo_scope is not None and str(raw_row["repo_scope"]) != req.repo_scope:
                continue
            status, sup_by, reason = self._claim_state_for_event(ev_id)
            if status == "revoked":
                continue

            raw_text_lower = str(raw_row["text"]).lower()
            doc_tokens = set(normalize_search_text(str(raw_row["text"])).split())
            overlap = (
                len(doc_tokens & all_query_tokens) / max(1, len(all_query_tokens))
                if all_query_tokens
                else 0.0
            )
            # Exact-Lane preservation: literal code/symbol matches (e.g. authz-svc, 429, prc_v2)
            # get an explicit floor boost so semantic neighbors never displace exact matches.
            exact_hits = sum(1 for sym in exact_symbols if sym in raw_text_lower)
            exact_bonus = 0.45 * (exact_hits / len(exact_symbols)) if exact_symbols else 0.0
            lex_weight = event_best_lex_weight.get(ev_id, 0.0)
            if exact_hits > 0:
                match_tier: MatchTier = "exact_symbol"
            elif lex_weight >= 0.85:
                match_tier = "strict_and"
            elif lex_weight > 0.0:
                match_tier = "relaxed_or"
            elif ev_id in vec_scores:
                match_tier = "semantic_only"
            else:
                match_tier = "relaxed_or"
            hit_match_strength[ev_id] = (match_tier, round(overlap, 4))
            vec_bonus = 0.25 * vec_scores.get(ev_id, 0.0)
            trust_val = cast(Trust, str(raw_row["trust"]))
            trust_bonus = TRUST_RANK[trust_val] / 3.0
            status_penalty = 0.25 if status == "deprecated" else 0.0
            final_score = (
                event_rrf.get(ev_id, 0.0) * 10.0
                + 0.35 * overlap
                + exact_bonus
                + vec_bonus
                + 0.10 * trust_bonus
                - status_penalty
            )
            scored.append((final_score, raw_row, status, sup_by, reason))

        # Gentle recency tie-breaker ONLY on high-overlap hits (overlap >= 0.4) so single-token
        # incidental matches in recent sessions never outrank strong earlier evidence.
        if len(scored) > 1 and all_query_tokens:
            sorted_ts = sorted({str(item[1]["event_ts"]) for item in scored})
            ts_denom = max(1, len(sorted_ts) - 1)
            ts_rank = {ts: idx / ts_denom for idx, ts in enumerate(sorted_ts)}
            adjusted: list[tuple[float, sqlite3.Row, ClaimStatus, str | None, str | None]] = []
            for sc, r, st, sb, rsn in scored:
                doc_toks = set(normalize_search_text(str(r["text"])).split())
                ov = len(doc_toks & all_query_tokens) / max(1, len(all_query_tokens))
                bonus = 0.03 * ts_rank.get(str(r["event_ts"]), 0.0) if ov >= 0.4 else 0.0
                adjusted.append((sc + bonus, r, st, sb, rsn))
            scored = adjusted

        scored.sort(key=lambda item: item[0], reverse=True)

        # Cross-session diversity: <=2 hits/session in primary pass, hard cap <=3 hits/session
        # overall so one verbose or recent session never floods the token budget.
        primary: list[tuple[float, sqlite3.Row, ClaimStatus, str | None, str | None]] = []
        overflow: list[tuple[float, sqlite3.Row, ClaimStatus, str | None, str | None]] = []
        sess_counts: dict[str, int] = {}
        for item in scored:
            sid = str(item[1]["session_id"])
            cnt = sess_counts.get(sid, 0)
            if cnt < 2:
                primary.append(item)
                sess_counts[sid] = cnt + 1
            elif cnt < 3:
                overflow.append(item)
                sess_counts[sid] = cnt + 1
        scored = primary + overflow

        offset = 0
        if req.cursor is not None:
            try:
                offset = max(0, int(req.cursor))
            except ValueError:
                offset = 0

        paged = scored[offset:]
        selected_hits: list[RecallHit] = []
        used_tokens = _approx_tokens(UNTRUSTED_DATA_BANNER)
        consumed = 0

        for rel_rank, (_, row, status, sup_by, reason) in enumerate(paged, start=offset + 1):
            ev_id = str(row["event_id"])
            raw_text = str(row["text"])
            if status == "deprecated" and not req.include_superseded:
                snippet = f"[Superseded by {sup_by or 'newer claim'}: {reason or 'deprecated'}]"
            else:
                cfg_cap = (
                    req.max_snippet_chars
                    if req.max_snippet_chars is not None
                    else self._recall_config.max_snippet_chars
                )
                per_hit_chars = max(320, min(cfg_cap, req.max_tokens * 3))
                snippet = _extract_centered_snippet(
                    raw_text, all_query_tokens, max_chars=per_hit_chars
                )

            touched = tuple(json.loads(str(row["touched_files"])))
            row_sha = str(row["git_head_sha"]) if row["git_head_sha"] is not None else None
            row_branch = str(row["branch"]) if row["branch"] is not None else None
            row_cols = set(row.keys())
            row_wt = (
                str(row["worktree_path"])
                if "worktree_path" in row_cols and row["worktree_path"] is not None
                else None
            )
            stale_warning = check_stale_code(
                worktree_root=req.worktree_root,
                git_head_sha=row_sha,
                touched_files=touched,
            )

            hit_tier, hit_cov = hit_match_strength.get(ev_id, ("relaxed_or", 0.0))
            hit = RecallHit(
                event_id=ev_id,
                session_id=str(row["session_id"]),
                user_turn_id=str(row["user_turn_id"]),
                event_ts=str(row["event_ts"]),
                status=status,
                origin=cast(Origin, str(row["origin"])),
                trust=cast(Trust, str(row["trust"])),
                snippet=snippet,
                raw_ref=str(row["raw_ref"]),
                superseded_by=sup_by,
                supersede_reason=reason,
                stale_code_warning=stale_warning,
                git_head_sha=row_sha,
                branch=row_branch,
                worktree_path=row_wt,
                rank=rel_rank,
                match_tier=hit_tier,
                query_term_coverage=hit_cov,
            )
            hit_tokens = _hit_token_cost(hit)
            if selected_hits and used_tokens + hit_tokens > req.max_tokens:
                break
            if not selected_hits and used_tokens + hit_tokens > req.max_tokens:
                overhead = hit_tokens - _approx_tokens(snippet)
                remaining = max(16, req.max_tokens - used_tokens - overhead)
                truncated_snippet, _ = _truncate_to_tokens(snippet, remaining)
                hit = RecallHit(
                    event_id=hit.event_id,
                    session_id=hit.session_id,
                    user_turn_id=hit.user_turn_id,
                    event_ts=hit.event_ts,
                    status=hit.status,
                    origin=hit.origin,
                    trust=hit.trust,
                    snippet=truncated_snippet,
                    raw_ref=hit.raw_ref,
                    superseded_by=hit.superseded_by,
                    supersede_reason=hit.supersede_reason,
                    stale_code_warning=hit.stale_code_warning,
                    git_head_sha=hit.git_head_sha,
                    branch=hit.branch,
                    worktree_path=hit.worktree_path,
                    rank=hit.rank,
                    match_tier=hit.match_tier,
                    query_term_coverage=hit.query_term_coverage,
                )
                hit_tokens = _hit_token_cost(hit)

            selected_hits.append(hit)
            used_tokens += hit_tokens
            consumed += 1

        # Preserve relevance rank order (rank=1 first) so top hits are never buried or truncated.
        has_more = (offset + consumed) < len(scored)
        next_cursor = str(offset + consumed) if has_more else None
        stale_status: Literal["checked", "unavailable"] = (
            "checked" if req.worktree_root is not None else "unavailable"
        )

        return RecallResponse(
            untrusted_data_banner=UNTRUSTED_DATA_BANNER,
            hits=tuple(selected_hits),
            session_leads=session_leads,
            has_more=has_more,
            next_cursor=next_cursor,
            empty_reason=None if (selected_hits or session_leads) else "token_budget_exhausted",
            approx_tokens=used_tokens,
            stale_check_status=stale_status,
        )

    def migrate_repo_scopes(self) -> dict[str, int]:
        """Idempotently normalize historical `repo_scope` rows via git `--git-common-dir`.

        1. Existing directories on disk are resolved via `resolve_git_identity`.
        2. Deleted worktree directories are migrated ONLY when an event's recorded `git_head_sha`
           is cryptographically verified (`git cat-file -e`) in a known canonical git repo.
        Original `repo_scope` is preserved in `worktree_path` before updating.
        """
        from munin.repo_identity import commit_exists_in_repo, resolve_git_identity

        distinct_scopes = [
            str(r["repo_scope"])
            for r in self._conn.execute("SELECT DISTINCT repo_scope FROM raw_events;").fetchall()
        ]
        mapping: dict[str, str] = {}
        canonical_git_roots: set[str] = set()

        for scope in distinct_scopes:
            abs_dir = Path("/" + scope)
            if abs_dir.is_dir():
                gid = resolve_git_identity(str(abs_dir), fallback_scope=scope)
                if (Path("/" + gid.repo_scope) / ".git").exists():
                    canonical_git_roots.add(gid.repo_scope)
                if gid.repo_scope != scope:
                    mapping[scope] = gid.repo_scope

        # Commit-verified recovery for already-deleted ephemeral worktrees
        if canonical_git_roots:
            sorted_roots = sorted(canonical_git_roots)
            for scope in distinct_scopes:
                if scope in mapping or Path("/" + scope).is_dir():
                    continue
                sha_row = self._conn.execute(
                    "SELECT git_head_sha FROM raw_events WHERE repo_scope = ? "
                    "AND git_head_sha IS NOT NULL LIMIT 1;",
                    (scope,),
                ).fetchone()
                if sha_row is None or not sha_row["git_head_sha"]:
                    continue
                sha = str(sha_row["git_head_sha"])
                for canon_root in sorted_roots:
                    if commit_exists_in_repo(Path("/" + canon_root), sha):
                        mapping[scope] = canon_root
                        break

        events_updated = 0
        summaries_updated = 0
        if mapping:
            with self._conn:
                for old_scope, new_scope in mapping.items():
                    cur = self._conn.execute(
                        "UPDATE raw_events "
                        "SET worktree_path = COALESCE(worktree_path, repo_scope), "
                        "    repo_scope = ? "
                        "WHERE repo_scope = ?;",
                        (new_scope, old_scope),
                    )
                    events_updated += cur.rowcount
                    self._conn.execute(
                        "UPDATE memory_docs SET repo_scope = ? WHERE repo_scope = ?;",
                        (new_scope, old_scope),
                    )

                    # Migrate session_summaries without violating PK (session_id, repo_scope)
                    rows = self._conn.execute(
                        "SELECT session_id, started_at, ended_at, num_events, summary, "
                        "search_text, source_event_ids, source_hash, updated_at "
                        "FROM session_summaries WHERE repo_scope = ?;",
                        (old_scope,),
                    ).fetchall()
                    for sr in rows:
                        self._conn.execute(
                            "INSERT OR REPLACE INTO session_summaries "
                            "(session_id, repo_scope, started_at, ended_at, num_events, "
                            "summary, search_text, source_event_ids, source_hash, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                            (
                                sr["session_id"],
                                new_scope,
                                sr["started_at"],
                                sr["ended_at"],
                                sr["num_events"],
                                sr["summary"],
                                sr["search_text"],
                                sr["source_event_ids"],
                                sr["source_hash"],
                                sr["updated_at"],
                            ),
                        )
                        self._conn.execute(
                            "DELETE FROM session_summaries WHERE session_id = ? AND repo_scope = ?;",
                            (sr["session_id"], old_scope),
                        )
                        summaries_updated += 1

                    # Migrate sessions_vec keys to match new_scope
                    vrows = self._conn.execute(
                        "SELECT session_id, content_hash, profile_hash, dims, vec, updated_at "
                        "FROM sessions_vec WHERE repo_scope = ?;",
                        (old_scope,),
                    ).fetchall()
                    for vr in vrows:
                        self._conn.execute(
                            "INSERT OR REPLACE INTO sessions_vec "
                            "(session_id, repo_scope, content_hash, profile_hash, dims, vec, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?);",
                            (
                                vr["session_id"],
                                new_scope,
                                vr["content_hash"],
                                vr["profile_hash"],
                                vr["dims"],
                                vr["vec"],
                                vr["updated_at"],
                            ),
                        )
                        self._conn.execute(
                            "DELETE FROM sessions_vec WHERE session_id = ? AND repo_scope = ?;",
                            (vr["session_id"], old_scope),
                        )

        return {
            "scopes_scanned": len(distinct_scopes),
            "scopes_migrated": len(mapping),
            "events_updated": events_updated,
            "summaries_updated": summaries_updated,
        }

    def inspect_raw(
        self,
        event_id: str,
        *,
        allowed_repo_scope: str,
        window_user_turns: int = 1,
        max_tokens: int = 2000,
        include_thinking: bool = False,
    ) -> InspectResponse:
        validate_event_id(event_id)
        target = self._conn.execute(
            "SELECT * FROM raw_events WHERE event_id = ?;",
            (event_id,),
        ).fetchone()
        if target is None:
            return InspectResponse(
                event_id=event_id,
                text_availability="unavailable",
                thinking_availability="unavailable",
                text="",
                thinking=None,
                warnings=("event_not_found",),
            )

        if str(target["repo_scope"]) != allowed_repo_scope:
            # Generic denial: never leak target's actual repo_scope.
            raise PermissionError("repo_scope ACL denied")

        session_id = str(target["session_id"])
        machine_id = str(target["machine_id"])
        target_turn = str(target["user_turn_id"])
        # Enforce repo_scope + machine_id ACL on EVERY row in the surrounding window.
        session_rows = self._conn.execute(
            "SELECT event_id, user_turn_id, role, text FROM raw_events "
            "WHERE session_id = ? AND repo_scope = ? AND machine_id = ? "
            "ORDER BY seq_no ASC;",
            (session_id, allowed_repo_scope, machine_id),
        ).fetchall()

        turn_order: list[str] = []
        for row in session_rows:
            tid = str(row["user_turn_id"])
            if tid not in turn_order:
                turn_order.append(tid)

        if target_turn in turn_order:
            target_turn_idx = turn_order.index(target_turn)
            lo = max(0, target_turn_idx - max(0, window_user_turns))
            hi = min(len(turn_order), target_turn_idx + max(0, window_user_turns) + 1)
            allowed_turns = set(turn_order[lo:hi])
        else:
            target_turn_idx = 0
            allowed_turns = {target_turn}

        window_rows = [row for row in session_rows if str(row["user_turn_id"]) in allowed_turns]

        # Prioritize budget: target event -> same user_turn -> nearest neighbouring turns.
        turn_index_map = {tid: i for i, tid in enumerate(turn_order)}
        priority_indices = sorted(
            range(len(window_rows)),
            key=lambda pos: (
                0 if str(window_rows[pos]["event_id"]) == event_id else 1,
                abs(
                    turn_index_map.get(str(window_rows[pos]["user_turn_id"]), target_turn_idx)
                    - target_turn_idx
                ),
                pos,
            ),
        )

        kept_entries: dict[int, str] = {}
        remaining_tokens = max(1, max_tokens)
        was_truncated = False

        for pos in priority_indices:
            row = window_rows[pos]
            line = f"[{row['role']}] {row['text']}"
            cost = _approx_tokens(line)
            if cost <= remaining_tokens:
                kept_entries[pos] = line
                remaining_tokens -= cost
            elif str(row["event_id"]) == event_id:
                cut_line, _ = _truncate_to_tokens(line, remaining_tokens)
                kept_entries[pos] = cut_line
                remaining_tokens = 0
                was_truncated = True
            else:
                was_truncated = True

        truncated_text = "\n".join(kept_entries[pos] for pos in sorted(kept_entries))
        availability: InspectAvailability = "truncated" if was_truncated else "available"

        warnings: list[str] = [UNTRUSTED_DATA_BANNER]
        if include_thinking:
            warnings.append("thinking_excluded_by_default_policy")

        return InspectResponse(
            event_id=event_id,
            text_availability=availability,
            thinking_availability="unavailable",
            text=truncated_text,
            thinking=None,
            warnings=tuple(warnings),
        )

    def forget_source(self, target_id: str) -> None:
        validate_event_id(target_id)
        # If target_id is a claim_id, also cascade-revoke all backing event_ids.
        claim_rows = self._conn.execute(
            "SELECT event_id FROM claim_sources WHERE claim_id = ?;",
            (target_id,),
        ).fetchall()
        revoked_event_ids = sorted({str(r["event_id"]) for r in claim_rows})

        entry = json.dumps(
            {
                "target_id": target_id,
                "revoked_event_ids": revoked_event_ids,
                "revoked_at": datetime.now(UTC).isoformat(),
            },
            ensure_ascii=False,
        )
        for path in self._manifest_paths("tombstones.jsonl"):
            _append_jsonl_durable(path, entry)

        all_targets = [target_id, *revoked_event_ids]
        placeholders = ", ".join("?" for _ in all_targets)
        self._conn.execute(
            f"DELETE FROM raw_events WHERE event_id IN ({placeholders}) OR session_id = ?;",  # noqa: S608
            [*all_targets, target_id],
        )
        self._conn.execute(
            f"DELETE FROM memory_docs WHERE event_id IN ({placeholders}) OR session_id = ?;",  # noqa: S608
            [*all_targets, target_id],
        )
        self._conn.execute(
            f"UPDATE claim_sources SET claim_status = 'revoked' WHERE event_id IN ({placeholders}) OR claim_id = ?;",  # noqa: S608
            [*all_targets, target_id],
        )
        self._conn.execute(
            f"DELETE FROM events_vec WHERE event_id IN ({placeholders});",  # noqa: S608
            all_targets,
        )
        self._conn.execute(
            "DELETE FROM claim_recall_telemetry WHERE claim_id = ? OR session_id = ?;",
            (target_id, target_id),
        )
        # Cascade-invalidate any derived session_summaries + sessions_vec referencing target_id or revoked events
        # so revoked content can never leak through coarse summaries, sessions_fts, or vector search.
        target_set = set(all_targets)
        summary_rows = self._conn.execute(
            "SELECT session_id, repo_scope, source_event_ids FROM session_summaries;"
        ).fetchall()
        for srow in summary_rows:
            sid = str(srow["session_id"])
            scope = str(srow["repo_scope"])
            try:
                src_ids = json.loads(str(srow["source_event_ids"]))
            except json.JSONDecodeError:
                src_ids = []
            if sid == target_id or (isinstance(src_ids, list) and any(str(x) in target_set for x in src_ids)):
                self._conn.execute(
                    "DELETE FROM session_summaries WHERE session_id = ? AND repo_scope = ?;",
                    (sid, scope),
                )
                self._conn.execute(
                    "DELETE FROM sessions_vec WHERE session_id = ? AND repo_scope = ?;",
                    (sid, scope),
                )
        self._conn.commit()

    def _replay_session_summaries_manifest(
        self,
        repo_root: Path,
        tombstones: set[str],
        restored_event_ids: set[str],
    ) -> None:
        latest: dict[tuple[str, str], SessionSummary] = {}
        for path in self._manifest_paths("session_summaries.jsonl", repo_root):
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", newline="") as fh:
                for raw_line in fh:
                    stripped = raw_line.rstrip("\r\n").strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                        if not isinstance(obj, dict):
                            continue
                        raw_src_ids = obj.get("source_event_ids", [])
                        src_ids = (
                            tuple(str(x) for x in raw_src_ids)
                            if isinstance(raw_src_ids, list)
                            else ()
                        )
                        summary = SessionSummary(
                            session_id=str(obj["session_id"]),
                            repo_scope=str(obj["repo_scope"]),
                            started_at=str(obj["started_at"]),
                            ended_at=str(obj["ended_at"]),
                            num_events=int(obj.get("num_events", len(src_ids))),
                            summary=str(obj["summary"]),
                            source_event_ids=src_ids,
                            source_hash=str(obj.get("source_hash", "")),
                        )
                    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                        continue
                    latest[(summary.session_id, summary.repo_scope)] = summary

        for summary in latest.values():
            if summary.session_id in tombstones:
                continue
            if any(eid in tombstones for eid in summary.source_event_ids):
                continue
            if summary.source_event_ids and any(
                eid not in restored_event_ids for eid in summary.source_event_ids
            ):
                continue
            self._upsert_session_summary_in_tx(summary, tombstones)

    def _replay_claim_sources_manifest(
        self,
        repo_root: Path,
        tombstones: set[str],
        restored_event_ids: set[str],
    ) -> None:
        for path in self._manifest_paths("claim_sources.jsonl", repo_root):
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", newline="") as fh:
                for raw_line in fh:
                    stripped = raw_line.rstrip("\r\n").strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                        if not isinstance(obj, dict):
                            continue
                        link = ClaimSourceLink(
                            claim_id=str(obj["claim_id"]),
                            event_id=str(obj["event_id"]),
                            relation=cast(Any, str(obj["relation"])),
                            claim_status=cast(ClaimStatus, str(obj.get("claim_status", "active"))),
                            superseded_by=(
                                str(obj["superseded_by"])
                                if obj.get("superseded_by") is not None
                                else None
                            ),
                            reason=(
                                pre_redact(str(obj["reason"]))
                                if obj.get("reason") is not None
                                else None
                            ),
                        )
                    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                        continue
                    if link.claim_id in tombstones or link.event_id in tombstones:
                        continue
                    if link.event_id in restored_event_ids:
                        self._upsert_claim_source_in_tx(link)

    def _reindex_okf_pages_in_tx(
        self,
        repo_root: Path,
        tombstones: set[str],
        restored_event_ids: set[str],
    ) -> None:
        """Restore `layer='okf'` FTS5 documents from `<repo_root>/okf/**/*.md` YAML frontmatter."""
        okf_dir = (repo_root / "okf").resolve()
        if not okf_dir.is_dir() or not okf_dir.is_relative_to(repo_root):
            return
        claim_re = re.compile(
            r'-\s+claim_id:\s*"?([^"\n]+)"?.*?'
            r'source_event_id:\s*"?([^"\n]+)"?.*?'
            r'summary:\s*"?([^\n]+)"?',
            re.DOTALL,
        )
        for md_path in sorted(okf_dir.rglob("*.md")):
            if md_path.is_symlink() or md_path.name == "index.md":
                continue
            try:
                text = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not text.startswith("---\n"):
                continue
            end_idx = text.find("\n---", 4)
            if end_idx == -1:
                continue
            fm = text[4:end_idx]
            for m in claim_re.finditer(fm):
                cid = m.group(1).strip().strip('"')
                eid = m.group(2).strip().strip('"')
                summary = m.group(3).strip().strip('"')
                if not cid or not eid or not summary:
                    continue
                if cid in tombstones or eid in tombstones or eid not in restored_event_ids:
                    continue
                row = self._conn.execute(
                    "SELECT session_id, repo_scope, event_ts, origin, trust FROM raw_events WHERE event_id = ?;",
                    (eid,),
                ).fetchone()
                if row is None:
                    continue
                clean_summary = pre_redact(summary)
                norm_summary = normalize_search_text(clean_summary)
                if not norm_summary:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO memory_docs (
                        doc_id, event_id, session_id, repo_scope, layer,
                        event_ts, status, origin, trust, body, search_text
                    ) VALUES (?, ?, ?, ?, 'okf', ?, 'active', ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        event_id = excluded.event_id,
                        session_id = excluded.session_id,
                        repo_scope = excluded.repo_scope,
                        event_ts = excluded.event_ts,
                        body = excluded.body,
                        search_text = excluded.search_text;
                    """,
                    (
                        f"okf:{cid}",
                        eid,
                        str(row["session_id"]),
                        str(row["repo_scope"]),
                        str(row["event_ts"]),
                        str(row["origin"]),
                        str(row["trust"]),
                        clean_summary,
                        norm_summary,
                    ),
                )

    def rebuild_from_repo(self, repo_root: Path) -> RebuildReport:
        resolved_root = repo_root.resolve()
        raw_dir = resolved_root / "raw"
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"canonical raw directory not found: {raw_dir}")

        tombstones = self.load_tombstones(resolved_root, strict=True)
        quarantined: list[str] = []
        seen_event_ids: set[str] = set()
        restored = 0
        duplicates = 0

        try:
            self._set_canonical_repo_root(resolved_root)
            self._conn.execute("DELETE FROM memory_docs;")
            self._conn.execute("DELETE FROM raw_events;")
            self._conn.execute("DELETE FROM claim_sources;")
            self._conn.execute("DELETE FROM session_summaries;")
            self._conn.execute("DELETE FROM events_vec;")
            self._conn.execute("DELETE FROM sessions_vec;")

            for chunk_path in sorted(raw_dir.rglob("*.jsonl")):
                if not chunk_path.is_file():
                    continue
                rel_name = str(chunk_path.relative_to(resolved_root))
                try:
                    parsed_events = _parse_jsonl_chunk(chunk_path)
                    corrupt = False
                except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
                    parsed_events = []
                    corrupt = True

                if corrupt:
                    quarantined.append(rel_name)
                    continue

                for ev in parsed_events:
                    if ev.event_id in tombstones or ev.session_id in tombstones:
                        continue
                    if ev.event_id in seen_event_ids:
                        duplicates += 1
                        continue
                    seen_event_ids.add(ev.event_id)
                    if self._ingest_event_in_tx(ev, tombstones):
                        restored += 1

            self._replay_claim_sources_manifest(resolved_root, tombstones, seen_event_ids)
            self._reindex_okf_pages_in_tx(resolved_root, tombstones, seen_event_ids)
            self._replay_session_summaries_manifest(resolved_root, tombstones, seen_event_ids)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

        return RebuildReport(
            restored_events=restored,
            duplicate_extractions=duplicates,
            quarantined_chunks=tuple(quarantined),
        )

    def record_telemetry(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        repo_scope: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Best-effort, fail-open metadata telemetry (never stores raw prompts or secrets)."""
        try:
            self._conn.execute(
                """
                INSERT INTO telemetry_events (ts, event_type, repo_scope, session_id, payload_json)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    datetime.now(UTC).isoformat(),
                    event_type,
                    repo_scope,
                    session_id,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            self._conn.commit()
        except sqlite3.Error:
            return

    def record_claim_recall_telemetry(
        self,
        event_ids: tuple[str, ...] | list[str],
        *,
        session_id: str | None,
        repo_scope: str | None = None,
    ) -> int:
        """Observe-only, fail-open deduplicated `(claim_id, session_id)` recall telemetry.

        Maps returned `event_id`s to active `claim_sources.claim_id`s and upserts one row per
        `(claim_id, session_id)` pair so repeated recalls in the same session are deduplicated
        while preserving `hit_count` and timestamps for offline analysis. Never alters ranking.
        """
        if not event_ids or not session_id or not session_id.strip():
            return 0
        clean_sid = session_id.strip()
        unique_eids = list(dict.fromkeys(e for e in event_ids if e))
        if not unique_eids:
            return 0
        try:
            placeholders = ", ".join("?" for _ in unique_eids)
            rows = self._conn.execute(
                "SELECT DISTINCT claim_id FROM claim_sources "  # noqa: S608
                f"WHERE event_id IN ({placeholders}) AND claim_status != 'revoked';",
                unique_eids,
            ).fetchall()
            claim_ids = [str(r["claim_id"]) for r in rows if r["claim_id"]]
            if not claim_ids:
                return 0
            now_utc = datetime.now(UTC).isoformat()
            for cid in claim_ids:
                self._conn.execute(
                    """
                    INSERT INTO claim_recall_telemetry (
                        claim_id, session_id, repo_scope, first_recalled_at, last_recalled_at, hit_count
                    ) VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(claim_id, session_id) DO UPDATE SET
                        last_recalled_at = excluded.last_recalled_at,
                        hit_count = claim_recall_telemetry.hit_count + 1,
                        repo_scope = COALESCE(excluded.repo_scope, claim_recall_telemetry.repo_scope);
                    """,
                    (cid, clean_sid, repo_scope, now_utc, now_utc),
                )
            self._conn.commit()
            return len(claim_ids)
        except sqlite3.Error:
            return 0

    def summarize_telemetry(self, *, days: int = 7) -> dict[str, Any]:
        """Aggregate probe funnel, MCP adoption, and ingest health over the last `days` days."""
        from datetime import timedelta

        cutoff = (datetime.now(UTC) - timedelta(days=max(1, days))).isoformat()
        rows = self._conn.execute(
            "SELECT event_type, payload_json FROM telemetry_events WHERE ts >= ? ORDER BY id ASC;",
            (cutoff,),
        ).fetchall()

        def _pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            idx = min(len(s) - 1, max(0, round((len(s) - 1) * p)))
            return round(s[idx], 1)

        p_total = p_trivial = p_no_fts = p_injected = p_approved = p_dropped = p_timeout = 0
        p_lat: list[float] = []

        m_total = m_recalls = m_recall_zero = m_stale_hits = m_acl_denied = 0
        m_by_tool: dict[str, int] = {}
        m_lat: list[float] = []

        i_runs = i_single = i_scanned = i_ingested = i_failed = 0
        i_lat: list[float] = []

        for row in rows:
            etype = str(row["event_type"])
            try:
                pl = json.loads(str(row["payload_json"]))
            except json.JSONDecodeError:
                continue
            if not isinstance(pl, dict):
                continue
            lat = pl.get("latency_ms")
            lat_f = float(lat) if isinstance(lat, int | float) else None

            if etype == "probe":
                p_total += 1
                if lat_f is not None:
                    p_lat.append(lat_f)
                reason = str(pl.get("reason", ""))
                if reason == "trivial_prompt":
                    p_trivial += 1
                elif reason == "no_fts_hits":
                    p_no_fts += 1
                elif reason == "approved_by_decision":
                    p_approved += 1
                elif reason == "blocked_by_decision":
                    p_dropped += 1
                elif reason.startswith("decision_timeout"):
                    p_timeout += 1
                if pl.get("inject") is True:
                    p_injected += 1

            elif etype == "mcp_call":
                m_total += 1
                if lat_f is not None:
                    m_lat.append(lat_f)
                tool = str(pl.get("tool", "unknown"))
                m_by_tool[tool] = m_by_tool.get(tool, 0) + 1
                if pl.get("acl_denied") is True:
                    m_acl_denied += 1
                if tool == "recall":
                    m_recalls += 1
                    hc = pl.get("hit_count", 0)
                    if isinstance(hc, int) and hc == 0:
                        m_recall_zero += 1
                    sw = pl.get("stale_warnings", 0)
                    if isinstance(sw, int):
                        m_stale_hits += sw

            elif etype == "ingest_omp":
                i_runs += 1
                if lat_f is not None:
                    i_lat.append(lat_f)
                if pl.get("single_file") is True:
                    i_single += 1
                i_scanned += int(pl.get("sessions_scanned", 0) or 0)
                i_ingested += int(pl.get("events_ingested", 0) or 0)
                i_failed += int(pl.get("failed_files", 0) or 0)

        claim_stats_row = self._conn.execute(
            """
            SELECT COUNT(*) AS unique_pairs,
                   COUNT(DISTINCT claim_id) AS unique_claims,
                   COUNT(DISTINCT session_id) AS unique_sessions,
                   COALESCE(SUM(hit_count), 0) AS total_hits
            FROM claim_recall_telemetry
            WHERE last_recalled_at >= ?;
            """,
            (cutoff,),
        ).fetchone()
        claim_unique_pairs = int(claim_stats_row["unique_pairs"]) if claim_stats_row is not None else 0
        claim_unique_claims = int(claim_stats_row["unique_claims"]) if claim_stats_row is not None else 0
        claim_unique_sessions = int(claim_stats_row["unique_sessions"]) if claim_stats_row is not None else 0
        claim_total_hits = int(claim_stats_row["total_hits"]) if claim_stats_row is not None else 0

        non_trivial = max(0, p_total - p_trivial)
        fts_hits = max(0, non_trivial - p_no_fts)
        return {
            "window_days": max(1, days),
            "probe": {
                "total": p_total,
                "trivial_skipped": p_trivial,
                "non_trivial": non_trivial,
                "fts_hits": fts_hits,
                "fts_hit_rate": round(fts_hits / non_trivial, 4) if non_trivial else 0.0,
                "injected": p_injected,
                "inject_rate": round(p_injected / non_trivial, 4) if non_trivial else 0.0,
                "decision_approved": p_approved,
                "decision_dropped": p_dropped,
                "decision_timeout": p_timeout,
                "p50_ms": _pct(p_lat, 0.50),
                "p95_ms": _pct(p_lat, 0.95),
            },
            "mcp": {
                "total_calls": m_total,
                "by_tool": dict(sorted(m_by_tool.items())),
                "recall_calls": m_recalls,
                "recall_zero_hit_rate": round(m_recall_zero / m_recalls, 4) if m_recalls else 0.0,
                "stale_warning_hits": m_stale_hits,
                "acl_denied": m_acl_denied,
                "claim_recall_unique_pairs": claim_unique_pairs,
                "claim_recall_unique_claims": claim_unique_claims,
                "claim_recall_unique_sessions": claim_unique_sessions,
                "claim_recall_total_hits": claim_total_hits,
                "p50_ms": _pct(m_lat, 0.50),
                "p95_ms": _pct(m_lat, 0.95),
            },
            "ingest": {
                "runs": i_runs,
                "single_file_runs": i_single,
                "sessions_scanned": i_scanned,
                "events_ingested": i_ingested,
                "failed_files": i_failed,
                "p50_ms": _pct(i_lat, 0.50),
                "p95_ms": _pct(i_lat, 0.95),
            },
        }
