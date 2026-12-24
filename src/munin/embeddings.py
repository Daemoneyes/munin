"""Optional local OpenAI-compatible `/v1/embeddings` client, vector packing, and fast cosine scan."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from munin.config import EmbeddingConfig
from munin.security import pre_redact

if TYPE_CHECKING:
    from munin.store import SqliteMuninRuntime

_np: Any
try:
    _np = importlib.import_module("numpy")
except ImportError:  # pragma: no cover - optional extra
    _np = None


class EmbeddingClientError(RuntimeError):
    """Raised when an embedding endpoint call fails or violates local-only policy."""


def is_loopback_url(url: str) -> bool:
    """Return True strictly for loopback HTTP(S) endpoints (localhost / 127.0.0.1 / ::1)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


class _CircuitBreaker:
    """Short-circuit offline interactive query embeddings for 30s after consecutive failures."""

    def __init__(self, *, threshold: int = 2, cooldown_seconds: float = 30.0) -> None:
        self._threshold = threshold
        self._cooldown = cooldown_seconds
        self._failures = 0
        self._open_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self._open_until

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._open_until = time.monotonic() + self._cooldown


_QUERY_BREAKER = _CircuitBreaker()


def reset_query_circuit_breaker() -> None:
    """Reset the interactive query circuit breaker (used in tests)."""
    _QUERY_BREAKER.record_success()


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def chunk_text_for_embedding(text: str, *, max_chars: int = 2400, max_chunks: int = 4) -> list[str]:
    """Split long redacted text into bounded chunks so long tool outputs are not truncated."""
    clean = pre_redact(text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean) and len(chunks) < max_chunks:
        end = min(len(clean), start + max_chars)
        chunks.append(clean[start:end])
        start = end
    return chunks


def normalize_mrl_vector(raw_vec: Sequence[float], dimensions: int) -> list[float]:
    """Apply Matryoshka (MRL) truncation to `dimensions` and L2 re-normalize to unit length."""
    if len(raw_vec) < dimensions:
        raise EmbeddingClientError(
            f"Embedding vector length {len(raw_vec)} < configured dimensions {dimensions}"
        )
    sliced = [float(x) for x in raw_vec[:dimensions]]
    norm = math.sqrt(sum(x * x for x in sliced))
    if norm <= 1e-12:
        return [0.0] * dimensions
    inv = 1.0 / norm
    return [x * inv for x in sliced]


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes, dims: int) -> tuple[float, ...]:
    return struct.unpack(f"<{dims}f", blob)


def embed_texts(
    texts: Sequence[str],
    cfg: EmbeddingConfig,
    *,
    is_query: bool,
) -> list[list[float]]:
    """Call an OpenAI-compatible `/v1/embeddings` endpoint with redaction, MRL, and L2 norm."""
    if not cfg.enabled:
        raise EmbeddingClientError("Embedding config is disabled")
    if not cfg.allow_remote and not is_loopback_url(cfg.base_url):
        raise EmbeddingClientError(
            f"Refusing non-loopback embedding endpoint {cfg.base_url!r} without allow_remote=true"
        )
    if not texts:
        return []
    if is_query and not _QUERY_BREAKER.allow():
        raise EmbeddingClientError("Embedding query circuit breaker is open")

    prefix = cfg.query_prefix if is_query else cfg.doc_prefix
    prepared = [f"{prefix}{pre_redact(t)}" for t in texts]
    url = f"{cfg.base_url.rstrip('/')}/embeddings"
    headers = {"Content-Type": "application/json"}
    api_key = cfg.resolve_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = json.dumps({"model": cfg.model, "input": prepared}, ensure_ascii=False).encode(
        "utf-8"
    )
    timeout = cfg.query_timeout_seconds if is_query else cfg.index_timeout_seconds
    req = Request(url, data=payload, headers=headers, method="POST")  # noqa: S310
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310
            data: Any = json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        if is_query:
            _QUERY_BREAKER.record_failure()
        raise EmbeddingClientError(f"Embedding request failed: {exc}") from exc

    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != len(texts):
        if is_query:
            _QUERY_BREAKER.record_failure()
        raise EmbeddingClientError("Malformed /v1/embeddings response payload")

    ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
    out: list[list[float]] = []
    for item in ordered:
        raw_emb = item.get("embedding") if isinstance(item, dict) else None
        if not isinstance(raw_emb, list):
            raise EmbeddingClientError("Missing embedding array in response")
        out.append(normalize_mrl_vector(raw_emb, cfg.dimensions))

    if is_query:
        _QUERY_BREAKER.record_success()
    return out


def cosine_top_k(
    query_vec: Sequence[float],
    candidates: Sequence[tuple[str, bytes]],
    *,
    dims: int,
    min_similarity: float,
    top_k: int,
) -> list[tuple[str, float]]:
    """Compute top-K cosine similarities over L2-normalized float32 BLOBs (numpy if available)."""
    if not candidates or top_k <= 0:
        return []
    expected_bytes = dims * 4
    valid: list[tuple[str, bytes]] = [
        (cid, blob) for cid, blob in candidates if len(blob) == expected_bytes
    ]
    if not valid:
        return []

    best_by_id: dict[str, float] = {}
    if _np is not None:
        q = _np.asarray(query_vec, dtype=_np.float32)
        joined = b"".join(blob for _, blob in valid)
        mat = _np.frombuffer(joined, dtype=_np.float32).reshape(len(valid), dims)
        scores = mat @ q
        for (cid, _), raw_score in zip(valid, scores.tolist(), strict=True):
            score = float(raw_score)
            if score >= min_similarity and score > best_by_id.get(cid, -2.0):
                best_by_id[cid] = score
    else:
        fmt = f"<{dims}f"
        for cid, blob in valid:
            vec = struct.unpack(fmt, blob)
            score = sum(a * b for a, b in zip(query_vec, vec, strict=True))
            if score >= min_similarity and score > best_by_id.get(cid, -2.0):
                best_by_id[cid] = score

    ranked = sorted(best_by_id.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_k]


@dataclass(frozen=True, slots=True)
class IndexVecReport:
    """Summary of an incremental `munin index-vec` backfill run."""

    events_indexed: int
    event_chunks_indexed: int
    sessions_indexed: int
    events_skipped: int
    sessions_skipped: int
    stopped_by_time_budget: bool
    profile_hash: str
    elapsed_seconds: float


def run_index_vec(
    runtime: SqliteMuninRuntime,
    cfg: EmbeddingConfig,
    *,
    max_seconds: float | None = None,
    batch_size: int | None = None,
) -> IndexVecReport:
    """Incrementally backfill `events_vec` and `sessions_vec` newest-first with per-batch commits."""
    if not cfg.enabled:
        raise EmbeddingClientError("Embedding config is disabled in config.toml")

    t0 = time.monotonic()
    deadline = (t0 + max_seconds) if (max_seconds is not None and max_seconds > 0) else None
    eff_batch = max(1, batch_size if batch_size is not None else cfg.batch_size)
    prof_hash = cfg.profile_hash()

    events_indexed = 0
    chunks_indexed = 0
    events_skipped = 0
    sessions_indexed = 0
    sessions_skipped = 0
    stopped_by_budget = False

    # 1. Backfill session_summaries -> sessions_vec (newest-first, tiny & high-value)
    existing_sess = {
        (str(r["session_id"]), str(r["repo_scope"])): (
            str(r["content_hash"]),
            str(r["profile_hash"]),
        )
        for r in runtime._conn.execute(
            "SELECT session_id, repo_scope, content_hash, profile_hash FROM sessions_vec;"
        ).fetchall()
    }
    sess_rows = runtime._conn.execute(
        "SELECT session_id, repo_scope, summary FROM session_summaries ORDER BY ended_at DESC;"
    ).fetchall()
    pending_sess: list[tuple[str, str, str, str]] = []
    for row in sess_rows:
        sid = str(row["session_id"])
        scope = str(row["repo_scope"])
        text = pre_redact(str(row["summary"])).strip()
        if not text:
            continue
        chash = content_sha256(text)
        if existing_sess.get((sid, scope)) == (chash, prof_hash):
            sessions_skipped += 1
            continue
        pending_sess.append((sid, scope, text, chash))

    for i in range(0, len(pending_sess), eff_batch):
        if deadline is not None and time.monotonic() >= deadline:
            stopped_by_budget = True
            break
        batch = pending_sess[i : i + eff_batch]
        vecs = embed_texts([item[2] for item in batch], cfg, is_query=False)
        now_utc = datetime.now(UTC).isoformat()
        for (sid, scope, _txt, chash), vec in zip(batch, vecs, strict=True):
            runtime._conn.execute(
                """
                INSERT INTO sessions_vec (
                    session_id, repo_scope, content_hash, profile_hash, dims, vec, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, repo_scope) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    profile_hash = excluded.profile_hash,
                    dims = excluded.dims,
                    vec = excluded.vec,
                    updated_at = excluded.updated_at;
                """,
                (sid, scope, chash, prof_hash, cfg.dimensions, pack_vector(vec), now_utc),
            )
            sessions_indexed += 1
        runtime._conn.commit()

    # 2. Backfill raw_events -> events_vec (newest-first, chunked, crash-resumable per batch)
    existing_ev: dict[str, tuple[str, str]] = {}
    for r in runtime._conn.execute(
        "SELECT event_id, content_hash, profile_hash FROM events_vec WHERE chunk_ix = 0;"
    ).fetchall():
        existing_ev[str(r["event_id"])] = (str(r["content_hash"]), str(r["profile_hash"]))

    ev_rows = runtime._conn.execute(
        """
        SELECT r.event_id, r.text
        FROM raw_events r
        WHERE r.origin != 'munin_echo' AND r.trust != 'none'
          AND NOT EXISTS (
              SELECT 1 FROM claim_sources c
              WHERE c.event_id = r.event_id AND c.claim_status = 'revoked'
          )
        ORDER BY r.event_ts DESC;
        """
    ).fetchall()

    pending_chunks: list[tuple[str, int, str, str]] = []
    pending_ev_ids: set[str] = set()
    for row in ev_rows:
        eid = str(row["event_id"])
        clean = pre_redact(str(row["text"])).strip()
        if len(clean) < 12:
            continue
        chash = content_sha256(clean)
        if existing_ev.get(eid) == (chash, prof_hash):
            events_skipped += 1
            continue
        chunks = chunk_text_for_embedding(clean, max_chars=cfg.max_chunk_chars)
        for cix, ctext in enumerate(chunks):
            pending_chunks.append((eid, cix, ctext, chash))
        pending_ev_ids.add(eid)

    indexed_ev_ids: set[str] = set()
    if not stopped_by_budget:
        for i in range(0, len(pending_chunks), eff_batch):
            if deadline is not None and time.monotonic() >= deadline:
                stopped_by_budget = True
                break
            batch_c = pending_chunks[i : i + eff_batch]
            vecs = embed_texts([item[2] for item in batch_c], cfg, is_query=False)
            now_utc = datetime.now(UTC).isoformat()
            # Clear stale extra chunks on first chunk of an event
            for eid, cix, _txt, _chash in batch_c:
                if cix == 0:
                    runtime._conn.execute("DELETE FROM events_vec WHERE event_id = ?;", (eid,))
            for (eid, cix, _txt, chash), vec in zip(batch_c, vecs, strict=True):
                runtime._conn.execute(
                    """
                    INSERT INTO events_vec (
                        event_id, chunk_ix, content_hash, profile_hash, dims, vec, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id, chunk_ix) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        profile_hash = excluded.profile_hash,
                        dims = excluded.dims,
                        vec = excluded.vec,
                        updated_at = excluded.updated_at;
                    """,
                    (eid, cix, chash, prof_hash, cfg.dimensions, pack_vector(vec), now_utc),
                )
                chunks_indexed += 1
                indexed_ev_ids.add(eid)
            runtime._conn.commit()
    events_indexed = len(indexed_ev_ids)

    return IndexVecReport(
        events_indexed=events_indexed,
        event_chunks_indexed=chunks_indexed,
        sessions_indexed=sessions_indexed,
        events_skipped=events_skipped,
        sessions_skipped=sessions_skipped,
        stopped_by_time_budget=stopped_by_budget,
        profile_hash=prof_hash,
        elapsed_seconds=round(time.monotonic() - t0, 3),
    )
