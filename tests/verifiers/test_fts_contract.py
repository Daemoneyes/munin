"""Layer 1 Verifier: SQLite FTS5 trigger sync, special-char sanitizer, subwords, and CJK."""

from __future__ import annotations

import sqlite3

import pytest

from munin.contracts import MuninRuntimeProtocol, RecallRequest
from tests.fixtures.synthetic_omp_sessions import (
    SYNTHETIC_BUCKET_IDS,
    build_synthetic_omp_events,
    build_synthetic_omp_events_by_bucket,
)


def test_synthetic_fixtures_cover_all_7_buckets() -> None:
    by_bucket = build_synthetic_omp_events_by_bucket()
    assert set(by_bucket.keys()) == SYNTHETIC_BUCKET_IDS
    assert all(len(items) >= 1 for items in by_bucket.values())


@pytest.mark.verifier
@pytest.mark.invariant("FTS-01")
@pytest.mark.parametrize(
    ("query", "decoy"),
    [
        ("istio-ingressgateway", "istio-egress-only"),
        ("--no-verify", "--no-cache"),
        ("acme:gateway", "acme:billing"),
        ("a/b-c", "a/x-y"),
        ('quote"test*', "quote other"),
        ("NEAR(a b) ^caret", "a b without operator"),
        ("限流", "限速"),
    ],
)
def test_fts_sanitized_query_matches_exact_row_against_decoy_in_sqlite_fts5(
    runtime: MuninRuntimeProtocol,
    query: str,
    decoy: str,
) -> None:
    sanitized = runtime.sanitize_fts_query(query)
    assert sanitized.strip() != ""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE probe USING fts5(body, tokenize='unicode61');")
        conn.execute("INSERT INTO probe(rowid, body) VALUES (1, ?), (2, ?);", (query, decoy))
        rows = conn.execute(
            "SELECT rowid FROM probe WHERE probe MATCH ? ORDER BY rowid;",
            (sanitized,),
        ).fetchall()
        # Must match row 1 AND exclude decoy row 2 (defeats first-token-only & operator bugs).
        assert [r[0] for r in rows] == [1]
    finally:
        conn.close()


@pytest.mark.verifier
@pytest.mark.invariant("FTS-02")
def test_fts_whole_token_subwords_stemming_and_cjk_bigrams(runtime: MuninRuntimeProtocol) -> None:
    normalized = runtime.normalize_search_text("Fixed getUserById retries in 限流重试风暴")
    tokens = set(normalized.lower().split())
    assert {"get", "user", "by", "id"}.issubset(tokens)
    assert "getuserbyid" in tokens
    assert "retry" in tokens or "retri" in tokens
    assert {"限流", "重试", "风暴"}.issubset(tokens)


@pytest.mark.verifier
@pytest.mark.invariant("FTS-03")
def test_fts_triggers_sync_insert_and_return_exact_event_id(runtime: MuninRuntimeProtocol) -> None:
    events = build_synthetic_omp_events()
    for ev in events:
        runtime.ingest_event(ev)
    resp = runtime.recall(
        RecallRequest(queries=("istio-ingressgateway",), repo_scope="acme/api-gateway")
    )
    hit_ids = {h.event_id for h in resp.hits}
    assert events[0].event_id in hit_ids
