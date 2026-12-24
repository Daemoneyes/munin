"""Tests for PR #3a: Scoped session_summaries, sessions_fts, tombstone cascade, and rebuild equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from munin.config import LLMEndpointConfig, MuninConfig
from munin.contracts import RawEvent, RecallRequest, SessionSummary, compute_event_id
from munin.extractor import build_scoped_session_summaries, run_phase1_extraction
from munin.mcp_server import TOOL_DEFINITIONS, handle_mcp_request
from munin.store import SqliteMuninRuntime


def _make_event(
    *,
    session_id: str,
    native_id: str,
    seq_no: int,
    repo_scope: str,
    event_ts: str,
    text: str,
) -> RawEvent:
    return RawEvent(
        event_id=compute_event_id("omp", session_id, native_id),
        session_id=session_id,
        user_turn_id=f"turn-{seq_no}",
        seq_no=seq_no,
        machine_id="mac-test",
        repo_scope=repo_scope,
        origin="user_direct",
        trust="high",
        event_ts=event_ts,
        observed_at=event_ts,
        role="user",
        text=text,
        raw_ref=f"raw/{session_id}.jsonl",
    )


def _write_raw_chunk(repo_root: Path, events: list[RawEvent]) -> None:
    raw_dir = repo_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunk = raw_dir / "chunk_001.jsonl"
    lines = [
        json.dumps(
            {
                "event_id": ev.event_id,
                "session_id": ev.session_id,
                "user_turn_id": ev.user_turn_id,
                "seq_no": ev.seq_no,
                "machine_id": ev.machine_id,
                "repo_scope": ev.repo_scope,
                "origin": ev.origin,
                "trust": ev.trust,
                "event_ts": ev.event_ts,
                "observed_at": ev.observed_at,
                "role": ev.role,
                "text": ev.text,
                "raw_ref": ev.raw_ref,
                "touched_files": list(ev.touched_files),
            },
            ensure_ascii=False,
        )
        for ev in events
    ]
    chunk.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_scoped_session_summaries_no_cross_scope_leakage(tmp_path: Path) -> None:
    """One session touching two repos produces two isolated (session_id, repo_scope) summaries."""
    repo = tmp_path / "canonical"
    data_dir = tmp_path / "data"
    ev_alpha = _make_event(
        session_id="sess-multi",
        native_id="1",
        seq_no=1,
        repo_scope="github.com/org/alpha",
        event_ts="2026-12-20T10:00:00Z",
        text="Decided to raise authz-svc Envoy rate limit to 429-safe threshold 5000 rpm.",
    )
    ev_beta = _make_event(
        session_id="sess-multi",
        native_id="2",
        seq_no=2,
        repo_scope="github.com/org/beta",
        event_ts="2026-12-20T10:05:00Z",
        text="Migrated billing ledger to Postgres 17 partitioned table prc_v2.",
    )
    _write_raw_chunk(repo, [ev_alpha, ev_beta])

    rt = SqliteMuninRuntime(data_dir=data_dir)
    try:
        rt.bind_canonical_repo(repo)
        rt.ingest_event(ev_alpha)
        rt.ingest_event(ev_beta)
        run_phase1_extraction(rt, canonical_repo_root=repo, config=MuninConfig())

        alpha_resp = rt.recall(
            RecallRequest(queries=("Envoy rate limit",), repo_scope="github.com/org/alpha")
        )
        assert len(alpha_resp.session_leads) == 1
        assert alpha_resp.session_leads[0].repo_scope == "github.com/org/alpha"
        assert "prc_v2" not in alpha_resp.session_leads[0].summary

        # Beta's terms MUST NOT leak into alpha's repo_scope recall!
        cross_resp = rt.recall(
            RecallRequest(queries=("prc_v2 billing",), repo_scope="github.com/org/alpha")
        )
        assert cross_resp.session_leads == ()
        assert cross_resp.hits == ()
    finally:
        rt.close()


def test_tombstone_cascade_invalidates_summary_and_survives_rebuild(tmp_path: Path) -> None:
    """Revoking a backing event purges its derived session summary immediately AND after rebuild."""
    repo = tmp_path / "canonical"
    data_dir = tmp_path / "data"
    ev1 = _make_event(
        session_id="sess-secret",
        native_id="1",
        seq_no=1,
        repo_scope="github.com/org/app",
        event_ts="2026-12-21T08:00:00Z",
        text="Confirmed secret project codename obsidian-falcon uses custom gateway port 9443.",
    )
    ev2 = _make_event(
        session_id="sess-keep",
        native_id="1",
        seq_no=1,
        repo_scope="github.com/org/app",
        event_ts="2026-12-21T09:00:00Z",
        text="Confirmed healthcheck endpoint /readyz returns 200 on port 8080.",
    )
    _write_raw_chunk(repo, [ev1, ev2])

    rt = SqliteMuninRuntime(data_dir=data_dir)
    try:
        rt.bind_canonical_repo(repo)
        rt.ingest_event(ev1)
        rt.ingest_event(ev2)
        run_phase1_extraction(rt, canonical_repo_root=repo, config=MuninConfig())

        # Before forget: obsidian-falcon is searchable in session_leads
        before = rt.recall(
            RecallRequest(queries=("obsidian-falcon",), repo_scope="github.com/org/app")
        )
        assert len(before.session_leads) == 1
        assert before.session_leads[0].session_id == "sess-secret"

        # Forget backing event_id -> summary MUST vanish immediately from SQLite + sessions_fts
        rt.forget_source(ev1.event_id)
        after = rt.recall(
            RecallRequest(queries=("obsidian-falcon",), repo_scope="github.com/org/app")
        )
        assert after.session_leads == ()
        assert after.hits == ()

        # Rebuild from canonical repo into a brand-new SQLite DB -> revoked summary MUST NOT resurrect,
        # while the surviving session summary MUST restore identically!
        fresh_rt = SqliteMuninRuntime(data_dir=tmp_path / "fresh_data")
        try:
            fresh_rt.rebuild_from_repo(repo)
            rebuilt_revoked = fresh_rt.recall(
                RecallRequest(queries=("obsidian-falcon",), repo_scope="github.com/org/app")
            )
            assert rebuilt_revoked.session_leads == ()

            rebuilt_kept = fresh_rt.recall(
                RecallRequest(queries=("readyz 8080",), repo_scope="github.com/org/app")
            )
            assert len(rebuilt_kept.session_leads) == 1
            assert rebuilt_kept.session_leads[0].session_id == "sess-keep"
        finally:
            fresh_rt.close()
    finally:
        rt.close()


def test_distiller_llm_piggyback_and_graceful_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Distiller accepts both {session_summary, claims} and legacy [...] without extra calls."""
    repo = tmp_path / "canonical"
    ev = _make_event(
        session_id="sess-llm",
        native_id="1",
        seq_no=1,
        repo_scope="github.com/org/svc",
        event_ts="2026-12-22T12:00:00Z",
        text="We switched authz-svc from Redis v6 to Valkey 8 to avoid license drift.",
    )
    _write_raw_chunk(repo, [ev])

    calls: list[int] = []

    def _fake_chat_json(*_args: object, **_kwargs: object) -> dict[str, object]:
        calls.append(1)
        return {
            "session_summary": "Migrated authz-svc caching layer from Redis v6 to Valkey 8.",
            "claims": [
                {
                    "source_event_id": ev.event_id,
                    "topic": "authz-svc",
                    "claim_kind": "override",
                    "summary": "authz-svc switched from Redis v6 to Valkey 8.",
                    "evidence_quote": "switched authz-svc from Redis v6 to Valkey 8",
                    "env_or_branch": "main",
                    "path_or_component": "authz-svc",
                }
            ],
        }

    monkeypatch.setattr("munin.extractor.chat_json", _fake_chat_json)
    cfg = MuninConfig(
        distiller=LLMEndpointConfig(enabled=True, model="test-model", base_url="http://127.0.0.1:9")
    )

    rt = SqliteMuninRuntime(data_dir=tmp_path / "data")
    try:
        rt.bind_canonical_repo(repo)
        rt.ingest_event(ev)
        report = run_phase1_extraction(rt, canonical_repo_root=repo, config=cfg)
        assert report.fragments_emitted == 1
        assert len(calls) == 1  # Strictly zero extra LLM calls!

        resp = rt.recall(RecallRequest(queries=("Valkey caching",), repo_scope="github.com/org/svc"))
        assert len(resp.session_leads) == 1
        assert "Valkey 8" in resp.session_leads[0].summary
    finally:
        rt.close()

    # Legacy fallback check: build_scoped_session_summaries produces clean deterministic summary
    det = build_scoped_session_summaries([ev])
    assert len(det) == 1
    assert det[0].session_id == "sess-llm"
    assert det[0].source_event_ids == (ev.event_id,)


def test_mcp_recall_session_leads_and_session_id_drilldown_keeps_3_tools(tmp_path: Path) -> None:
    """MCP stays strictly at 3 tools while recall exposes session_leads and session_id filtering."""
    assert [t["name"] for t in TOOL_DEFINITIONS] == ["read_topic", "recall", "inspect_raw"]

    rt = SqliteMuninRuntime(data_dir=tmp_path / "data")
    try:
        ev_a = _make_event(
            session_id="sess-A",
            native_id="1",
            seq_no=1,
            repo_scope="github.com/org/repo",
            event_ts="2026-12-20T10:00:00Z",
            text="Fixed Envoy 429 burst in authz-svc by tuning local_ratelimit.",
        )
        ev_b = _make_event(
            session_id="sess-B",
            native_id="1",
            seq_no=1,
            repo_scope="github.com/org/repo",
            event_ts="2026-12-21T10:00:00Z",
            text="Investigated Envoy 429 on mira cluster during load test.",
        )
        rt.ingest_event(ev_a)
        rt.ingest_event(ev_b)
        rt.upsert_session_summary(
            SessionSummary(
                session_id="sess-A",
                repo_scope="github.com/org/repo",
                started_at=ev_a.event_ts,
                ended_at=ev_a.event_ts,
                num_events=1,
                summary="Resolved Envoy 429 burst in authz-svc via local_ratelimit tuning.",
                source_event_ids=(ev_a.event_id,),
            ),
            persist_manifest=False,
        )

        # Call MCP recall narrowed to session_id="sess-A"
        reply = handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {
                        "queries": ["Envoy 429"],
                        "session_id": "sess-A",
                    },
                },
            },
            bound_repo_scope="github.com/org/repo",
        )
        assert reply is not None
        payload = json.loads(reply["result"]["content"][0]["text"])
        assert [h["session_id"] for h in payload["hits"]] == ["sess-A"]
        assert len(payload["session_leads"]) == 1
        assert payload["session_leads"][0]["session_id"] == "sess-A"
    finally:
        rt.close()
