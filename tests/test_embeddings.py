"""Tests for PR #3b: Local embeddings, MRL 512d, Exact-Lane weighted RRF, time-range browse, and offline degradation."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import override

import pytest

from munin.config import EmbeddingConfig, load_config
from munin.contracts import RawEvent, RecallRequest, SessionSummary, compute_event_id
from munin.embeddings import (
    EmbeddingClientError,
    cosine_top_k,
    embed_texts,
    normalize_mrl_vector,
    pack_vector,
    reset_query_circuit_breaker,
    run_index_vec,
)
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


def _toy_semantic_vector(text: str, dims: int = 128) -> list[float]:
    """Deterministic toy embedding where semantic concepts map onto orthogonal axes."""
    low = text.lower()
    vec = [0.01] * dims
    if any(k in low for k in ("throttle", "rate limit", "429", "quota", "burst", "限流")):
        vec[0] = 1.0
    if any(k in low for k in ("valkey", "redis", "cache", "caching", "缓存")):
        vec[1] = 1.0
    if any(k in low for k in ("postgres", "migration", "partition", "prc_v2", "数据库")):
        vec[2] = 1.0
    if any(k in low for k in ("mlx", "apple silicon", "gemma", "embedding")):
        vec[3] = 1.0
    return vec


class _MockEmbeddingServer:
    """In-process loopback OpenAI `/v1/embeddings` server for deterministic E2E testing."""

    def __init__(self, *, dims: int = 128) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                inputs = body.get("input", [])
                parent.calls.append([str(x) for x in inputs])
                data = [
                    {"index": idx, "embedding": _toy_semantic_vector(str(txt), parent.dims)}
                    for idx, txt in enumerate(inputs)
                ]
                out = json.dumps({"data": data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            @override
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_mrl_normalization_and_remote_endpoint_guard(tmp_path: Path) -> None:
    """MRL truncates + L2-normalizes; non-loopback URLs require explicit allow_remote=true."""
    normed = normalize_mrl_vector([3.0, 4.0, 99.0, 100.0], 2)
    assert pytest.approx(normed[0], abs=1e-6) == 0.6
    assert pytest.approx(normed[1], abs=1e-6) == 0.8

    remote_cfg = EmbeddingConfig(
        enabled=True,
        base_url="https://api.example.com/v1",
        model="embeddinggemma-2",
        dimensions=64,
        allow_remote=False,
    )
    with pytest.raises(EmbeddingClientError, match="non-loopback"):
        embed_texts(["hello"], remote_cfg, is_query=True)

    # Verify TOML parsing of [embedding]
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "[embedding]\nenabled = true\nbase_url = 'http://127.0.0.1:11435/v1'\n"
        "model = 'mlx-community/embeddinggemma-300m-bf16'\ndimensions = 512\n",
        encoding="utf-8",
    )
    loaded = load_config(config_path=cfg_file)
    assert loaded.embedding.enabled is True
    assert loaded.embedding.dimensions == 512
    assert len(loaded.embedding.profile_hash()) == 16


def test_hybrid_semantic_recall_exact_lane_and_tombstone_cascade(tmp_path: Path) -> None:
    """Semantic query with zero lexical overlap hits via events_vec; exact symbol stays #1; forget purges vectors."""
    reset_query_circuit_breaker()
    srv = _MockEmbeddingServer(dims=128)
    cfg = EmbeddingConfig(
        enabled=True,
        base_url=srv.base_url,
        model="embeddinggemma-test",
        dimensions=64,  # MRL truncation from 128 -> 64
        min_similarity=0.5,
    )
    rt = SqliteMuninRuntime(data_dir=tmp_path / "data", embedding_config=cfg)
    try:
        ev_sem = _make_event(
            session_id="sess-rl",
            native_id="1",
            seq_no=1,
            repo_scope="github.com/org/app",
            event_ts="2026-12-20T10:00:00Z",
            text="Gateway raised Envoy 429 burst ceiling on authz-svc.",
        )
        ev_exact = _make_event(
            session_id="sess-db",
            native_id="1",
            seq_no=1,
            repo_scope="github.com/org/app",
            event_ts="2026-12-21T10:00:00Z",
            text="Partitioned billing ledger table prc_v2 on Postgres 17.",
        )
        rt.ingest_event(ev_sem)
        rt.ingest_event(ev_exact)
        rt.upsert_session_summary(
            SessionSummary(
                session_id="sess-rl",
                repo_scope="github.com/org/app",
                started_at=ev_sem.event_ts,
                ended_at=ev_sem.event_ts,
                num_events=1,
                summary="Resolved Envoy 429 burst ceiling on authz-svc.",
                source_event_ids=(ev_sem.event_id,),
            ),
            persist_manifest=False,
        )

        # Backfill vectors (first run indexes, second run is idempotent skip!)
        rep1 = run_index_vec(rt, cfg)
        assert rep1.events_indexed == 2
        assert rep1.sessions_indexed == 1
        rep2 = run_index_vec(rt, cfg)
        assert rep2.events_indexed == 0
        assert rep2.events_skipped == 2
        assert rep2.sessions_skipped == 1

        # 1. Pure semantic query (ZERO lexical token overlap with "Gateway raised Envoy 429...")!
        sem_resp = rt.recall(
            RecallRequest(queries=("quota throttle 限流",), repo_scope="github.com/org/app")
        )
        assert [h.event_id for h in sem_resp.hits] == [ev_sem.event_id]
        assert [s.session_id for s in sem_resp.session_leads] == ["sess-rl"]

        # 2. Exact symbol query MUST keep exact hit #1!
        exact_resp = rt.recall(
            RecallRequest(queries=("prc_v2",), repo_scope="github.com/org/app")
        )
        assert exact_resp.hits[0].event_id == ev_exact.event_id

        # 3. Forget ev_sem -> events_vec AND sessions_vec MUST be purged immediately!
        rt.forget_source(ev_sem.event_id)
        after_forget = rt.recall(
            RecallRequest(queries=("quota throttle 限流",), repo_scope="github.com/org/app")
        )
        assert after_forget.hits == ()
        assert after_forget.session_leads == ()
    finally:
        rt.close()
        srv.close()


def test_offline_embedder_degrades_gracefully_to_fts(tmp_path: Path) -> None:
    """When local embedding server is unreachable, recall fails open to FTS5 without raising."""
    reset_query_circuit_breaker()
    offline_cfg = EmbeddingConfig(
        enabled=True,
        base_url="http://127.0.0.1:1/v1",
        model="offline-model",
        dimensions=64,
        query_timeout_seconds=0.2,
    )
    rt = SqliteMuninRuntime(data_dir=tmp_path / "data", embedding_config=offline_cfg)
    try:
        ev = _make_event(
            session_id="sess-fts",
            native_id="1",
            seq_no=1,
            repo_scope="github.com/org/app",
            event_ts="2026-12-22T10:00:00Z",
            text="Configured Valkey 8 replication timeout on authz-svc.",
        )
        rt.ingest_event(ev)
        resp = rt.recall(RecallRequest(queries=("Valkey 8",), repo_scope="github.com/org/app"))
        assert len(resp.hits) == 1
        assert resp.hits[0].event_id == ev.event_id
    finally:
        rt.close()
        reset_query_circuit_breaker()


def test_time_range_browse_mode_via_mcp_recall_keeps_3_tools(tmp_path: Path) -> None:
    """MCP stays strictly 3 tools and allows queries=[] when browsing by time_from/time_to."""
    assert [t["name"] for t in TOOL_DEFINITIONS] == ["read_topic", "recall", "inspect_raw"]
    rt = SqliteMuninRuntime(data_dir=tmp_path / "data")
    try:
        rt.upsert_session_summary(
            SessionSummary(
                session_id="sess-old",
                repo_scope="github.com/org/app",
                started_at="2026-11-01T10:00:00Z",
                ended_at="2026-11-01T11:00:00Z",
                num_events=3,
                summary="Old November refactor.",
            ),
            persist_manifest=False,
        )
        rt.upsert_session_summary(
            SessionSummary(
                session_id="sess-recent",
                repo_scope="github.com/org/app",
                started_at="2026-12-22T10:00:00Z",
                ended_at="2026-12-22T11:00:00Z",
                num_events=5,
                summary="Recent December MLX EmbeddingGemma setup.",
            ),
            persist_manifest=False,
        )

        reply = handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {
                        "queries": [],
                        "time_from": "2026-12-01T00:00:00Z",
                        "time_to": "2026-12-31T23:59:59Z",
                    },
                },
            },
            bound_repo_scope="github.com/org/app",
        )
        assert reply is not None
        payload = json.loads(reply["result"]["content"][0]["text"])
        assert payload["hits"] == []
        assert [s["session_id"] for s in payload["session_leads"]] == ["sess-recent"]
    finally:
        rt.close()


def test_cosine_top_k_respects_threshold_and_max_chunk() -> None:
    """cosine_top_k picks highest chunk score per event_id and filters below min_similarity."""
    q = normalize_mrl_vector([1.0, 0.0, 0.0, 0.0], 4)
    cands = [
        ("ev1", pack_vector(normalize_mrl_vector([0.1, 1.0, 0.0, 0.0], 4))),
        ("ev1", pack_vector(normalize_mrl_vector([0.95, 0.05, 0.0, 0.0], 4))),
        ("ev2", pack_vector(normalize_mrl_vector([0.0, 1.0, 0.0, 0.0], 4))),
    ]
    res = cosine_top_k(q, cands, dims=4, min_similarity=0.5, top_k=5)
    assert len(res) == 1
    assert res[0][0] == "ev1"
    assert res[0][1] > 0.9
