"""Unit tests for Phase 1 Munin hardening:
1. Anti-negative-refusal distillation (extractor.py)
2. Hit-level match_tier + query_term_coverage + abstention guidance (contracts/store/mcp_server)
3. session_id on mcp_call + deduplicated (claim_id, session_id) recall telemetry (store/mcp_server/probe)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from munin.config import EmbeddingConfig, LLMEndpointConfig
from munin.contracts import (
    ClaimSourceLink,
    RawEvent,
    RecallRequest,
    compute_event_id,
)
from munin.embeddings import pack_vector
from munin.extractor import extract_fragments_from_events
from munin.mcp_server import _MCP_INSTRUCTIONS, handle_mcp_request, serve_stdio
from munin.probe import run_turn_probe
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime


def _ev(
    sid: str,
    seq: int,
    text: str,
    *,
    repo_scope: str = "acme/api-gateway",
    origin: str = "assistant",
    trust: str = "medium",
) -> RawEvent:
    return RawEvent(
        event_id=compute_event_id("t", sid, str(seq)),
        session_id=sid,
        user_turn_id=f"u{seq}",
        seq_no=seq,
        machine_id="m1",
        repo_scope=repo_scope,
        origin=origin,  # type: ignore[arg-type]
        trust=trust,  # type: ignore[arg-type]
        event_ts=f"2026-12-28T00:00:{seq:02d}Z",
        observed_at=f"2026-12-28T00:00:{seq:02d}Z",
        role="assistant" if origin == "assistant" else "user",
        text=text,
        raw_ref=f"t://{sid}/{seq}",
    )


# ---------------------------------------------------------------------------
# Item 1: Anti-negative-refusal distillation
# ---------------------------------------------------------------------------


def test_extractor_discards_one_off_transient_failures_but_preserves_runbooks_deterministic() -> None:
    transient_events = [
        _ev("s1", 1, "Tool failed with HTTP 503 service unavailable while calling upstream."),
        _ev("s1", 2, "Connection refused to 127.0.0.1:8080 during check."),
        _ev("s1", 3, "Request timed out after 30s waiting for staging endpoint."),
        _ev("s1", 4, "I cannot access the GitHub API right now because it returned HTTP 429 rate limited."),
    ]
    assert extract_fragments_from_events(transient_events, distiller=None) == []

    runbook_events = [
        _ev(
            "s2",
            1,
            "Confirmed root cause of HTTP 429 rate limit storm on istio-ingressgateway: "
            "fixed by increasing Envoy burst quota and enabling exponential backoff retry policy.",
        ),
        _ev(
            "s2",
            2,
            "Runbook for read timeout on deploy/db.yaml: always set timeout to 60s and run smoke check.",
        ),
    ]
    frags = extract_fragments_from_events(runbook_events, distiller=None)
    assert len(frags) == 2
    assert any("429" in f.summary for f in frags)
    assert any("timeout" in f.summary.lower() for f in frags)


def test_extractor_llm_mode_filters_transient_fact_but_preserves_runbook_procedure() -> None:
    ev_transient = _ev(
        "s-llm",
        1,
        "Request timed out after 30s waiting for staging endpoint due to transient network error.",
    )
    ev_runbook = _ev(
        "s-llm",
        2,
        "Confirmed mitigation for HTTP 429 rate limit in authz-svc: retry with exponential backoff and jitter.",
    )
    ep = LLMEndpointConfig(enabled=True, base_url="http://127.0.0.1:9999/v1", model="mock")
    llm_payload = {
        "session_summary": "Investigated timeouts and documented 429 backoff mitigation.",
        "claims": [
            {
                "source_event_id": ev_transient.event_id,
                "topic": "staging",
                "claim_kind": "fact",
                "summary": "Staging endpoint timed out after 30s due to transient network error.",
                "evidence_quote": "Request timed out after 30s waiting for staging endpoint",
                "env_or_branch": "staging",
                "path_or_component": "staging-api",
            },
            {
                "source_event_id": ev_runbook.event_id,
                "topic": "authz-svc",
                "claim_kind": "procedure",
                "summary": "Authz-svc HTTP 429 rate limit mitigation: retry with exponential backoff and jitter.",
                "evidence_quote": "Confirmed mitigation for HTTP 429 rate limit in authz-svc: retry with exponential backoff and jitter.",
                "env_or_branch": "prod",
                "path_or_component": "authz-svc",
            },
        ],
    }
    with patch("munin.extractor.chat_json", return_value=llm_payload):
        frags = extract_fragments_from_events([ev_transient, ev_runbook], distiller=ep)

    assert len(frags) == 1
    assert frags[0].event_id == ev_runbook.event_id
    assert frags[0].claim_kind == "procedure"


# ---------------------------------------------------------------------------
# Item 2: Hit-level match_tier, query_term_coverage, and abstention guidance
# ---------------------------------------------------------------------------


def test_recall_attaches_match_tier_and_query_term_coverage_for_all_tiers(tmp_path: Path) -> None:
    dims = 64
    v_match = [1.0] + [0.0] * (dims - 1)
    v_ortho = [0.0, 1.0] + [0.0] * (dims - 2)
    emb_cfg = EmbeddingConfig(
        enabled=True,
        base_url="http://127.0.0.1:9999/v1",
        model="mock-emb",
        dimensions=dims,
        min_similarity=0.5,
    )
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    rt.set_embedding_config(emb_cfg)
    try:
        ev_sym = _ev("s-sym", 1, "Fixed authz-svc Envoy 429 quota in deploy/ratelimit.yaml.")
        ev_and = _ev("s-and", 1, "Configured alpine glacier expedition itinerary for winter climbing.")
        ev_or = _ev("s-or", 1, "Alpine cheese tasting notes from Switzerland.")
        ev_sem = _ev("s-sem", 1, "Completely disjoint vocabulary about tropical botanical gardens.")
        for e in (ev_sym, ev_and, ev_or, ev_sem):
            rt.ingest_event(e)

        # Seed vector only for ev_sem so semantic_only tier is exercised deterministically
        rt._conn.execute(
            """
            INSERT INTO events_vec (event_id, chunk_ix, content_hash, profile_hash, dims, vec, updated_at)
            VALUES (?, 0, 'h', ?, ?, ?, '2026-12-28T00:00:00Z');
            """,
            (ev_sem.event_id, emb_cfg.profile_hash(), dims, pack_vector(v_match)),
        )
        rt._conn.commit()

        # 1. exact_symbol
        with patch("munin.store.embed_texts", return_value=[v_ortho]):
            r_sym = rt.recall(RecallRequest(queries=("authz-svc 429",), repo_scope="acme/api-gateway"))
        assert r_sym.hits
        assert r_sym.hits[0].event_id == ev_sym.event_id
        assert r_sym.hits[0].match_tier == "exact_symbol"
        assert r_sym.hits[0].query_term_coverage > 0.5

        # 2. strict_and vs relaxed_or vs semantic_only in one query
        with patch("munin.store.embed_texts", return_value=[v_match]):
            r_mix = rt.recall(
                RecallRequest(queries=("alpine glacier expedition",), repo_scope="acme/api-gateway")
            )
        by_id = {h.event_id: h for h in r_mix.hits}
        assert by_id[ev_and.event_id].match_tier == "strict_and"
        assert by_id[ev_and.event_id].query_term_coverage == 1.0
        assert by_id[ev_sem.event_id].match_tier == "semantic_only"
        assert by_id[ev_sem.event_id].query_term_coverage == 0.0

        # 3. relaxed_or specifically when only subset of terms match
        with patch("munin.store.embed_texts", return_value=[v_ortho]):
            r_or = rt.recall(
                RecallRequest(queries=("alpine submarine volcano",), repo_scope="acme/api-gateway")
            )
        or_hits = {h.event_id: h for h in r_or.hits}
        assert ev_or.event_id in or_hits
        assert or_hits[ev_or.event_id].match_tier == "relaxed_or"
        assert 0.0 < or_hits[ev_or.event_id].query_term_coverage < 1.0
    finally:
        rt.close()


def test_mcp_instructions_include_match_strength_and_abstention_guidance() -> None:
    assert "match_tier" in _MCP_INSTRUCTIONS
    assert "query_term_coverage" in _MCP_INSTRUCTIONS
    assert "NOT calibrated confidence" in _MCP_INSTRUCTIONS
    assert "abstain" in _MCP_INSTRUCTIONS.lower()


# ---------------------------------------------------------------------------
# Item 3: session_id on mcp_call + deduplicated (claim_id, session_id) telemetry
# ---------------------------------------------------------------------------


def test_mcp_call_populates_session_id_and_deduplicates_claim_recall_telemetry(
    tmp_path: Path,
) -> None:
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        ev = _ev("s-src", 1, "Production authz-svc Envoy limit is 1200 req/s.")
        rt.ingest_event(ev)
        rt.link_claim_source(
            ClaimSourceLink(
                claim_id="clm_envoy_1200",
                event_id=ev.event_id,
                relation="supports",
                claim_status="active",
            )
        )

        # Call recall twice in the SAME caller session -> 1 deduped (claim_id, session_id) row with hit_count=2
        for req_id in (1, 2):
            handle_mcp_request(
                rt,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": "recall",
                        "arguments": {
                            "queries": ["authz-svc Envoy"],
                            "current_session_id": "sess-caller-A",
                        },
                    },
                },
                bound_repo_scope="acme/api-gateway",
            )

        # Call recall once from a DIFFERENT caller session -> 2nd deduped row
        handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {
                        "queries": ["authz-svc Envoy"],
                        "current_session_id": "sess-caller-B",
                    },
                },
            },
            bound_repo_scope="acme/api-gateway",
        )

        # Verify telemetry_events.session_id is populated on every mcp_call
        mcp_rows = rt._conn.execute(
            "SELECT session_id FROM telemetry_events WHERE event_type = 'mcp_call' ORDER BY id ASC;"
        ).fetchall()
        assert [str(r["session_id"]) for r in mcp_rows] == [
            "sess-caller-A",
            "sess-caller-A",
            "sess-caller-B",
        ]

        # Verify claim_recall_telemetry deduplication
        claim_rows = rt._conn.execute(
            "SELECT claim_id, session_id, hit_count FROM claim_recall_telemetry ORDER BY session_id ASC;"
        ).fetchall()
        assert [(str(r["claim_id"]), str(r["session_id"]), int(r["hit_count"])) for r in claim_rows] == [
            ("clm_envoy_1200", "sess-caller-A", 2),
            ("clm_envoy_1200", "sess-caller-B", 1),
        ]

        summary = rt.summarize_telemetry(days=7)
        assert summary["mcp"]["claim_recall_unique_pairs"] == 2
        assert summary["mcp"]["claim_recall_unique_claims"] == 1
        assert summary["mcp"]["claim_recall_unique_sessions"] == 2
        assert summary["mcp"]["claim_recall_total_hits"] == 3

        # Verify serve_stdio assigns a stable server_session_id when current_session_id is omitted
        reqs = [
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {"queries": ["authz-svc Envoy"]}},
            },
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {"queries": ["authz-svc Envoy"]}},
            },
        ]
        in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
        out_buf = io.StringIO()
        assert serve_stdio(rt, bound_repo_scope="acme/api-gateway", in_stream=in_buf, out_stream=out_buf) == 0

        stdio_rows = rt._conn.execute(
            "SELECT session_id FROM telemetry_events WHERE event_type = 'mcp_call' ORDER BY id DESC LIMIT 2;"
        ).fetchall()
        sids = [str(r["session_id"]) for r in stdio_rows]
        assert sids[0] == sids[1]
        assert sids[0].startswith("mcp:")

        # Verify probe telemetry also records session_id when provided
        run_turn_probe(
            rt,
            prompt="ok",
            repo_scope="acme/api-gateway",
            current_session_id="sess-probe-1",
        )
        probe_row = rt._conn.execute(
            "SELECT session_id FROM telemetry_events WHERE event_type = 'probe' ORDER BY id DESC LIMIT 1;"
        ).fetchone()
        assert probe_row is not None
        assert str(probe_row["session_id"]) == "sess-probe-1"

        # Verify forget_source purges claim_recall_telemetry for the forgotten claim
        rt.forget_source("clm_envoy_1200")
        rem = rt._conn.execute(
            "SELECT COUNT(*) FROM claim_recall_telemetry WHERE claim_id = 'clm_envoy_1200';"
        ).fetchone()
        assert rem is not None
        assert int(rem[0]) == 0
    finally:
        rt.close()
