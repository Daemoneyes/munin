"""Integration tests for OMP main-session JSONL ingester and <=1 MiB chunking."""

from __future__ import annotations

import json
from pathlib import Path

from munin.contracts import RecallRequest
from munin.ingest_omp import (
    MAX_CANONICAL_CHUNK_BYTES,
    ingest_omp_sessions,
    is_main_omp_session_file,
    parse_omp_session_file,
)
from munin.runtime import create_runtime
from munin.security import UNTRUSTED_DATA_BANNER
from tests.fixtures.synthetic_omp_sessions import write_oversized_omp_session


def test_parse_real_omp_v3_format_prunes_abandoned_branch_excludes_thinking_and_redacts(
    tmp_path: Path,
) -> None:
    session_file = tmp_path / "2026-12-22T00-00-00-000Z_s1.jsonl"
    lines = [
        json.dumps({"type": "title", "v": 1, "title": "AuthZ Debug", "pad": " " * 80}),
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "sess-real-1",
                "cwd": "/Users/dev/workspace/api-gateway",
                "timestamp": "2026-12-22T01:00:00Z",
                "activeLeafId": "m3",
            }
        ),
        json.dumps(
            {
                "type": "message",
                "id": "m1",
                "parentId": None,
                "timestamp": "2026-12-22T01:01:00Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Token ghp_1234567890abcdef1234567890abcdef1234 failed on istio-ingressgateway",
                        }
                    ],
                },
            }
        ),
        # Abandoned branch sibling (should be pruned because activeLeafId is m3 -> m2 -> m1)
        json.dumps(
            {
                "type": "message",
                "id": "m_abandoned",
                "parentId": "m1",
                "timestamp": "2026-12-22T01:01:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ABANDONED_BRANCH_MARKER"}],
                },
            }
        ),
        # Active assistant message with thinking block that MUST be excluded
        json.dumps(
            {
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "timestamp": "2026-12-22T01:02:00Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "SECRET_INTERNAL_CHAIN_OF_THOUGHT"},
                        {"type": "text", "text": "Raised Envoy RL to 1200 req/s."},
                    ],
                },
            }
        ),
        # Echo custom_message that must be tagged munin_echo / trust=none
        json.dumps(
            {
                "type": "custom_message",
                "id": "m3",
                "parentId": "m2",
                "timestamp": "2026-12-22T01:03:00Z",
                "customType": "munin.context",
                "attribution": "system",
                "content": f"{UNTRUSTED_DATA_BANNER}\nOld cached pointer",
            }
        ),
    ]
    session_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    events = parse_omp_session_file(session_file, machine_id="mac-test")
    texts = [e.text for e in events]
    assert len(events) == 3
    assert all("ghp_1234567890abcdef" not in t for t in texts)
    assert all("ABANDONED_BRANCH_MARKER" not in t for t in texts)
    assert all("SECRET_INTERNAL_CHAIN_OF_THOUGHT" not in t for t in texts)
    assert any("Raised Envoy RL to 1200" in t for t in texts)
    echo_events = [e for e in events if e.origin == "munin_echo"]
    assert len(echo_events) == 1
    assert echo_events[0].trust == "none"


def test_ingest_omp_excludes_changes_and_subagents_and_chunks_oversized_session(
    tmp_path: Path,
) -> None:
    sessions_dir = tmp_path / "omp_sessions"
    proj_dir = sessions_dir / "-workspace-authz"
    proj_dir.mkdir(parents=True)
    # Oversized >1 MiB main session
    oversized = write_oversized_omp_session(proj_dir)
    assert oversized.stat().st_size > 1_048_576
    # Non-main files that must be skipped
    (proj_dir / "changes.jsonl").write_text('{"type":"change"}\n', encoding="utf-8")
    nested = proj_dir / "subagents"
    nested.mkdir()
    (nested / "child.jsonl").write_text('{"type":"message","text":"child"}\n', encoding="utf-8")

    assert is_main_omp_session_file(sessions_dir, oversized) is True
    assert is_main_omp_session_file(sessions_dir, proj_dir / "changes.jsonl") is False
    assert is_main_omp_session_file(sessions_dir, nested / "child.jsonl") is False

    rt = create_runtime(tmp_path / "state")
    canonical_repo = tmp_path / "canonical_repo"
    report = ingest_omp_sessions(
        sessions_dir,
        rt,
        canonical_repo_root=canonical_repo,
        machine_id="mac-test",
    )
    assert report.sessions_scanned == 1
    assert report.events_ingested > 50
    assert len(report.chunks_written) >= 2
    assert len(report.skipped_files) == 2

    # Every written canonical chunk must be <= MAX_CANONICAL_CHUNK_BYTES
    for rel in report.chunks_written:
        assert (canonical_repo / rel).stat().st_size <= MAX_CANONICAL_CHUNK_BYTES

    # Rebuilding a fresh runtime from the chunked canonical repo restores the events
    rt2 = create_runtime(tmp_path / "state2")
    rb = rt2.rebuild_from_repo(canonical_repo)
    assert rb.restored_events == report.events_ingested
    assert rb.quarantined_chunks == ()
    resp = rt2.recall(RecallRequest(queries=("turn 1 payload",)))
    assert len(resp.hits) >= 1
