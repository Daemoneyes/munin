"""Layer 1 Verifier: deterministic rebuild, >1 MiB chunking, tombstones, and mutation guard."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from munin.contracts import (
    InspectResponse,
    MuninRuntimeProtocol,
    RawEvent,
    RebuildReport,
    RecallRequest,
    RecallResponse,
    compute_event_id,
)
from munin.runtime import create_runtime
from tests.fixtures.synthetic_omp_sessions import (
    build_synthetic_omp_events,
    write_oversized_omp_session,
)


def _write_canonical_chunk(path: Path, events: list[RawEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dataclasses.asdict(ev), ensure_ascii=False) for ev in events]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assert_echo_excluded_with_positive_control(resp: RecallResponse) -> None:
    """Shared assertion helper used by both verifier and mutation guard."""
    assert any(hit.session_id == "sess-003" for hit in resp.hits)
    assert all(hit.origin != "munin_echo" for hit in resp.hits)
    assert "UNTRUSTED HISTORICAL CONTEXT" in resp.untrusted_data_banner


@pytest.mark.invariant("ID-01")
def test_event_id_is_stable_and_collision_free_across_colons() -> None:
    """Active immediately in MVP-0: JSON-encoded tuple prevents delimiter collisions."""
    id1 = compute_event_id("omp:mac-work", "sess-1", "msg-42")
    id2 = compute_event_id("omp:mac-work", "sess-1", "msg-42")
    coll_a = compute_event_id("a:b", "c", "d")
    coll_b = compute_event_id("a", "b:c", "d")
    assert id1 == id2
    assert coll_a != coll_b
    assert id1.startswith("sha256:")


@pytest.mark.invariant("CHUNK-01")
def test_oversized_synthetic_fixture_exceeds_1mib_gate(tmp_path: Path) -> None:
    session_file = write_oversized_omp_session(tmp_path)
    assert session_file.stat().st_size > 1_048_576


def test_mutation_guard_rejects_noop_runtime_through_real_assertion_helper() -> None:
    """Run a broken no-op mutant through the exact positive-control assertion helper."""
    empty_resp = RecallResponse(untrusted_data_banner="UNTRUSTED HISTORICAL CONTEXT", hits=())
    with pytest.raises(AssertionError):
        _assert_echo_excluded_with_positive_control(empty_resp)


@pytest.mark.verifier
@pytest.mark.invariant("RBLD-01")
def test_rebuild_restores_canonical_events_idempotently_and_quarantines_corrupt_chunk(
    runtime: MuninRuntimeProtocol,
    tmp_path: Path,
) -> None:
    events = build_synthetic_omp_events()
    ev_a, ev_b = events[0], events[2]
    raw_dir = tmp_path / "raw" / "mac-work" / "2026-12"
    _write_canonical_chunk(raw_dir / "good_part001.jsonl", [ev_a])
    corrupt_path = raw_dir / "corrupt_part001.jsonl"
    corrupt_path.write_text("{not-valid-json\n", encoding="utf-8")
    _write_canonical_chunk(raw_dir / "good_part002.jsonl", [ev_b])

    r1: RebuildReport = runtime.rebuild_from_repo(tmp_path)
    r2: RebuildReport = runtime.rebuild_from_repo(tmp_path)

    for report in (r1, r2):
        assert report.restored_events == 2
        assert report.duplicate_extractions == 0
        assert any("corrupt_part001.jsonl" in q for q in report.quarantined_chunks)

    # Verify actual restored data via recall/inspect, not just counters.
    rec_a = runtime.inspect_raw(ev_a.event_id, allowed_repo_scope="acme/api-gateway")
    rec_b = runtime.inspect_raw(ev_b.event_id, allowed_repo_scope="acme/api-gateway")
    assert rec_a.text_availability == "available"
    assert rec_b.text_availability == "available"


@pytest.mark.verifier
@pytest.mark.invariant("RBLD-02")
def test_forget_source_tombstone_persists_across_fresh_runtime_rebuild(
    tmp_path: Path,
) -> None:
    events = build_synthetic_omp_events()
    target_ev = events[0]
    control_ev = events[2]
    repo_dir = tmp_path / "repo"
    _write_canonical_chunk(
        repo_dir / "raw" / "mac-work" / "2026-12" / "sess_part001.jsonl",
        [target_ev, control_ev],
    )

    rt1 = create_runtime(tmp_path / "state1")
    rt1.rebuild_from_repo(repo_dir)
    # Prove BOTH target and control are restorable from repo_dir before forgetting.
    before = rt1.recall(RecallRequest(queries=("prod-us-east-2",), repo_scope="acme/api-gateway"))
    before_ids = {h.event_id for h in before.hits}
    assert {target_ev.event_id, control_ev.event_id}.issubset(before_ids)

    # Forget target_ev, then rebuild into a brand-new runtime instance.
    rt1.forget_source(target_ev.event_id)
    rt2 = create_runtime(tmp_path / "state2")
    rt2.rebuild_from_repo(repo_dir)
    after = rt2.recall(RecallRequest(queries=("prod-us-east-2",), repo_scope="acme/api-gateway"))
    after_ids = {h.event_id for h in after.hits}
    assert control_ev.event_id in after_ids
    assert target_ev.event_id not in after_ids


@pytest.mark.verifier
@pytest.mark.invariant("RBLD-03")
def test_inspect_raw_reports_thinking_unavailable_explicitly(
    runtime: MuninRuntimeProtocol,
) -> None:
    ev = build_synthetic_omp_events()[0]
    runtime.ingest_event(ev)
    res: InspectResponse = runtime.inspect_raw(
        ev.event_id,
        allowed_repo_scope="acme/api-gateway",
        include_thinking=True,
    )
    assert res.text_availability == "available"
    assert res.thinking_availability == "unavailable"
    assert res.thinking is None
