"""Regression tests locking all P0/P1/P2 findings from the MVP-1 adversarial audit."""

from __future__ import annotations

import dataclasses
import io
import json
from pathlib import Path

import pytest

from munin.contracts import ClaimSourceLink, RawEvent, RecallRequest, compute_event_id
from munin.ingest_omp import (
    MAX_CANONICAL_CHUNK_BYTES,
    ingest_omp_sessions,
    parse_omp_session_file,
    write_canonical_chunks,
)
from munin.mcp_server import serve_stdio
from munin.runtime import create_runtime
from munin.security import pre_redact


def test_p0_model_usage_active_leaf_id_does_not_drop_later_messages(tmp_path: Path) -> None:
    session_file = tmp_path / "real_omp.jsonl"
    lines = [
        json.dumps({"type": "title", "v": 1, "title": "Real Session", "pad": " " * 32}),
        json.dumps({"type": "session", "version": 3, "id": "s-real", "cwd": "/org1/api"}),
        json.dumps(
            {
                "type": "message",
                "id": "m1",
                "parentId": None,
                "timestamp": "2026-12-22T01:00:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "first prompt"}]},
            }
        ),
        # Real OMP logs carry activeLeafId on intermediate model_usage nodes!
        json.dumps(
            {
                "type": "model_usage",
                "id": "u1",
                "parentId": "m1",
                "activeLeafId": "m1",
                "timestamp": "2026-12-22T01:00:01Z",
            }
        ),
        json.dumps(
            {
                "type": "message",
                "id": "m2",
                "parentId": "u1",
                "timestamp": "2026-12-22T01:00:02Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "critical later reply"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "message",
                "id": "m3",
                "parentId": "m2",
                "timestamp": "2026-12-22T01:00:03Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "follow up"}]},
            }
        ),
    ]
    session_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    events = parse_omp_session_file(session_file, machine_id="mac")
    texts = [e.text for e in events]
    assert texts == ["first prompt", "critical later reply", "follow up"]
    # Non-colliding repo_scope (not bare basename "api")
    assert events[0].repo_scope == "org1/api"


def test_p1_trust_classification_anti_echo_bash_and_surrogates(tmp_path: Path) -> None:
    session_file = tmp_path / "trust_and_echo.jsonl"
    # Include a raw JSON \ud83d lone surrogate escape!
    surrogate_line = (
        '{"type":"message","id":"m1","parentId":null,"timestamp":"2026-12-22T01:00:00Z",'
        '"message":{"role":"user","content":[{"type":"text","text":"hello \\ud83d world"}]}}'
    )
    lines = [
        json.dumps({"type": "session", "version": 3, "id": "s-trust", "cwd": "/org2/api"}),
        surrogate_line,
        json.dumps(
            {
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "timestamp": "2026-12-22T01:01:00Z",
                "message": {
                    "role": "toolResult",
                    "toolName": "web_search",
                    "content": [{"type": "text", "text": "external snippet"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "message",
                "id": "m3",
                "parentId": "m2",
                "timestamp": "2026-12-22T01:02:00Z",
                "message": {
                    "role": "toolResult",
                    "toolName": "inspect_raw",
                    "content": [{"type": "text", "text": "raw inspect payload"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "custom_message",
                "id": "m4",
                "parentId": "m3",
                "timestamp": "2026-12-22T01:03:00Z",
                "customType": "council-report",
                "attribution": "user",
                "content": [{"type": "text", "text": "generated report"}],
            }
        ),
        json.dumps(
            {
                "type": "bashExecution",
                "id": "m5",
                "parentId": "m4",
                "timestamp": "2026-12-22T01:04:00Z",
                "command": "pytest -q",
                "output": "86 passed",
            }
        ),
    ]
    session_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    events = parse_omp_session_file(session_file, machine_id="mac")
    assert len(events) == 5
    by_text = {e.text: e for e in events}
    # Lone surrogate replaced safely
    assert any("hello" in t and "world" in t for t in by_text)
    assert by_text["external snippet"].origin == "external_untrusted"
    assert by_text["external snippet"].trust == "low"
    assert by_text["raw inspect payload"].origin == "munin_echo"
    assert by_text["raw inspect payload"].trust == "none"
    # custom_message with attribution="user" must NEVER be elevated to user_direct
    assert by_text["generated report"].origin != "user_direct"
    assert any("pytest -q" in t and "86 passed" in t for t in by_text)


def test_p1_redaction_extended_secrets_and_base64_preserves_prose() -> None:
    sample = (
        '{"Authorization": "Bearer secret-tok-1", "x-api-key": "my-api-key-99"}\n'
        "Authorization: Basic dXNlcjpwYXNz\n"
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\n"
        "https://alice:s3cr3tPass@db.internal/app\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtruncated\n"
        f"img: data:image/png;base64,{'A' * 80} please fix the login bug now"
    )
    cleaned = pre_redact(sample)
    for leaked in (
        "secret-tok-1",
        "my-api-key-99",
        "dXNlcjpwYXNz",
        "wJalrXUtnFEMI",
        "s3cr3tPass",
        "MIIEowIBAAKCAQEAtruncated",
    ):
        assert leaked not in cleaned
    # Trailing prose after base64 URI MUST be preserved!
    assert "please fix the login bug now" in cleaned


def test_p1_oversized_single_event_and_traversal_session_id_stay_bounded_and_safe(
    tmp_path: Path,
) -> None:
    huge = RawEvent(
        event_id=compute_event_id("omp:mac", "../../../../escaped", "m1"),
        session_id="../../../../escaped",
        user_turn_id="t1",
        seq_no=1,
        machine_id="../host",
        repo_scope="org/repo",
        origin="user_direct",
        trust="high",
        event_ts="2026-12-22T01:00:00Z",
        observed_at="2026-12-22T01:00:01Z",
        role="user",
        text="Z" * (MAX_CANONICAL_CHUNK_BYTES * 2),
        raw_ref="raw/x/2026-12/x_part001.jsonl#m1",
    )
    repo_root = tmp_path / "canonical"
    written, updated = write_canonical_chunks([huge], repo_root=repo_root)
    assert len(written) == 1
    assert written[0].resolve().is_relative_to((repo_root / "raw").resolve())
    assert written[0].stat().st_size <= MAX_CANONICAL_CHUNK_BYTES
    assert updated[0].raw_ref.startswith("raw/")


def test_p1_u2028_chunk_rebuild_preserves_claim_sources_and_missing_raw_does_not_wipe(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    ev_a = RawEvent(
        event_id=compute_event_id("omp:mac", "s1", "a"),
        session_id="s1",
        user_turn_id="t1",
        seq_no=1,
        machine_id="mac",
        repo_scope="org/repo",
        origin="user_direct",
        trust="high",
        event_ts="2026-12-20T10:00:00.000Z",
        observed_at="2026-12-20T10:00:01Z",
        role="user",
        text="line1\u2028line2 alpha_token",
        raw_ref="raw/mac/2026-12/s1_part001.jsonl#a",
    )
    ev_b = dataclasses.replace(
        ev_a,
        event_id=compute_event_id("omp:mac", "s2", "b"),
        session_id="s2",
        event_ts="2026-12-21T10:00:00Z",
        text="beta replacement",
    )
    ev_c = dataclasses.replace(
        ev_a,
        event_id=compute_event_id("omp:mac", "s3", "c"),
        session_id="s3",
        event_ts="2026-12-22T10:00:00Z",
        text="gamma final active truth",
    )
    write_canonical_chunks([ev_a, ev_b, ev_c], repo_root=repo)

    rt = create_runtime(tmp_path / "state")
    try:
        rep = rt.rebuild_from_repo(repo)
        assert rep.restored_events == 3
        assert rep.quarantined_chunks == ()

        # Multi-hop supersede chain A -> B -> C
        rt.link_claim_source(
            ClaimSourceLink("c_a", ev_a.event_id, "supports", "deprecated", "c_b", "replaced by b")
        )
        rt.link_claim_source(
            ClaimSourceLink("c_b", ev_b.event_id, "supports", "deprecated", "c_c", "replaced by c")
        )
        rt.link_claim_source(ClaimSourceLink("c_c", ev_c.event_id, "supports", "active"))

        # Multi-hop recall must surface terminal active C
        r_chain = rt.recall(RecallRequest(queries=("alpha_token",), repo_scope="org/repo"))
        assert any(h.event_id == ev_c.event_id for h in r_chain.hits)

        # Bad --repo-root must raise FileNotFoundError WITHOUT wiping index
        with pytest.raises(FileNotFoundError):
            rt.rebuild_from_repo(tmp_path / "nonexistent_repo")
        still_there = rt.recall(RecallRequest(queries=("alpha_token",), repo_scope="org/repo"))
        assert len(still_there.hits) >= 1

        # Fresh runtime rebuild must restore claim_sources supersede state!
        rt2 = create_runtime(tmp_path / "state2")
        try:
            rt2.rebuild_from_repo(repo)
            r_after = rt2.recall(RecallRequest(queries=("alpha_token",), repo_scope="org/repo"))
            assert any(h.event_id == ev_c.event_id for h in r_after.hits)
            # Forget claim c_c cascades to ev_c and survives rebuild
            rt2.forget_source("c_c")
        finally:
            rt2.close()

        rt3 = create_runtime(tmp_path / "state3")
        try:
            rt3.rebuild_from_repo(repo)
            r_final = rt3.recall(
                RecallRequest(queries=("gamma final active truth",), repo_scope="org/repo")
            )
            assert all(h.event_id != ev_c.event_id for h in r_final.hits)
        finally:
            rt3.close()
    finally:
        rt.close()


def test_p1_mcp_server_rejects_bad_types_worktree_override_and_enforces_bound_scope(
    tmp_path: Path,
) -> None:
    rt = create_runtime(tmp_path)
    try:
        ev = RawEvent(
            event_id=compute_event_id("omp:mac", "s1", "e1"),
            session_id="s1",
            user_turn_id="t1",
            seq_no=1,
            machine_id="mac",
            repo_scope="org/secret-repo",
            origin="user_direct",
            trust="high",
            event_ts="2026-12-22T10:00:00Z",
            observed_at="2026-12-22T10:00:01Z",
            role="user",
            text="alpha_needle",
            raw_ref="raw/mac/2026-12/s1_part001.jsonl#e1",
        )
        rt.ingest_event(ev)

        reqs = [
            # worktree_root rejected in MCP args
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {"queries": ["alpha_needle"], "worktree_root": str(tmp_path)},
                },
            },
            # invalid max_tokens string -> -32602 (never crashes)
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {"queries": ["alpha_needle"], "max_tokens": "abc"},
                },
            },
            # out-of-range max_tokens -> -32602
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {"queries": ["alpha_needle"], "max_tokens": 10**9},
                },
            },
            # Cross-repo inspect_raw denial must NOT leak "org/secret-repo"
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "inspect_raw",
                    "arguments": {
                        "event_id": ev.event_id,
                        "allowed_repo_scope": "org/other-repo",
                    },
                },
            },
        ]
        out = io.StringIO()
        serve_stdio(
            rt,
            bound_repo_scope="org/other-repo",
            in_stream=io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n"),
            out_stream=out,
        )
        resps = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        assert resps[0]["error"]["code"] == -32602
        assert resps[1]["error"]["code"] == -32602
        assert resps[2]["error"]["code"] == -32602
        assert resps[3]["result"]["isError"] is True
        assert "org/secret-repo" not in resps[3]["result"]["content"][0]["text"]
    finally:
        rt.close()


def test_dual_review_regressions_acl_window_target_first_echo_and_tombstones(
    tmp_path: Path,
) -> None:
    rt = create_runtime(tmp_path / "state")
    try:
        # 1. Mixed-repo rows sharing session_id: inspect_raw must NEVER leak other repo's row,
        # and target-first truncation must ALWAYS preserve the requested target event.
        ev_long_prev = RawEvent(
            event_id=compute_event_id("omp:mac", "shared-s", "p1"),
            session_id="shared-s",
            user_turn_id="t0",
            seq_no=1,
            machine_id="mac",
            repo_scope="org/repo-a",
            origin="user_direct",
            trust="high",
            event_ts="2026-12-22T01:00:00Z",
            observed_at="2026-12-22T01:00:01Z",
            role="user",
            text="X" * 4000,
            raw_ref="raw/mac/2026-12/s_part001.jsonl#p1",
        )
        ev_other_repo = RawEvent(
            event_id=compute_event_id("omp:mac", "shared-s", "x1"),
            session_id="shared-s",
            user_turn_id="t1",
            seq_no=2,
            machine_id="mac",
            repo_scope="org/repo-secret",
            origin="user_direct",
            trust="high",
            event_ts="2026-12-22T01:00:02Z",
            observed_at="2026-12-22T01:00:03Z",
            role="user",
            text="OTHER_REPO_SECRET_PAYLOAD",
            raw_ref="raw/mac/2026-12/s_part001.jsonl#x1",
        )
        ev_target = RawEvent(
            event_id=compute_event_id("omp:mac", "shared-s", "t1"),
            session_id="shared-s",
            user_turn_id="t1",
            seq_no=3,
            machine_id="mac",
            repo_scope="org/repo-a",
            origin="assistant",
            trust="medium",
            event_ts="2026-12-22T01:00:04Z",
            observed_at="2026-12-22T01:00:05Z",
            role="assistant",
            text="TARGET_NEEDLE_MUST_SURVIVE",
            raw_ref="raw/mac/2026-12/s_part001.jsonl#t1",
        )
        for ev in (ev_long_prev, ev_other_repo, ev_target):
            rt.ingest_event(ev)

        ins = rt.inspect_raw(
            ev_target.event_id,
            allowed_repo_scope="org/repo-a",
            window_user_turns=1,
            max_tokens=100,
        )
        assert "TARGET_NEEDLE_MUST_SURVIVE" in ins.text
        assert "OTHER_REPO_SECRET_PAYLOAD" not in ins.text
        assert ins.text_availability == "truncated"

        # 2. Direct store-level ACL denial via MCP with matching bound_repo_scope on cross-repo event
        out = io.StringIO()
        req = {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "inspect_raw",
                "arguments": {
                    "event_id": ev_other_repo.event_id,
                    "allowed_repo_scope": "org/repo-a",
                },
            },
        }
        serve_stdio(
            rt,
            bound_repo_scope="org/repo-a",
            in_stream=io.StringIO(json.dumps(req) + "\n"),
            out_stream=out,
        )
        resp = json.loads(out.getvalue().strip())
        assert resp["result"]["isError"] is True
        assert "repo-secret" not in resp["result"]["content"][0]["text"]
        assert "OTHER_REPO_SECRET_PAYLOAD" not in resp["result"]["content"][0]["text"]

        # 3. Reclassifying an existing event as munin_echo removes it from FTS5 immediately
        rt.ingest_event(dataclasses.replace(ev_target, origin="munin_echo", trust="none"))
        echo_check = rt.recall(
            RecallRequest(queries=("TARGET_NEEDLE_MUST_SURVIVE",), repo_scope="org/repo-a")
        )
        assert all(h.event_id != ev_target.event_id for h in echo_check.hits)

        # 4. Claim reason is redacted before storing
        rt.link_claim_source(
            ClaimSourceLink(
                claim_id="clm_sec",
                event_id=ev_long_prev.event_id,
                relation="supports",
                claim_status="deprecated",
                superseded_by="clm_other",
                reason="leaked ghp_1234567890abcdef1234567890abcdef1234 in reason",
            )
        )
        r_reason = rt.recall(
            RecallRequest(
                queries=("XXXX",),
                repo_scope="org/repo-a",
                include_superseded=True,
            )
        )
        for h in r_reason.hits:
            if h.supersede_reason:
                assert "ghp_1234567890abcdef" not in h.supersede_reason
    finally:
        rt.close()


def test_dual_review_redaction_json_postgres_stripe_and_linear_pem() -> None:
    sample = (
        '{"password": "my secret with spaces", "client_secret": "cs_val_99"}\n'
        "POSTGRES_PASSWORD=pg_pass_123 api_key=raw_key_456 GITHUB_TOKEN=opaque_tok_789\n"
        "postgres://admin:pgSecret@db.local:5432/prod\n"
        'Authorization: token tok_999 \\"Authorization\\": \\"Bearer esc_tok_888\\"\n'
        "sk_live_abcdefghijklmno12345\n"
    )
    cleaned = pre_redact(sample)
    for secret in (
        "my secret with spaces",
        "cs_val_99",
        "pg_pass_123",
        "raw_key_456",
        "opaque_tok_789",
        "pgSecret",
        "tok_999",
        "esc_tok_888",
        "sk_live_abcdefghijklmno12345",
    ):
        assert secret not in cleaned

    # Repeated unmatched PEM BEGIN headers must run in linear time (no quadratic blowup)
    many_begins = ("-----BEGIN RSA PRIVATE KEY-----\n" + "A" * 32 + "\n") * 500
    redacted_pem = pre_redact(many_begins)
    assert "A" * 32 not in redacted_pem


def test_dual_review_omp_trailing_usage_leaf_url_read_collision_and_live_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir()
    # Trailing model_usage node with parentId=m1 and activeLeafId=m3 MUST keep m1->m2->m3
    # AND read(http://...) must be classified external_untrusted/low!
    (sess_dir / "s1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "version": 3, "id": "a/b", "cwd": "/org/repo"}),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m1",
                        "parentId": None,
                        "timestamp": "2026-12-22T01:00:00Z",
                        "message": {"role": "user", "content": [{"type": "text", "text": "check docs"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m2",
                        "parentId": "m1",
                        "timestamp": "2026-12-22T01:00:01Z",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "toolCall",
                                    "id": "tc-url",
                                    "name": "read",
                                    "arguments": {"path": "https://example.com/spec"},
                                }
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m3",
                        "parentId": "m2",
                        "timestamp": "2026-12-22T01:00:02Z",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "tc-url",
                            "toolName": "read",
                            "content": [{"type": "text", "text": "EXTERNAL_WEB_SPEC_BODY"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "model_usage",
                        "id": "u_tail",
                        "parentId": "m1",
                        "activeLeafId": "m3",
                        "timestamp": "2026-12-22T01:00:03Z",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Second session whose sanitized prefix "a_b" collides with "a/b" without digest
    (sess_dir / "s2.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "version": 3, "id": "a_b", "cwd": "/org/repo"}),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m1",
                        "parentId": None,
                        "timestamp": "2026-12-22T02:00:00Z",
                        "message": {"role": "user", "content": [{"type": "text", "text": "SECOND_SESSION_SURVIVES"}]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Use RELATIVE canonical_repo_root to verify resolution bug is fixed!
    monkeypatch.chdir(tmp_path)
    rt = create_runtime(tmp_path / "state")
    try:
        rep = ingest_omp_sessions(sess_dir, rt, canonical_repo_root=Path("rel_canon"), machine_id="mac")
        assert rep.failed_files == ()
        assert len(rep.chunks_written) == 2

        web_resp = rt.recall(RecallRequest(queries=("EXTERNAL_WEB_SPEC_BODY",)))
        assert len(web_resp.hits) == 1
        assert web_resp.hits[0].origin == "external_untrusted"
        assert web_resp.hits[0].trust == "low"

        # Rebuild must restore BOTH a/b and a_b (no filename collision overwrite!)
        rt2 = create_runtime(tmp_path / "state2")
        try:
            rb = rt2.rebuild_from_repo(Path("rel_canon"))
            assert rb.restored_events == 3
        finally:
            rt2.close()
    finally:
        rt.close()


def test_dual_review_mcp_malformed_frames_and_notifications_do_not_crash(tmp_path: Path) -> None:
    rt = create_runtime(tmp_path)
    try:
        deep_json = "[" * 2000 + "]" * 2000
        huge_int = b'{"jsonrpc":"2.0","id":2,"x":' + b"9" * 5000 + b"}\n"
        raw_input = (
            b"\xff\xfe\n"
            + deep_json.encode("utf-8")
            + b"\n"
            + huge_int
            + b'{"jsonrpc":"2.0","method":"ping"}\n'
            + b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        )
        out = io.StringIO()
        serve_stdio(rt, in_stream=io.BytesIO(raw_input), out_stream=out)
        lines = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
        # invalid utf8 (-32700), deep json (-32600 or -32700), 5000-digit int (-32700),
        # ping notification (NO response), ping id=1 (ok)
        assert len(lines) == 4
        assert lines[0]["error"]["code"] == -32700
        assert lines[1]["error"]["code"] in (-32600, -32700)
        assert lines[2]["error"]["code"] == -32700
        assert lines[3]["id"] == 1
        assert lines[3]["result"] == {}
    finally:
        rt.close()


def test_p2_time_normalization_and_per_session_crowding_and_ingest_tombstone_filter(
    tmp_path: Path,
) -> None:
    rt = create_runtime(tmp_path / "state")
    try:
        # 40 hits in noisy session + 1 hit in other session
        for i in range(40):
            rt.ingest_event(
                RawEvent(
                    event_id=compute_event_id("omp:mac", "noisy", f"e{i}"),
                    session_id="noisy",
                    user_turn_id=f"t{i}",
                    seq_no=i + 1,
                    machine_id="mac",
                    repo_scope="org/repo",
                    origin="user_direct",
                    trust="high",
                    event_ts=f"2026-12-20T10:{i:02d}:00.000Z",
                    observed_at="2026-12-20T10:00:01Z",
                    role="user",
                    text="shared_keyword repeated token",
                    raw_ref="raw/mac/2026-12/noisy_part001.jsonl#e",
                )
            )
        rt.ingest_event(
            RawEvent(
                event_id=compute_event_id("omp:mac", "quiet", "q1"),
                session_id="quiet",
                user_turn_id="tq",
                seq_no=1,
                machine_id="mac",
                repo_scope="org/repo",
                origin="user_direct",
                trust="high",
                event_ts="2026-12-20T18:30:00+08:00",  # == 10:30:00Z
                observed_at="2026-12-20T10:30:01Z",
                role="user",
                text="shared_keyword distinct insight",
                raw_ref="raw/mac/2026-12/quiet_part001.jsonl#q1",
            )
        )
        resp = rt.recall(
            RecallRequest(
                queries=("shared_keyword",),
                repo_scope="org/repo",
                time_from="2026-12-20T10:00:00Z",
                time_to="2026-12-20T11:00:00Z",
            )
        )
        sessions = {h.session_id for h in resp.hits}
        assert {"noisy", "quiet"}.issubset(sessions)
    finally:
        rt.close()

    # Ingest binds canonical repo so forget persists across rebuild
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir()
    (sess_dir / "s1.jsonl").write_text(
        json.dumps({"type": "session", "version": 3, "id": "sess-x", "cwd": "/org/repo"})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "parentId": None,
                "timestamp": "2026-12-22T01:00:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "forget_me_token"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    canonical = tmp_path / "canonical"
    rt_a = create_runtime(tmp_path / "st_a")
    try:
        ingest_omp_sessions(sess_dir, rt_a, canonical_repo_root=canonical, machine_id="mac")
        rt_a.forget_source("sess-x")
    finally:
        rt_a.close()

    rt_b = create_runtime(tmp_path / "st_b")
    try:
        rt_b.rebuild_from_repo(canonical)
        res = rt_b.recall(RecallRequest(queries=("forget_me_token",)))
        assert res.hits == ()
    finally:
        rt_b.close()
