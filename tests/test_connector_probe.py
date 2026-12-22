"""Tests for Munin L0 directory, per-turn [decision]-gated probe, single-file ingest, and MCP freshness banner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from munin.config import LLMEndpointConfig
from munin.contracts import RawEvent, compute_event_id
from munin.ingest_omp import ingest_omp_sessions
from munin.llm_client import LLMClientError
from munin.mcp_server import handle_mcp_request
from munin.probe import build_l0_directory, parse_okf_frontmatter_meta, run_turn_probe
from munin.runtime import create_runtime


def _write_sample_okf(repo: Path) -> None:
    (repo / "okf").mkdir(parents=True, exist_ok=True)
    (repo / "manifests").mkdir(parents=True, exist_ok=True)
    (repo / "manifests" / "topics.json").write_text(
        json.dumps(
            {
                "schema_version": "munin_topics/v1",
                "topics": {
                    "authz-svc": "Istio 429 rate limiting and Helm hooks",
                    "silvercreek": "On-prem Envoy routing",
                },
                "aliases": {},
            }
        ),
        encoding="utf-8",
    )
    (repo / "okf" / "authz-svc.md").write_text(
        '---\nupdated_at: "2026-12-20T01:00:00Z"\nrepo_tags:\n  - "workspace/authz-svc"\nclaims:\n  - claim_id: "clm_1"\n    summary: "Raised Envoy RL to 1200 req/s"\n---\n# authz-svc\nBody text.\n',
        encoding="utf-8",
    )
    (repo / "okf" / "silvercreek.md").write_text(
        '---\nupdated_at: "2026-12-18T01:00:00Z"\nrepo_tags:\n  - "workspace/silvercreek"\nclaims:\n  - claim_id: "clm_2"\n---\n# silvercreek\nBody.\n',
        encoding="utf-8",
    )


def test_build_l0_directory_prioritizes_repo_scope_and_omits_concrete_facts(tmp_path: Path) -> None:
    _write_sample_okf(tmp_path)
    card = build_l0_directory(tmp_path, repo_scope="/Users/dev/workspace/authz-svc", max_topics=6)
    assert "`authz-svc`" in card
    assert "updated 2026-12-20" in card
    assert "NOT live ground truth" in card
    # Concrete claim details MUST NOT be leaked into L0 directory card
    assert "1200 req/s" not in card
    assert card.index("`authz-svc`") < card.index("`silvercreek`")


def test_parse_okf_frontmatter_meta_extracts_updated_at_and_claim_count() -> None:
    md = '---\nupdated_at: "2026-12-21T00:00:00Z"\nrepo_tags:\n  - "acme/api"\nclaims:\n  - claim_id: "c1"\n  - claim_id: "c2"\n---\n# Title\n'
    updated_at, count, tags = parse_okf_frontmatter_meta(md)
    assert updated_at == "2026-12-21T00:00:00Z"
    assert count == 2
    assert tags == ("acme/api",)


def test_turn_probe_skips_trivial_prompts_and_respects_decision_gatekeeper(tmp_path: Path) -> None:
    rt = create_runtime(tmp_path / "data")
    try:
        ev = RawEvent(
            event_id=compute_event_id("omp", "s1", "1"),
            session_id="s1",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="workspace/authz-svc",
            origin="user_direct",
            trust="high",
            event_ts="2026-12-20T10:00:00+00:00",
            observed_at="2026-12-20T10:00:00+00:00",
            role="user",
            text="We fixed the istio ingressgateway 429 ratelimit storm by tuning envoy bucket to 1200.",
            raw_ref="raw/m1/2026-12/s1_part001.jsonl#1",
        )
        rt.ingest_event(ev)

        # Trivial prompt -> skipped before FTS5 or decision
        triv = run_turn_probe(rt, prompt="继续", repo_scope="workspace/authz-svc")
        assert triv.inject is False
        assert triv.reason == "trivial_prompt"

        ep = LLMEndpointConfig(
            enabled=True,
            api="systemone",
            base_url="http://127.0.0.1:9999/v1/systemone",
            model="karpo",
        )

        # Decision DROP -> blocked cleanly
        with patch("munin.probe.systemone_choice", return_value=("DROP", 0.92)):
            dropped = run_turn_probe(
                rt,
                prompt="Explain how istio ratelimit works in general",
                repo_scope="workspace/authz-svc",
                decision_endpoint=ep,
            )
            assert dropped.inject is False
            assert dropped.reason == "blocked_by_decision"

        # Decision INJECT -> emits pointer-only card (contains event_id, NEVER concrete "1200")
        with patch("munin.probe.systemone_choice", return_value=("INJECT", 0.88)):
            approved = run_turn_probe(
                rt,
                prompt="Check our authz-svc istio 429 ratelimit regression",
                repo_scope="workspace/authz-svc",
                decision_endpoint=ep,
            )
            assert approved.inject is True
            assert approved.reason == "approved_by_decision"
            assert ev.event_id in approved.pointer_text
            assert "1200" not in approved.pointer_text

        # Decision timeout -> fail-open fallback on >=2 distinct overlapping terms
        with patch("munin.probe.systemone_choice", side_effect=LLMClientError("timed out")):
            fb = run_turn_probe(
                rt,
                prompt="Investigate istio ratelimit 429 storm",
                repo_scope="workspace/authz-svc",
                decision_endpoint=ep,
                decision_timeout_s=1.5,
            )
            assert fb.inject is True
            assert fb.reason == "decision_timeout_fallback"
            assert ev.event_id in fb.pointer_text
    finally:
        rt.close()


def test_ingest_omp_single_session_file_mode(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    s1 = sessions_dir / "sess_a.jsonl"
    s2 = sessions_dir / "sess_b.jsonl"
    for fp, sid, msg in [
        (s1, "sess_a", "Investigated silvercreek envoy routing issue"),
        (s2, "sess_b", "Unrelated session b content"),
    ]:
        fp.write_text(
            json.dumps({"type": "session", "id": sid, "cwd": str(tmp_path / "repo")})
            + "\n"
            + json.dumps(
                {
                    "type": "message",
                    "id": "m1",
                    "timestamp": "2026-12-21T10:00:00Z",
                    "message": {"role": "user", "content": msg},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    rt = create_runtime(tmp_path / "data")
    try:
        rep = ingest_omp_sessions(sessions_dir, rt, session_file=s1)
        assert rep.sessions_scanned == 1
        assert rep.events_ingested == 1
    finally:
        rt.close()


def test_mcp_initialize_instructions_and_read_topic_freshness_banner(tmp_path: Path) -> None:
    _write_sample_okf(tmp_path)
    rt = create_runtime(tmp_path / "data")
    try:
        init_resp = handle_mcp_request(
            rt,
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            bound_canonical_repo=tmp_path,
        )
        assert init_resp is not None
        assert "DRIFT RULE" in init_resp["result"]["instructions"]

        topic_resp = handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "read_topic", "arguments": {"topic": "authz-svc"}},
            },
            bound_canonical_repo=tmp_path,
        )
        assert topic_resp is not None
        text = topic_resp["result"]["content"][0]["text"]
        assert "updated_at=2026-12-20T01:00:00Z" in text
        assert "claims=1" in text
        assert "HISTORICAL SUMMARY" in text
    finally:
        rt.close()


def test_cli_probe_reads_stdin_json(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        ["uv", "run", "munin", "probe", "--data-dir", str(tmp_path / "data")],  # noqa: S607
        input=json.dumps({"prompt": "ok", "repo_scope": "workspace/demo"}),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert out["inject"] is False
    assert out["reason"] == "trivial_prompt"
