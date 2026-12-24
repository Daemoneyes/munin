"""Tests for metadata-only telemetry_events recording and `munin stats` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from munin.config import LLMEndpointConfig
from munin.contracts import RawEvent, compute_event_id
from munin.ingest_omp import ingest_omp_sessions
from munin.llm_client import LLMClientError
from munin.mcp_server import handle_mcp_request
from munin.probe import run_turn_probe
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime


def test_telemetry_records_probe_mcp_ingest_without_prompt_text(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    canon = tmp_path / "canon"
    (canon / "okf").mkdir(parents=True)
    (canon / "okf" / "demo.md").write_text(
        '---\nupdated_at: "2026-12-22T00:00:00Z"\nrepo_tags:\n  - "workspace/demo"\nclaims:\n  - claim_id: "c1"\n---\n# demo\n',
        encoding="utf-8",
    )

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    sf = sessions_dir / "s1.jsonl"
    sf.write_text(
        json.dumps({"type": "session", "id": "s1", "cwd": "/workspace/demo"})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "timestamp": "2026-12-22T08:00:00Z",
                "message": {"role": "user", "content": "Fixed istio envoy 429 ratelimit storm"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rt = create_runtime(data_dir)
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        # 1. Single-file ingest
        rep = ingest_omp_sessions(sessions_dir, rt, session_file=sf)
        assert rep.events_ingested == 1

        # 2. Probes: trivial, approved, dropped, timeout
        ep = LLMEndpointConfig(
            enabled=True,
            api="systemone",
            base_url="http://127.0.0.1:9999/v1/systemone",
            model="karpo",
        )
        secret_prompt = "SECRET_PROMPT_PHRASE_XYZ investigate istio 429 ratelimit"
        run_turn_probe(rt, prompt="ok", repo_scope="/workspace/demo")
        with patch("munin.probe.systemone_choice", return_value=("INJECT", 0.9)):
            run_turn_probe(rt, prompt=secret_prompt, repo_scope="/workspace/demo", decision_endpoint=ep)
        with patch("munin.probe.systemone_choice", return_value=("DROP", 0.95)):
            run_turn_probe(rt, prompt=secret_prompt, repo_scope="/workspace/demo", decision_endpoint=ep)
        with patch("munin.probe.systemone_choice", side_effect=LLMClientError("timeout")):
            run_turn_probe(rt, prompt=secret_prompt, repo_scope="/workspace/demo", decision_endpoint=ep)

        # 3. MCP calls: recall hit, recall zero-hit, inspect_raw ACL denied
        handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {"queries": ["istio ratelimit"]}},
            },
            bound_repo_scope="workspace/demo",
            bound_canonical_repo=canon,
        )
        handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {"queries": ["nonexistent_xyz_token"]}},
            },
            bound_repo_scope="workspace/demo",
            bound_canonical_repo=canon,
        )
        handle_mcp_request(
            rt,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "inspect_raw",
                    "arguments": {"event_id": "sha256:aaa", "allowed_repo_scope": "workspace/demo"},
                },
            },
            bound_repo_scope="workspace/other",
            bound_canonical_repo=canon,
        )

        # Verify raw prompt text NEVER leaks into telemetry_events
        raw_payloads = rt._conn.execute("SELECT payload_json FROM telemetry_events;").fetchall()
        assert all("SECRET_PROMPT_PHRASE_XYZ" not in str(r["payload_json"]) for r in raw_payloads)

        summary = rt.summarize_telemetry(days=7)
        assert summary["probe"]["total"] == 4
        assert summary["probe"]["trivial_skipped"] == 1
        assert summary["probe"]["decision_approved"] == 1
        assert summary["probe"]["decision_dropped"] == 1
        assert summary["probe"]["decision_timeout"] == 1
        assert summary["probe"]["injected"] == 2  # 1 approved + 1 timeout fallback
        assert summary["mcp"]["recall_calls"] == 2
        assert summary["mcp"]["recall_zero_hit_rate"] == 0.5
        assert summary["mcp"]["acl_denied"] == 1
        assert summary["ingest"]["runs"] == 1
        assert summary["ingest"]["single_file_runs"] == 1
        assert summary["ingest"]["events_ingested"] == 1
    finally:
        rt.close()

    # 4. Verify `munin stats --json` CLI
    munin_bin = str(Path(sys.executable).parent / "munin")
    proc = subprocess.run(  # noqa: S603
        [munin_bin, "stats", "--data-dir", str(data_dir), "--days", "7", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = json.loads(proc.stdout)
    assert cli_out["probe"]["total"] == 4
    assert cli_out["mcp"]["total_calls"] == 3

    # Touch unused import guard check
    _ = RawEvent
    _ = compute_event_id
