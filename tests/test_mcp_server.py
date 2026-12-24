"""Integration tests for the 2-tool read-only stdio MCP server and stdin CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from munin.cli import main as cli_main
from munin.mcp_server import serve_stdio
from munin.runtime import create_runtime
from tests.fixtures.synthetic_omp_sessions import build_synthetic_omp_events


def test_mcp_server_exposes_strictly_two_readonly_tools_and_serves_recall_and_inspect(
    tmp_path: Path,
) -> None:
    rt = create_runtime(tmp_path)
    events = build_synthetic_omp_events()
    for ev in events:
        rt.ingest_event(ev)

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "recall",
                "arguments": {
                    "queries": ["istio-ingressgateway"],
                    "repo_scope": "acme/api-gateway",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_raw",
                "arguments": {
                    "event_id": events[0].event_id,
                    "allowed_repo_scope": "acme/api-gateway",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "inspect_raw",
                "arguments": {
                    "event_id": events[0].event_id,
                    "allowed_repo_scope": "other/repo",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "forget", "arguments": {"target_id": events[0].event_id}},
        },
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_buf = io.StringIO()

    rc = serve_stdio(rt, in_stream=in_buf, out_stream=out_buf)
    assert rc == 0

    responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    # Notification produces no response -> 6 responses for 6 requests with IDs
    assert len(responses) == 6

    # id=1 initialize
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "munin"

    # id=2 tools/list: strictly 3 read-only tools (read_topic, recall, inspect_raw)
    tools = responses[1]["result"]["tools"]
    assert {t["name"] for t in tools} == {"read_topic", "recall", "inspect_raw"}
    assert len(tools) == 3

    # id=3 recall
    recall_payload = json.loads(responses[2]["result"]["content"][0]["text"])
    assert responses[2]["result"]["isError"] is False
    assert any(h["event_id"] == events[0].event_id for h in recall_payload["hits"])
    assert "UNTRUSTED HISTORICAL CONTEXT" in recall_payload["untrusted_data_banner"]

    # id=4 inspect_raw allowed
    ins_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert responses[3]["result"]["isError"] is False
    assert ins_payload["text_availability"] == "available"
    assert ins_payload["thinking_availability"] == "unavailable"

    # id=5 inspect_raw cross-repo denied
    assert responses[4]["result"]["isError"] is True
    assert "ACL denied" in responses[4]["result"]["content"][0]["text"]

    # id=6 unknown tool (forget must NOT be exposed over MCP)
    assert responses[5]["error"]["code"] == -32601


def test_cli_recall_reads_json_from_stdin_and_never_takes_query_in_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rt = create_runtime(tmp_path)
    ev = build_synthetic_omp_events()[0]
    rt.ingest_event(ev)

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps({"queries": ["istio-ingressgateway"], "repo_scope": "acme/api-gateway"})),
    )
    rc = cli_main(["recall", "--data-dir", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert any(h["event_id"] == ev.event_id for h in out["hits"])


def test_mcp_progressive_read_topic_compact_ai_ref_and_traversal_block(tmp_path: Path) -> None:
    rt = create_runtime(tmp_path / "state")
    canon = tmp_path / "canon"
    okf = canon / "okf"
    okf.mkdir(parents=True)
    (okf / "index.md").write_text("# Index\n- [[tern]]\n", encoding="utf-8")
    (okf / "tern.md").write_text(
        '---\nupdated_at: "2026-12-23T00:00:00Z"\nclaims:\n'
        '  - claim_id: "clm_t1"\n    status: "active"\n    kind: "fact"\n    trust: "high"\n'
        '    supporting_event_count: 2\n    source_event_id: "sha256:aaa111"\n'
        '    summary: "Remote host is 10.0.0.10"\n    precondition: {env: "lab", component: "ssh"}\n'
        "---\n# tern\nHUMAN_PROSE_ONLY_SECTION\n",
        encoding="utf-8",
    )
    (canon / "secret.md").write_text("TOP SECRET", encoding="utf-8")

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_topic", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_topic", "arguments": {"topic": "tern"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_topic", "arguments": {"topic": "tern", "include_wiki": True}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "read_topic", "arguments": {"topic": "../secret"}}},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out_buf = io.StringIO()
    assert serve_stdio(rt, bound_canonical_repo=canon, in_stream=in_buf, out_stream=out_buf) == 0
    resps = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    # id=1: omitted topic -> L0 Root MOC
    assert "[[tern]]" in resps[0]["result"]["content"][0]["text"]
    # id=2: default compact AI reference (omits human prose & verbose YAML keys)
    compact_txt = resps[1]["result"]["content"][0]["text"]
    assert "[fact|high|x2] (ssh) Remote host is 10.0.0.10 | event_id: sha256:aaa111" in compact_txt
    assert "HUMAN_PROSE_ONLY_SECTION" not in compact_txt
    assert "supporting_event_count" not in compact_txt
    # id=3: include_wiki=True appends human prose
    assert "HUMAN_PROSE_ONLY_SECTION" in resps[2]["result"]["content"][0]["text"]
    # id=4: traversal blocked
    assert resps[3]["result"]["isError"] is True
    assert "TOP SECRET" not in resps[3]["result"]["content"][0]["text"]


def test_mcp_accepts_explicit_null_for_optional_arguments(tmp_path: Path) -> None:
    """Models using strict tool schemas frequently emit explicit JSON null for optional fields."""
    rt = create_runtime(tmp_path / "state")
    ev = build_synthetic_omp_events()[0]
    rt.ingest_event(ev)
    try:
        req = {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "recall",
                "arguments": {
                    "queries": ["istio-ingressgateway"],
                    "repo_scope": None,
                    "session_id": None,
                    "current_session_id": None,
                    "time_from": None,
                    "time_to": None,
                    "exclude_sessions": None,
                    "cursor": None,
                    "max_tokens": None,
                    "include_superseded": None,
                },
            },
        }
        in_buf = io.StringIO(json.dumps(req) + "\n")
        out_buf = io.StringIO()
        assert serve_stdio(rt, in_stream=in_buf, out_stream=out_buf) == 0
        resp = json.loads(out_buf.getvalue().strip())
        assert "result" in resp
        assert resp["result"]["isError"] is False
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert any(h["event_id"] == ev.event_id for h in payload["hits"])
    finally:
        rt.close()
