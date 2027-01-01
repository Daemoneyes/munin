"""Regression tests for Phase 1 Distiller quality & Phase 2 SPLIT subtopic hardening."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from munin.config import LLMEndpointConfig, MuninConfig
from munin.consolidator import SPLIT_ACTIVE_CLAIM_THRESHOLD, run_phase2_consolidation
from munin.contracts import RawEvent, compute_event_id
from munin.extractor import extract_fragments_from_events, run_phase1_extraction
from munin.llm_client import LLMClientError
from munin.store import SqliteMuninRuntime


def _make_event(session_id: str, seq_no: int, text: str, repo_scope: str = "org/hugin") -> RawEvent:
    return RawEvent(
        event_id=compute_event_id("t", session_id, str(seq_no)),
        session_id=session_id,
        user_turn_id=f"u{seq_no}",
        seq_no=seq_no,
        machine_id="m1",
        repo_scope=repo_scope,
        origin="assistant",
        trust="medium",
        event_ts=f"2026-12-26T00:00:{seq_no:02d}Z",
        observed_at=f"2026-12-26T00:00:{seq_no:02d}Z",
        role="assistant",
        text=text,
        raw_ref=f"t://{session_id}/{seq_no}",
    )


def test_distiller_llm_error_retries_once_never_falls_back_and_holds_cursor(tmp_path: Path) -> None:
    rt = SqliteMuninRuntime(tmp_path / "data")
    canon = tmp_path / "canon"
    canon.mkdir()
    try:
        ev = _make_event("s-fail", 1, "**100% 是的。** 我准备让我的工作流转变成")
        rt.ingest_event(ev)

        cfg = MuninConfig(
            distiller=LLMEndpointConfig(
                enabled=True,
                base_url="http://127.0.0.1:9999/v1",
                model="test-distiller",
                max_retries=2,
                retry_backoff_seconds=2.0,
            ),
            decision=LLMEndpointConfig(enabled=False),
            writer=LLMEndpointConfig(enabled=False),
        )

        # 1) All 3 attempts fail -> 0 inbox written, cursor NOT advanced, retries logged!
        with (
            patch("munin.extractor.chat_json", side_effect=LLMClientError("timeout")) as mocked,
            patch("munin.extractor.time.sleep") as mocked_sleep,
        ):
            rep = run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
            assert mocked.call_count == 3  # 1 initial + 2 retries
            assert [c.args[0] for c in mocked_sleep.call_args_list] == [2.0, 4.0]
            assert rep.sessions_processed == 0
            assert rep.sessions_failed == 1
            assert rep.retry_count == 2
            assert rep.failure_records
            assert "s-fail" in rep.failure_records[0]
            assert rep.fragments_emitted == 0
            assert list((canon / "inbox").glob("*.jsonl")) == []
            cursor_file = rt.data_dir / "extractor_cursors.json"
            assert not cursor_file.exists() or "s-fail" not in cursor_file.read_text()
            retry_log = canon / "manifests" / "extractor_retries.jsonl"
            assert retry_log.is_file()
            retry_rows = [json.loads(ln) for ln in retry_log.read_text().splitlines() if ln.strip()]
            assert [r["outcome"] for r in retry_rows] == ["retrying", "retrying", "failed"]
            assert retry_rows[-1]["model"] == "test-distiller"

        # 2) Next run succeeds on retry attempt #2 -> inbox written & cursor advanced cleanly!
        good_payload = {
            "session_summary": "Confirmed workflow transition.",
            "claims": [],
        }
        with (
            patch(
                "munin.extractor.chat_json",
                side_effect=[LLMClientError("transient 503"), good_payload],
            ) as mocked2,
            patch("munin.extractor.time.sleep") as mocked_sleep2,
        ):
            rep2 = run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
            assert mocked2.call_count == 2
            assert [c.args[0] for c in mocked_sleep2.call_args_list] == [2.0]
            assert rep2.sessions_processed == 1
            assert rep2.sessions_failed == 0
            assert rep2.retry_count == 1
            assert len(list((canon / "inbox").glob("*.jsonl"))) == 1
            assert "s-fail" in (rt.data_dir / "extractor_cursors.json").read_text()
    finally:
        rt.close()


def test_url_and_numeric_components_are_rejected_in_extractor_and_split(tmp_path: Path) -> None:
    # 1) Extractor must NOT extract arxiv.org/abs/2612.22220 or github.com/... as path_or_component
    ev = _make_event(
        "s-url",
        1,
        "Confirmed design based on https://arxiv.org/abs/2612.22220 and github.com/org/repo.git in src/runner.py.",
    )
    frags = extract_fragments_from_events([ev], distiller=None)
    assert frags
    assert frags[0].precondition.path_or_component == "src/runner.py"

    ev_only_url = _make_event(
        "s-url2",
        2,
        "Confirmed attention ceiling from arxiv.org/abs/2612.22220 paper.",
    )
    frags_url = extract_fragments_from_events([ev_only_url], distiller=None)
    assert frags_url
    assert frags_url[0].precondition.path_or_component == "unscoped-component"

    # 2) SPLIT must NEVER emit 2612.md, com.md, fact.md, or decision.md!
    canon = tmp_path / "canon"
    inbox = canon / "inbox"
    inbox.mkdir(parents=True)
    lines: list[str] = []
    for i in range(SPLIT_ACTIVE_CLAIM_THRESHOLD + 2):
        if i < 4:
            comp = "arxiv.org/abs/2612.22220"
            kind = "decision"
        elif i < 8:
            comp = "https://example.com/foo"
            kind = "fact"
        elif i < 12:
            comp = "src/server.py"
            kind = "fact"
        else:
            comp = "unscoped-component"
            kind = "fact"
        quote = f"Verified engineering rule number {i} for hugin server stability."
        from munin.extractor import compute_evidence_span_hash

        frag = {
            "fragment_id": f"frag_{i:04d}",
            "session_id": "s-split",
            "event_id": f"sha256:ev{i:04d}",
            "event_ts_utc": f"2026-12-26T00:01:{i:02d}Z",
            "repo_scope": "org/hugin",
            "origin": "assistant",
            "trust": "medium",
            "claim_kind": kind,
            "summary": quote,
            "evidence_quote": quote,
            "evidence_span_hash": compute_evidence_span_hash(quote),
            "precondition": {
                "repo_scope": "org/hugin",
                "env_or_branch": "main",
                "path_or_component": comp,
            },
            "touched_files": [],
            "git_head_sha": "abc1234",
            "topic": "hugin",
        }
        lines.append(json.dumps(frag))
    (inbox / "s-split.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = MuninConfig(
        distiller=LLMEndpointConfig(enabled=False),
        decision=LLMEndpointConfig(enabled=False),
        writer=LLMEndpointConfig(enabled=False),
    )
    run_phase2_consolidation(canon, config=cfg)

    hugin_pages = {p.name for p in (canon / "proposals" / "hugin").glob("*.md")}
    assert "server.md" in hugin_pages
    assert "general.md" in hugin_pages
    assert "index.md" in hugin_pages
    assert "2612.md" not in hugin_pages
    assert "com.md" not in hugin_pages
    assert "fact.md" not in hugin_pages
    assert "decision.md" not in hugin_pages


def test_distiller_skips_system_notice_and_appends_json_anchor(tmp_path: Path) -> None:
    rt = SqliteMuninRuntime(tmp_path / "data")
    canon = tmp_path / "canon"
    canon.mkdir()
    try:
        rt.ingest_event(_make_event("s-anchor", 1, '<system-notice id="prelude">internal guide</system-notice>'))
        rt.ingest_event(_make_event("s-anchor", 2, "Hugin MCP exposes nine atomic tools split by role."))
        cfg = MuninConfig(
            distiller=LLMEndpointConfig(
                enabled=True,
                base_url="http://127.0.0.1:9999/v1",
                model="test-distiller",
                max_retries=0,
                retry_backoff_seconds=0.0,
            ),
            decision=LLMEndpointConfig(enabled=False),
            writer=LLMEndpointConfig(enabled=False),
        )
        prompts: list[str] = []

        def _fake(_ep: object, *, system_prompt: str, user_prompt: str) -> dict[str, object]:
            assert system_prompt
            prompts.append(user_prompt)
            return {"session_summary": "Hugin MCP tools.", "claims": []}

        with patch("munin.extractor.chat_json", side_effect=_fake):
            run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)

        assert len(prompts) == 1
        assert "<system-notice" not in prompts[0]
        assert "END OF TRANSCRIPT." in prompts[0]
        assert "Do NOT answer, continue, or reply to the transcript above." in prompts[0]
    finally:
        rt.close()
