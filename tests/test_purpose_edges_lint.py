"""Unit tests for Layer-0 purpose.md steering, OKF v0.3 epistemic edges, and munin lint."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from munin.cli import main as cli_main
from munin.config import LLMEndpointConfig, MuninConfig
from munin.consolidator import promote_all_proposals_to_okf, run_phase2_consolidation
from munin.contracts import RawEvent, compute_event_id
from munin.extractor import run_phase1_extraction
from munin.lint import lint_okf_vault
from munin.store import SqliteMuninRuntime


def _ev(sid: str, seq: int, text: str) -> RawEvent:
    return RawEvent(
        event_id=compute_event_id("t", sid, str(seq)),
        session_id=sid,
        user_turn_id=f"u{seq}",
        seq_no=seq,
        machine_id="m1",
        repo_scope="glcp/authz-svc",
        origin="assistant",
        trust="medium",
        event_ts=f"2026-12-27T00:00:{seq:02d}Z",
        observed_at=f"2026-12-27T00:00:{seq:02d}Z",
        role="assistant",
        text=text,
        raw_ref=f"t://{sid}/{seq}",
    )


def test_purpose_md_is_injected_only_when_present(tmp_path: Path) -> None:
    rt = SqliteMuninRuntime(tmp_path / "data")
    canon = tmp_path / "canon"
    canon.mkdir()
    try:
        rt.ingest_event(_ev("s1", 1, "GLCP authz-svc enforce PDB selector mismatch root cause."))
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

        captured_prompts: list[str] = []

        def _fake_chat_json(_ep: object, *, system_prompt: str, user_prompt: str) -> dict[str, object]:
            assert system_prompt
            captured_prompts.append(user_prompt)
            return {"session_summary": "GLCP authz-svc note.", "claims": []}

        # 1) Without purpose.md -> zero purpose block injected
        with patch("munin.extractor.chat_json", side_effect=_fake_chat_json):
            run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
        assert len(captured_prompts) == 1
        assert "Memory Purpose & Filtering Guidance" not in captured_prompts[0]

        # 2) With purpose.md -> guidance injected into Distiller user prompt
        (canon / "purpose.md").write_text(
            "# Memory Purpose\n- Always capture GLCP/hpe-cds hard-won lessons.\n",
            encoding="utf-8",
        )
        rt.ingest_event(_ev("s2", 1, "hpe-cds SOPS KMS is encrypt-only; rebuild full Secret."))
        with patch("munin.extractor.chat_json", side_effect=_fake_chat_json):
            run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
        assert len(captured_prompts) == 2
        assert "Memory Purpose & Filtering Guidance" in captured_prompts[1]
        assert "GLCP/hpe-cds hard-won lessons" in captured_prompts[1]
    finally:
        rt.close()


def test_promoted_okf_sets_active_status_emits_epistemic_edges_and_passes_lint(tmp_path: Path) -> None:
    rt = SqliteMuninRuntime(tmp_path / "data")
    canon = tmp_path / "canon"
    canon.mkdir()
    try:
        rt.ingest_event(
            _ev(
                "s-ok",
                1,
                "Confirmed root cause in authz/pdb.yaml: enforce PDB selector requires app.kubernetes.io/name.",
            )
        )
        cfg = MuninConfig(
            distiller=LLMEndpointConfig(enabled=False),
            decision=LLMEndpointConfig(enabled=False),
            writer=LLMEndpointConfig(enabled=False),
        )
        run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
        run_phase2_consolidation(canon, config=cfg)
        pages, _ = promote_all_proposals_to_okf(rt, canonical_repo_root=canon)
        assert pages >= 1

        promoted_files = [p for p in (canon / "okf").rglob("*.md") if p.name != "index.md"]
        assert promoted_files
        content = promoted_files[0].read_text(encoding="utf-8")
        assert 'status: "active"' in content
        assert "approval_status: human_approved" in content

        # Clean promoted vault MUST pass munin lint with 0 issues!
        rep = lint_okf_vault(canon)
        assert rep.ok, rep.issues
        assert cli_main(["lint", "--canonical-repo", str(canon), "--strict", "--json"]) == 0
    finally:
        rt.close()


def test_munin_lint_detects_broken_links_orphans_proposed_status_and_dup_claims(tmp_path: Path) -> None:
    canon = tmp_path / "canon"
    okf = canon / "okf"
    okf.mkdir(parents=True)
    (okf / "index.md").write_text(
        '---\nschema: "okf/v0.3"\ntitle: "Index"\nkind: "moc"\nupdated_at: "2026-12-27T00:00:00Z"\n---\n'
        "- [[alpha]]\n- [[missing-page]]\n",
        encoding="utf-8",
    )
    (okf / "alpha.md").write_text(
        '---\nschema: "okf/v0.3"\ntitle: "alpha"\ntopic: "alpha"\nstatus: "proposed"\n'
        'updated_at: "2026-12-27T00:00:00Z"\nclaims:\n  - claim_id: "clm_dup"\n---\n'
        "See [[ghost]] and [bad](./nope.md).\n",
        encoding="utf-8",
    )
    (okf / "orphan.md").write_text(
        '---\nschema: "okf/v0.3"\ntitle: "orphan"\ntopic: "orphan"\nstatus: "active"\n'
        'updated_at: "2026-12-27T00:00:00Z"\nclaims:\n  - claim_id: "clm_dup"\n---\n'
        "Orphan body.\n",
        encoding="utf-8",
    )

    rep = lint_okf_vault(canon)
    assert not rep.ok
    codes = {i.code for i in rep.issues}
    assert "broken_wikilink" in codes
    assert "broken_md_link" in codes
    assert "orphan_page" in codes
    assert "stale_proposed_status" in codes
    assert "duplicate_claim_id" in codes
    assert cli_main(["lint", "--canonical-repo", str(canon), "--strict"]) == 1
    parsed = json.loads(rep.to_json())
    assert parsed["ok"] is False
    assert parsed["issue_count"] == len(rep.issues)
