"""Unit tests for config.toml loader, Phase 1 LLM Distiller, and Phase 2 Decision Decision Node."""

from __future__ import annotations

from pathlib import Path

import pytest

from munin import consolidator, extractor
from munin.config import LLMEndpointConfig, MuninConfig, load_config
from munin.contracts import RawEvent, compute_event_id
from munin.llm_client import _extract_json_payload
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime


def test_load_config_toml_and_key_file_resolution(tmp_path: Path) -> None:
    key_file = tmp_path / "decision.key"
    key_file.write_text("dummy-test-key-value\n", encoding="utf-8")

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f"""
[distiller]
enabled = true
base_url = "http://127.0.0.1:4001/v1"
model = "github-copilot/gemini-helium"

[decision]
enabled = true
base_url = "http://decision-lab.example/v1"
model = "gemma4-31b-it"
api_key_file = "{key_file}"
""",
        encoding="utf-8",
    )

    cfg = load_config(config_path=cfg_path)
    assert cfg.distiller.enabled is True
    assert cfg.distiller.model == "github-copilot/gemini-helium"
    assert cfg.decision.enabled is True
    assert cfg.decision.model == "gemma4-31b-it"
    assert cfg.decision.resolve_api_key() == "dummy-test-key-value"


def test_extract_json_payload_handles_fences_and_prose() -> None:
    assert _extract_json_payload('```json\n[{"op": "SKIP"}]\n```') == [{"op": "SKIP"}]
    assert _extract_json_payload('Here is the result: {"op": "MERGE", "reason": "ok"}') == {
        "op": "MERGE",
        "reason": "ok",
    }


def test_phase1_llm_distiller_rejects_hallucinated_quotes_and_preserves_trust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t1 = "2026-04-01T10:00:00+00:00"
    ev = RawEvent(
        event_id=compute_event_id("t", "s-llm", "1"),
        session_id="s-llm",
        user_turn_id="u1",
        seq_no=1,
        machine_id="m1",
        repo_scope="acme/api-gateway",
        origin="assistant",
        trust="medium",
        event_ts=t1,
        observed_at=t1,
        role="assistant",
        text=(
            "Let me check the logs first. Confirmed root cause: Envoy rate limit on "
            "prod-us-east-2 was raised to 1200 req/s in deploy/istio/ratelimit.yaml."
        ),
        raw_ref="t://1",
        touched_files=("deploy/istio/ratelimit.yaml",),
        branch="prod-us-east-2",
    )

    def fake_chat_json(*_args: object, **_kwargs: object) -> object:
        return [
            {
                "source_event_id": ev.event_id,
                "claim_kind": "decision",
                "summary": "Envoy rate limit on prod-us-east-2 raised to 1200 req/s.",
                "evidence_quote": "Envoy rate limit on prod-us-east-2 was raised to 1200 req/s",
                "env_or_branch": "prod-us-east-2",
                "path_or_component": "deploy/istio/ratelimit.yaml",
            },
            # Hallucinated quote (not in ev.text) -> MUST be rejected deterministically!
            {
                "source_event_id": ev.event_id,
                "claim_kind": "fact",
                "summary": "Hallucinated Redis timeout.",
                "evidence_quote": "Redis timeout is 999 seconds everywhere",
                "env_or_branch": "prod-us-east-2",
                "path_or_component": "deploy/redis.yaml",
            },
        ]

    monkeypatch.setattr(extractor, "chat_json", fake_chat_json)
    ep = LLMEndpointConfig(
        enabled=True,
        base_url="http://127.0.0.1:4001/v1",
        model="github-copilot/gemini-helium",
    )
    frags = extractor.extract_fragments_from_events([ev], distiller=ep)
    assert len(frags) == 1
    assert frags[0].summary == "Envoy rate limit on prod-us-east-2 raised to 1200 req/s."
    assert frags[0].origin == "assistant"
    assert frags[0].trust == "medium"


def test_phase2_decision_node_enforces_trust_rank_even_if_llm_says_supersede(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        repo = tmp_path / "canon"
        t1 = "2026-04-01T10:00:00+00:00"
        t2 = "2026-04-01T10:05:00+00:00"
        t3 = "2026-04-01T10:10:00+00:00"

        # 1. user_direct (high) establishes baseline
        e1 = RawEvent(
            event_id=compute_event_id("t", "s-dec", "1"),
            session_id="s-dec",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t1,
            observed_at=t1,
            role="user",
            text="Cache TTL on prod-us-east-2 deploy/cache.yaml is set to 60 seconds.",
            raw_ref="t://1",
            touched_files=("deploy/cache.yaml",),
            branch="prod-us-east-2",
        )
        # 2. assistant (medium) proposes different TTL -> even if decision LLM says SUPERSEDE, trust rank blocks it!
        e2 = RawEvent(
            event_id=compute_event_id("t", "s-dec", "2"),
            session_id="s-dec",
            user_turn_id="u2",
            seq_no=2,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="assistant",
            trust="medium",
            event_ts=t2,
            observed_at=t2,
            role="assistant",
            text="Cache TTL on prod-us-east-2 deploy/cache.yaml should be 30 seconds.",
            raw_ref="t://2",
            touched_files=("deploy/cache.yaml",),
            branch="prod-us-east-2",
        )
        # 3. user_direct (high) confirms new TTL -> decision LLM SUPERSEDE is allowed!
        e3 = RawEvent(
            event_id=compute_event_id("t", "s-dec", "3"),
            session_id="s-dec",
            user_turn_id="u3",
            seq_no=3,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t3,
            observed_at=t3,
            role="user",
            text="Cache TTL on prod-us-east-2 deploy/cache.yaml updated to 120 seconds.",
            raw_ref="t://3",
            touched_files=("deploy/cache.yaml",),
            branch="prod-us-east-2",
        )
        for ev in (e1, e2, e3):
            rt.ingest_event(ev)

        extractor.run_phase1_extraction(rt, canonical_repo_root=repo)

        monkeypatch.setattr(
            consolidator,
            "chat_json",
            lambda *_a, **_kw: {"op": "SUPERSEDE", "reason": "newer TTL value"},
        )
        cfg = MuninConfig(
            decision=LLMEndpointConfig(
                enabled=True,
                base_url="http://decision-lab.example/v1",
                model="gemma4-31b-it",
            )
        )
        cons = consolidator.run_phase2_consolidation(repo, config=cfg)

        sup_decs = [d for d in cons.decisions if d.op == "SUPERSEDE"]
        # e2 (medium) MUST NOT supersede e1 (high); ONLY e3 (high) supersedes!
        assert len(sup_decs) == 1
        assert sup_decs[0].event_id == e3.event_id
        assert sup_decs[0].reason == "decision_node:newer TTL value"
    finally:
        rt.close()
