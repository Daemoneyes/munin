"""Layer 1.5 Verifier: Sleep Consolidation Contract (Decision pure-label + Writer MERGE + CJK + OKF v0.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from munin import consolidator, extractor
from munin.config import LLMEndpointConfig, MuninConfig
from munin.contracts import RawEvent, compute_event_id
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime


def test_multilingual_cjk_and_ascii_tokenization() -> None:
    """CJK bigrams + ASCII words must produce non-zero overlap for Chinese claims."""
    t1 = consolidator._tokens("模型列表从 config.yml 读取渲染")
    t2 = consolidator._tokens("模型列表由 config.yml 配置加载")
    assert "模型" in t1
    assert "列表" in t1
    assert "config.yml" in t1
    sim = consolidator._jaccard_sets(t1, t2)
    assert sim >= 0.25


def test_decision_pure_label_merge_invokes_writer_and_preserves_supporting_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision outputs ONLY discrete label (`MERGE`); `[writer]` synthesizes merged English summary."""
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        repo = tmp_path / "canon"
        t1 = "2026-04-01T10:00:00+00:00"
        t2 = "2026-04-01T10:05:00+00:00"
        e1 = RawEvent(
            event_id=compute_event_id("v", "s-merge", "1"),
            session_id="s-merge",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t1,
            observed_at=t1,
            role="user",
            text="Envoy rate limit on prod-us-east-2 deploy/istio/ratelimit.yaml is 1200 req/s.",
            raw_ref="v://1",
            touched_files=("deploy/istio/ratelimit.yaml",),
            branch="prod-us-east-2",
        )
        e2 = RawEvent(
            event_id=compute_event_id("v", "s-merge", "2"),
            session_id="s-merge",
            user_turn_id="u2",
            seq_no=2,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t2,
            observed_at=t2,
            role="user",
            text="Envoy rate limit on prod-us-east-2 deploy/istio/ratelimit.yaml uses burst 2400.",
            raw_ref="v://2",
            touched_files=("deploy/istio/ratelimit.yaml",),
            branch="prod-us-east-2",
        )
        rt.ingest_event(e1)
        rt.ingest_event(e2)
        extractor.run_phase1_extraction(rt, canonical_repo_root=repo)

        called_models: list[str] = []

        def fake_chat_json(endpoint: LLMEndpointConfig, **_kwargs: object) -> object:
            called_models.append(endpoint.model)
            if endpoint.model == "gemma4-31b-it":
                return {"op": "MERGE"}
            if endpoint.model == "writer-model":
                return {
                    "summary": (
                        "Envoy rate limit on prod-us-east-2 deploy/istio/ratelimit.yaml "
                        "is 1200 req/s with burst 2400."
                    )
                }
            raise AssertionError(f"Unexpected model: {endpoint.model}")

        monkeypatch.setattr(consolidator, "chat_json", fake_chat_json)
        cfg = MuninConfig(
            decision=LLMEndpointConfig(
                enabled=True, base_url="http://decision.local/v1", model="gemma4-31b-it"
            ),
            writer=LLMEndpointConfig(
                enabled=True, base_url="http://copilot.local/v1", model="writer-model"
            ),
        )
        cons = consolidator.run_phase2_consolidation(repo, config=cfg)

        assert cons.op_counts["MERGE"] == 1
        assert called_models == ["gemma4-31b-it", "writer-model"]

        md_text = Path(cons.proposal_paths[0]).read_text(encoding="utf-8")
        assert "## Key Facts & Architecture" in md_text or "## Overview" in md_text
        assert "1200 req/s with burst 2400." in md_text
        # Machine provenance stays in YAML frontmatter, NOT cluttering the human Markdown body!
        fm_end = md_text.index("\n---\n", 4)
        body = md_text[fm_end + 5 :]
        assert "evidence_quote:" in md_text[:fm_end]
        assert "[claim_id:" not in body
        assert "sha256:" not in body
        assert (repo / "proposals" / "index.md").is_file()
    finally:
        rt.close()


def test_cross_env_supersede_blocked_even_when_decision_returns_supersede(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0% False SUPERSEDE: staging claim MUST NEVER supersede a prod claim even if decision node says SUPERSEDE."""
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        repo = tmp_path / "canon"
        t1 = "2026-04-01T10:00:00+00:00"
        t2 = "2026-04-01T10:05:00+00:00"
        e_prod = RawEvent(
            event_id=compute_event_id("v", "s-env", "1"),
            session_id="s-env",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t1,
            observed_at=t1,
            role="user",
            text="Cache TTL on prod deploy/cache.yaml is 60 seconds.",
            raw_ref="v://1",
            touched_files=("deploy/cache.yaml",),
            branch="prod",
        )
        e_staging = RawEvent(
            event_id=compute_event_id("v", "s-env", "2"),
            session_id="s-env",
            user_turn_id="u2",
            seq_no=2,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t2,
            observed_at=t2,
            role="user",
            text="Cache TTL on staging deploy/cache.yaml is 10 seconds.",
            raw_ref="v://2",
            touched_files=("deploy/cache.yaml",),
            branch="staging",
        )
        rt.ingest_event(e_prod)
        rt.ingest_event(e_staging)
        extractor.run_phase1_extraction(rt, canonical_repo_root=repo)

        monkeypatch.setattr(
            consolidator, "chat_json", lambda *_a, **_kw: {"op": "SUPERSEDE"}
        )
        cfg = MuninConfig(
            decision=LLMEndpointConfig(
                enabled=True, base_url="http://decision.local/v1", model="gemma4-31b-it"
            )
        )
        cons = consolidator.run_phase2_consolidation(repo, config=cfg)

        assert cons.op_counts["SUPERSEDE"] == 0
        assert cons.op_counts["APPEND"] == 2
    finally:
        rt.close()


def test_topic_first_cross_cwd_clustering_and_decision_alias_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claims about the same topic from different cwds cluster on ONE page with repo_tags, and aliases merge."""
    from munin.topics import TopicRegistry, load_topic_registry

    reg = TopicRegistry()
    reg.register("tern", "Tern terminal and reverse forwarding")
    reg.add_alias("tern-proxy", "tern")
    assert reg.resolve("TERN_PROXY") == "tern"

    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        repo = tmp_path / "canon"
        t1 = "2026-04-01T10:00:00+00:00"
        t2 = "2026-04-01T10:05:00+00:00"
        # Same subject ('tern'), two different session cwds!
        e1 = RawEvent(
            event_id=compute_event_id("v", "s-t1", "1"),
            session_id="s-t1",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="acme/api-gateway",
            origin="user_direct",
            trust="high",
            event_ts=t1,
            observed_at=t1,
            role="user",
            text="Tern reverse forwarding uses QUIC bi-streams with VERSION 9.",
            raw_ref="v://1",
            branch="main",
        )
        e2 = RawEvent(
            event_id=compute_event_id("v", "s-t2", "1"),
            session_id="s-t2",
            user_turn_id="u1",
            seq_no=1,
            machine_id="m1",
            repo_scope="private/workspace",
            origin="user_direct",
            trust="high",
            event_ts=t2,
            observed_at=t2,
            role="user",
            text="Tern reverse forwarding listens on loopback 127.0.0.1 only.",
            raw_ref="v://2",
            branch="main",
        )
        rt.ingest_event(e1)
        rt.ingest_event(e2)

        def fake_distill(_ep: object, *, user_prompt: str, **_kw: object) -> object:
            if e1.event_id in user_prompt:
                return [
                    {
                        "source_event_id": e1.event_id,
                        "topic": "tern",
                        "claim_kind": "fact",
                        "summary": "Tern reverse forwarding uses QUIC bi-streams with VERSION 9.",
                        "evidence_quote": "Tern reverse forwarding uses QUIC bi-streams with VERSION 9.",
                        "env_or_branch": "main",
                        "path_or_component": "remote.proto",
                    }
                ]
            return [
                {
                    "source_event_id": e2.event_id,
                    "topic": "tern-proxy",
                    "claim_kind": "fact",
                    "summary": "Tern reverse forwarding listens on loopback 127.0.0.1 only.",
                    "evidence_quote": "Tern reverse forwarding listens on loopback 127.0.0.1 only.",
                    "env_or_branch": "main",
                    "path_or_component": "remote.proto",
                }
            ]

        monkeypatch.setattr(extractor, "chat_json", fake_distill)
        dist_cfg = MuninConfig(
            distiller=LLMEndpointConfig(
                enabled=True, base_url="http://copilot.local/v1", model="claude-haiku-5.5"
            )
        )
        extractor.run_phase1_extraction(rt, canonical_repo_root=repo, config=dist_cfg)

        def fake_decision(_ep: object, *, system_prompt: str, **_kw: object) -> object:
            if "Topic Registry Classifier" in system_prompt:
                return {"decision": "MERGE_TOPIC"}
            return {"op": "APPEND"}

        monkeypatch.setattr(consolidator, "chat_json", fake_decision)
        dec_cfg = MuninConfig(
            decision=LLMEndpointConfig(
                enabled=True, base_url="http://decision.local/v1", model="gemma4-31b-it"
            )
        )
        cons = consolidator.run_phase2_consolidation(repo, config=dec_cfg)

        # Both claims from different cwds MUST land on ONE canonical 'tern' Concept Page!
        assert len(cons.proposal_paths) == 1
        md = Path(cons.proposal_paths[0]).read_text(encoding="utf-8")
        assert 'topic: "tern"' in md
        assert '"acme/api-gateway"' in md
        assert '"private/workspace"' in md

        saved_reg = load_topic_registry(repo)
        assert saved_reg.resolve("tern-proxy") == "tern"
        assert "tern" in saved_reg.topics
    finally:
        rt.close()


def test_systemone_decision_and_auto_two_level_split_at_30_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native `/v1/systemone` drives MERGE, and >=30 active claims trigger two-level `<topic>/index.md` SPLIT."""
    rt = create_runtime(tmp_path / "state")
    assert isinstance(rt, SqliteMuninRuntime)
    try:
        repo = tmp_path / "canon"
        # Seed 31 distinct active claims under topic 'munin' across two components -> triggers SPLIT!
        for i in range(31):
            ts = f"2026-04-01T10:{i:02d}:00+00:00"
            comp = "src/munin/recall.py" if i < 16 else "src/munin/store.py"
            rt.ingest_event(
                RawEvent(
                    event_id=compute_event_id("v", "s-split", str(i)),
                    session_id="s-split",
                    user_turn_id=f"u-{i}",
                    seq_no=i + 1,
                    machine_id="m1",
                    repo_scope="private/munin",
                    origin="user_direct",
                    trust="high",
                    event_ts=ts,
                    observed_at=ts,
                    role="user",
                    text=f"Confirmed architectural invariant #{i} for component_{i} referencing tern.",
                    raw_ref=f"v://{i}",
                    touched_files=(comp,),
                    branch="main",
                )
            )
        extractor.run_phase1_extraction(rt, canonical_repo_root=repo)

        monkeypatch.setattr(
            consolidator, "systemone_choice", lambda *_a, **_kw: ("APPEND", 0.92)
        )
        cfg = MuninConfig(
            decision=LLMEndpointConfig(
                enabled=True,
                api="systemone",
                base_url="http://decision.local",
                model="decision-31b",
            )
        )
        cons = consolidator.run_phase2_consolidation(repo, config=cfg)

        assert cons.op_counts["SPLIT"] == 1
        assert (repo / "proposals" / "index.md").is_file()
        assert (repo / "proposals" / "munin" / "index.md").is_file()
        assert (repo / "proposals" / "munin" / "recall.md").is_file()
        assert (repo / "proposals" / "munin" / "store.md").is_file()
        hub_md = (repo / "proposals" / "munin" / "index.md").read_text(encoding="utf-8")
        assert "[[munin/recall|recall]]" in hub_md
        assert "[[munin/store|store]]" in hub_md
    finally:
        rt.close()
