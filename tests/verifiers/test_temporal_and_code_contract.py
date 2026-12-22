"""Layer 1 Verifier: SUPERSEDE reverse lookup, stale-code warnings, and contested facts."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path

import pytest

from munin.contracts import ClaimSourceLink, MuninRuntimeProtocol, RecallRequest
from tests.fixtures.synthetic_omp_sessions import build_synthetic_omp_events_by_bucket


def _run_git(repo_dir: Path, *args: str) -> str:
    git = shutil.which("git")
    assert git is not None, "git executable is required for stale-code verifier"
    out = subprocess.run(  # noqa: S603
        [git, *args],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def _init_temp_git_repo(repo_dir: Path) -> str:
    """Create a real temporary git repo with one committed file and return HEAD SHA."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _run_git(repo_dir, "init", "-b", "main")
    _run_git(repo_dir, "config", "user.email", "test@munin.local")
    _run_git(repo_dir, "config", "user.name", "Munin Test")
    target = repo_dir / "pkg" / "ratelimit" / "config.go"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("package ratelimit\nconst DefaultBurst = 2\n", encoding="utf-8")
    unrelated = repo_dir / "README.md"
    unrelated.write_text("# api-gateway\n", encoding="utf-8")
    _run_git(repo_dir, "add", ".")
    _run_git(repo_dir, "commit", "-m", "initial")
    return _run_git(repo_dir, "rev-parse", "HEAD")


@pytest.mark.verifier
@pytest.mark.invariant("TMP-01")
def test_raw_only_collapses_superseded_event_and_exposes_history_when_requested(
    runtime: MuninRuntimeProtocol,
) -> None:
    by_bucket = build_synthetic_omp_events_by_bucket()
    old_ev = by_bucket[1][0]
    new_ev = by_bucket[3][0]
    runtime.ingest_event(old_ev)
    runtime.ingest_event(new_ev)
    runtime.link_claim_source(
        ClaimSourceLink(
            claim_id="clm_001",
            event_id=old_ev.event_id,
            relation="supports",
            claim_status="deprecated",
            superseded_by="clm_002",
            reason="Disproved by load test; root cause was fan-out retry storm",
        )
    )
    runtime.link_claim_source(
        ClaimSourceLink(
            claim_id="clm_002",
            event_id=new_ev.event_id,
            relation="supports",
            claim_status="active",
        )
    )

    # Default view: superseded raw text must be collapsed / not returned verbatim; replacement present.
    default_resp = runtime.recall(
        RecallRequest(queries=("gin RL 300 prod-us-east-2",), repo_scope="acme/api-gateway")
    )
    assert any(h.event_id == new_ev.event_id for h in default_resp.hits)
    for h in default_resp.hits:
        if h.event_id == old_ev.event_id:
            assert h.status == "deprecated"
            assert "lowering gin RL to 300" not in h.snippet

    # Historical view (include_superseded=True): MUST return deprecated hit with replacement metadata.
    hist_resp = runtime.recall(
        RecallRequest(
            queries=("gin RL 300 prod-us-east-2",),
            repo_scope="acme/api-gateway",
            include_superseded=True,
        )
    )
    hist_old = [h for h in hist_resp.hits if h.event_id == old_ev.event_id]
    assert len(hist_old) == 1
    assert hist_old[0].status == "deprecated"
    assert hist_old[0].superseded_by == "clm_002"
    assert hist_old[0].supersede_reason is not None


@pytest.mark.verifier
@pytest.mark.invariant("TMP-02")
def test_objective_fact_conflict_is_marked_contested_with_both_sides(
    runtime: MuninRuntimeProtocol,
) -> None:
    by_bucket = build_synthetic_omp_events_by_bucket()
    ev_a, ev_b = by_bucket[1][0], by_bucket[3][0]
    runtime.ingest_event(ev_a)
    runtime.ingest_event(ev_b)
    runtime.link_claim_source(
        ClaimSourceLink(
            claim_id="clm_a",
            event_id=ev_a.event_id,
            relation="supports",
            claim_status="contested",
        )
    )
    runtime.link_claim_source(
        ClaimSourceLink(
            claim_id="clm_b",
            event_id=ev_b.event_id,
            relation="supports",
            claim_status="contested",
        )
    )
    resp = runtime.recall(RecallRequest(queries=("prod-us-east-2 RL",), repo_scope="acme/api-gateway"))
    contested = [h for h in resp.hits if h.status == "contested"]
    assert {h.event_id for h in contested} >= {ev_a.event_id, ev_b.event_id}


@pytest.mark.verifier
@pytest.mark.invariant("TMP-03")
def test_stale_code_warning_tracks_real_git_history_and_dirty_edits(
    runtime: MuninRuntimeProtocol,
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "api-gateway"
    base_sha = _init_temp_git_repo(repo_dir)
    by_bucket = build_synthetic_omp_events_by_bucket()
    code_ev = dataclasses.replace(by_bucket[4][0], git_head_sha=base_sha)
    runtime.ingest_event(code_ev)

    req = RecallRequest(
        queries=("burst factor config.go",),
        repo_scope="acme/api-gateway",
        worktree_root=repo_dir,
    )

    # 1. Clean repo at recorded SHA -> NO warning.
    clean_hits = [h for h in runtime.recall(req).hits if h.event_id == code_ev.event_id]
    assert len(clean_hits) == 1
    assert clean_hits[0].stale_code_warning is None

    # 2. Unrelated file changed -> STILL NO warning.
    (repo_dir / "README.md").write_text("# updated readme\n", encoding="utf-8")
    unrelated_hits = [h for h in runtime.recall(req).hits if h.event_id == code_ev.event_id]
    assert len(unrelated_hits) == 1
    assert unrelated_hits[0].stale_code_warning is None

    # 3. Dirty edit on touched file -> WARNING attached.
    touched = repo_dir / "pkg" / "ratelimit" / "config.go"
    touched.write_text("package ratelimit\nconst DefaultBurst = 4\n", encoding="utf-8")
    dirty_hits = [h for h in runtime.recall(req).hits if h.event_id == code_ev.event_id]
    assert len(dirty_hits) == 1
    assert dirty_hits[0].stale_code_warning is not None

    # 4. Committed edit on touched file -> WARNING attached.
    _run_git(repo_dir, "add", ".")
    _run_git(repo_dir, "commit", "-m", "bump burst")
    committed_hits = [h for h in runtime.recall(req).hits if h.event_id == code_ev.event_id]
    assert len(committed_hits) == 1
    assert committed_hits[0].stale_code_warning is not None
