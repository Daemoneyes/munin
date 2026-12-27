"""P1 tests: canonical git common-dir repo identity, branch/worktree capture, stale decoupling, and migration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from munin.contracts import RawEvent, RecallRequest, compute_event_id
from munin.ingest_omp import ingest_omp_sessions
from munin.repo_identity import clear_identity_cache, resolve_git_identity
from munin.store import SqliteMuninRuntime

REPO_ROOT = Path(__file__).resolve().parent.parent
CONNECTOR_TS = REPO_ROOT / "connectors" / "omp" / "index.ts"


def _git(cwd: Path, *args: str) -> str:
    git_bin = shutil.which("git")
    assert git_bin is not None, "git required for P1 worktree tests"
    proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo_with_worktree(tmp_path: Path) -> tuple[Path, Path, str]:
    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    _git(main_repo, "init", "-b", "main")
    _git(main_repo, "config", "user.email", "test@example.com")
    _git(main_repo, "config", "user.name", "Test")
    (main_repo / "app.py").write_text("print('v1')\n", encoding="utf-8")
    _git(main_repo, "add", "app.py")
    _git(main_repo, "commit", "-m", "initial")
    sha = _git(main_repo, "rev-parse", "HEAD")

    wt = tmp_path / "wt-feature"
    _git(main_repo, "worktree", "add", "-b", "feat/p1-branch", str(wt))
    clear_identity_cache()
    return main_repo.resolve(), wt.resolve(), sha


def test_p1_linked_worktree_shares_canonical_repo_scope_and_captures_branch(tmp_path: Path) -> None:
    main_repo, wt, sha = _init_repo_with_worktree(tmp_path)

    main_id = resolve_git_identity(str(main_repo))
    wt_id = resolve_git_identity(str(wt))
    assert main_id.repo_scope == wt_id.repo_scope == str(main_repo).lstrip("/")
    assert main_id.branch == "main"
    assert wt_id.branch == "feat/p1-branch"
    assert wt_id.git_head_sha == sha
    assert wt_id.worktree_path == str(wt).lstrip("/")

    # Ingest a session from the linked worktree and recall from canonical scope
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    sess_file = sessions_dir / "sess_wt.jsonl"
    sess_file.write_text(
        json.dumps({"type": "session", "id": "sess_wt", "cwd": str(wt)})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "timestamp": "2026-12-25T01:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Resolved quartz_worktree_deadlock in app.py",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rt = SqliteMuninRuntime(tmp_path / "data")
    try:
        rep = ingest_omp_sessions(sessions_dir, rt)
        assert rep.events_ingested == 1

        # Unbound MCP (worktree_root=None): stale_check_status MUST be "unavailable"
        # and hit MUST still expose recorded branch/git_head_sha/worktree_path.
        resp_unbound = rt.recall(
            RecallRequest(
                queries=("quartz_worktree_deadlock",),
                repo_scope=main_id.repo_scope,
                worktree_root=None,
            )
        )
        assert resp_unbound.stale_check_status == "unavailable"
        assert len(resp_unbound.hits) == 1
        hit = resp_unbound.hits[0]
        assert hit.branch == "feat/p1-branch"
        assert hit.git_head_sha == sha
        assert hit.worktree_path == str(wt).lstrip("/")
        assert hit.stale_code_warning is None

        # Bound worktree_root: stale_check_status MUST be "checked"
        resp_bound = rt.recall(
            RecallRequest(
                queries=("quartz_worktree_deadlock",),
                repo_scope=main_id.repo_scope,
                worktree_root=wt,
            )
        )
        assert resp_bound.stale_check_status == "checked"
    finally:
        rt.close()


def test_p1_migrate_repo_scopes_is_idempotent_and_handles_deleted_worktrees(tmp_path: Path) -> None:
    main_repo, wt, sha = _init_repo_with_worktree(tmp_path)
    canon_scope = str(main_repo).lstrip("/")
    wt_scope = str(wt).lstrip("/")
    deleted_wt_scope = str((tmp_path / "deleted-ephemeral-wt").resolve()).lstrip("/")

    rt = SqliteMuninRuntime(tmp_path / "data")
    try:
        for idx, (sid, scope) in enumerate(
            [
                ("s-main", canon_scope),
                ("s-wt", wt_scope),
                ("s-del", deleted_wt_scope),
            ],
            start=1,
        ):
            rt.ingest_event(
                RawEvent(
                    event_id=compute_event_id("t", sid, "1"),
                    session_id=sid,
                    user_turn_id=f"u{idx}",
                    seq_no=1,
                    machine_id="m1",
                    repo_scope=scope,
                    git_head_sha=sha,
                    origin="user_direct",
                    trust="high",
                    event_ts=f"2026-12-25T0{idx}:00:00Z",
                    observed_at=f"2026-12-25T0{idx}:00:00Z",
                    role="user",
                    text=f"Event from {sid} about unified_scope_test",
                    raw_ref=f"t://{sid}",
                )
            )

        first = rt.migrate_repo_scopes()
        assert first["scopes_migrated"] == 2
        assert first["events_updated"] == 2

        # Second run MUST be a clean 0-change no-op
        second = rt.migrate_repo_scopes()
        assert second["scopes_migrated"] == 0
        assert second["events_updated"] == 0

        # All 3 sessions are now recallable under canonical repo_scope
        resp = rt.recall(RecallRequest(queries=("unified_scope_test",), repo_scope=canon_scope))
        assert {h.session_id for h in resp.hits} == {"s-main", "s-wt", "s-del"}
        by_sid = {h.session_id: h for h in resp.hits}
        assert by_sid["s-wt"].worktree_path == wt_scope
        assert by_sid["s-del"].worktree_path == deleted_wt_scope
    finally:
        rt.close()


def test_p1_omp_connector_probe_cross_worktree_hit(tmp_path: Path) -> None:
    """Real TS connector running in a linked worktree finds history ingested from the main repo."""
    bun = shutil.which("bun")
    node = shutil.which("node")
    if bun:
        runner = [bun]
    elif node:
        runner = [node, "--experimental-strip-types", "--no-warnings"]
    else:
        pytest.skip("Neither bun nor node available")

    main_repo, wt, _sha = _init_repo_with_worktree(tmp_path)
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    data_dir = tmp_path / "data"
    canon_repo = tmp_path / "canon"
    canon_repo.mkdir()

    (sessions_dir / "sess_main.jsonl").write_text(
        json.dumps({"type": "session", "id": "sess_main", "cwd": str(main_repo)})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "timestamp": "2026-12-24T09:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Fixed obsidian_cross_worktree_cache race condition in main repo",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    munin_bin = str(Path(sys.executable).parent / "munin")
    ing = subprocess.run(  # noqa: S603
        [munin_bin, "ingest-omp", "--sessions-dir", str(sessions_dir), "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ing.returncode == 0, ing.stderr

    driver = tmp_path / "wt_probe.mjs"
    driver.write_text(
        f"""
import extFactory from {json.dumps(CONNECTOR_TS.as_uri())};
const handlers = {{}};
extFactory({{ on(ev, fn) {{ handlers[ev] = fn; }} }});
const res = await handlers.before_agent_start(
  {{ prompt: "How did we fix obsidian_cross_worktree_cache race condition?" }},
  {{ cwd: {json.dumps(str(wt))}, sessionId: "sess_in_wt" }}
);
console.log(JSON.stringify(res ?? null));
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["MUNIN_BIN"] = munin_bin
    env["MUNIN_DATA_DIR"] = str(data_dir)
    env["MUNIN_CANONICAL_REPO"] = str(canon_repo)
    env["MUNIN_OMP_SESSIONS_DIR"] = str(sessions_dir)
    proc = subprocess.run(  # noqa: S603
        [*runner, str(driver)],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed is not None
    assert "sess_main" in str(parsed["message"]["content"])
