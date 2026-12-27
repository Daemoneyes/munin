"""Canonical Git repository identity & worktree metadata resolution.

Strictly separates two distinct concepts:
1. **Repository identity (`repo_scope`)**: Normalized main repository root derived from
   `git rev-parse --path-format=absolute --git-common-dir` so linked worktrees share recall.
2. **Active worktree (`worktree_path` / bound `worktree_root`)**: The specific checked-out
   working tree & branch where an event occurred or where the caller is currently running.
   `repo_scope` MUST NEVER be substituted for a trusted live `worktree_root` in stale checks.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GitWorktreeIdentity:
    """Resolved repository identity and worktree metadata for a directory."""

    repo_scope: str
    worktree_path: str | None = None
    git_head_sha: str | None = None
    branch: str | None = None


_IDENTITY_CACHE: dict[str, GitWorktreeIdentity] = {}


def _strip_slashes(path_str: str) -> str:
    return path_str.strip().strip("/")


def _canonical_root_from_common_dir(common_dir_str: str) -> str:
    common = Path(common_dir_str).resolve()
    root = common.parent if common.name == ".git" else common
    return _strip_slashes(str(root))


def resolve_git_identity(cwd: str, *, fallback_scope: str = "default") -> GitWorktreeIdentity:
    """Resolve canonical `repo_scope` (via `--git-common-dir`), `worktree_path`, `HEAD`, `branch`.

    Falls back cleanly to normalized `cwd` (or `fallback_scope` if empty) for non-git or
    missing directories. Bounded to 0.5s timeout and cached per `cwd`.
    """
    raw = cwd.strip()
    if not raw:
        return GitWorktreeIdentity(repo_scope=_strip_slashes(fallback_scope) or "default")

    cached = _IDENTITY_CACHE.get(raw)
    if cached is not None:
        return cached

    cwd_path = Path(raw).expanduser()
    fallback_norm = _strip_slashes(str(cwd_path)) or _strip_slashes(fallback_scope) or "default"
    git_bin = shutil.which("git")
    if git_bin is None or not cwd_path.is_dir():
        res = GitWorktreeIdentity(repo_scope=fallback_norm, worktree_path=fallback_norm)
        _IDENTITY_CACHE[raw] = res
        return res

    try:
        proc = subprocess.run(  # noqa: S603
            [
                git_bin,
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.autocrlf=false",
                "-C",
                str(cwd_path),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
                "--show-toplevel",
                "HEAD",
                "--abbrev-ref",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if proc.returncode == 0 and len(lines) >= 4:
            common_dir, toplevel, sha_raw, branch_raw = lines[0], lines[1], lines[2], lines[3]
            canon_scope = _canonical_root_from_common_dir(common_dir) or fallback_norm
            wt_norm = _strip_slashes(str(Path(toplevel).resolve())) or fallback_norm
            sha = sha_raw if len(sha_raw) >= 7 and not sha_raw.startswith("-") else None
            branch = branch_raw if branch_raw and branch_raw != "HEAD" else None
            res = GitWorktreeIdentity(
                repo_scope=canon_scope,
                worktree_path=wt_norm,
                git_head_sha=sha,
                branch=branch,
            )
            _IDENTITY_CACHE[raw] = res
            return res

        # Unborn HEAD (fresh `git init` with zero commits): still resolve common-dir & toplevel.
        proc2 = subprocess.run(  # noqa: S603
            [
                git_bin,
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.autocrlf=false",
                "-C",
                str(cwd_path),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
                "--show-toplevel",
            ],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        lines2 = [ln.strip() for ln in proc2.stdout.splitlines() if ln.strip()]
        if proc2.returncode == 0 and len(lines2) >= 2:
            canon_scope = _canonical_root_from_common_dir(lines2[0]) or fallback_norm
            wt_norm = _strip_slashes(str(Path(lines2[1]).resolve())) or fallback_norm
            res = GitWorktreeIdentity(repo_scope=canon_scope, worktree_path=wt_norm)
            _IDENTITY_CACHE[raw] = res
            return res
    except (subprocess.TimeoutExpired, OSError):
        pass

    res = GitWorktreeIdentity(repo_scope=fallback_norm, worktree_path=fallback_norm)
    _IDENTITY_CACHE[raw] = res
    return res


def commit_exists_in_repo(repo_root: Path, sha: str) -> bool:
    """Return True iff `sha` is a verified commit object inside `repo_root`."""
    if not sha or sha.startswith("-") or not repo_root.is_dir():
        return False
    git_bin = shutil.which("git")
    if git_bin is None:
        return False
    try:
        proc = subprocess.run(  # noqa: S603
            [
                git_bin,
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(repo_root),
                "cat-file",
                "-e",
                f"{sha}^{{commit}}",
            ],
            capture_output=True,
            timeout=0.5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    else:
        return proc.returncode == 0


def clear_identity_cache() -> None:
    """Clear the process-local git identity cache (primarily for tests)."""
    _IDENTITY_CACHE.clear()
