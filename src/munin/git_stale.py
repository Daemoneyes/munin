"""Bounded-timeout Git stale-code verifier for code-bound memories."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

_GIT_TIMEOUT_SECONDS = 1.5
# Disable hooks/filters/fsmonitor/ext-diff/textconv so read-only checks never execute repo code.
_SAFE_GIT_PREFIX: tuple[str, ...] = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.autocrlf=false",
    "-c",
    "diff.external=",
    "--literal-pathspecs",
)


def _resolve_git_toplevel(git_bin: str, worktree_root: Path) -> Path | None:
    try:
        proc = subprocess.run(  # noqa: S603
            [git_bin, *_SAFE_GIT_PREFIX, "rev-parse", "--show-toplevel"],
            cwd=worktree_root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return Path(proc.stdout.strip())


def check_stale_code(
    *,
    worktree_root: Path | None,
    git_head_sha: str | None,
    touched_files: tuple[str, ...],
) -> str | None:
    """Return a stale_code_warning if any touched file changed since git_head_sha (incl. dirty/untracked).

    Returns None when worktree_root/sha/touched_files are absent or all touched files match git_head_sha.
    Never raises on git timeout or missing binary.
    """
    if worktree_root is None or not git_head_sha or not touched_files:
        return None
    if not worktree_root.is_dir():
        return None

    git_bin = shutil.which("git")
    if git_bin is None:
        return None

    if git_head_sha.startswith("-"):
        return "needs verification: invalid recorded git_head_sha"

    repo_root = _resolve_git_toplevel(git_bin, worktree_root)
    if repo_root is None:
        return "needs verification: worktree_root is not a git repository"

    try:
        # Compare recorded commit against live working tree from repo toplevel (safe flags).
        diff_proc = subprocess.run(  # noqa: S603
            [
                git_bin,
                *_SAFE_GIT_PREFIX,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--name-only",
                git_head_sha,
                "--",
                *touched_files,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return "needs verification: git stale-code check timed out"

    if diff_proc.returncode != 0:
        return f"needs verification: recorded commit {git_head_sha[:12]} unavailable in worktree"

    changed = [line.strip() for line in diff_proc.stdout.splitlines() if line.strip()]

    # Also detect newly untracked files matching touched_files
    try:
        untracked_proc = subprocess.run(  # noqa: S603
            [
                git_bin,
                *_SAFE_GIT_PREFIX,
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                *touched_files,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        if untracked_proc.returncode == 0:
            for line in untracked_proc.stdout.splitlines():
                stripped = line.strip()
                if stripped and stripped not in changed:
                    changed.append(stripped)
    except (subprocess.TimeoutExpired, OSError):
        pass

    if changed:
        joined = ", ".join(changed[:5])
        suffix = f" (+{len(changed) - 5} more)" if len(changed) > 5 else ""
        return (
            f"needs verification: touched file(s) changed since {git_head_sha[:12]}: "
            f"{joined}{suffix}"
        )
    return None
