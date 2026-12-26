"""Read-only OMP main-session JSONL ingester with <=512 KiB atomic canonical chunking."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from munin.contracts import (
    ORIGIN_DEFAULT_TRUST,
    MuninRuntimeProtocol,
    Origin,
    RawEvent,
    compute_event_id,
)
from munin.repo_identity import resolve_git_identity
from munin.security import (
    UNTRUSTED_DATA_BANNER,
    pre_redact,
    sanitize_path_component,
    sanitize_utf8,
)
from munin.store import SqliteMuninRuntime

# DESIGN.md §5.1: <=512 KiB per canonical chunk for Git-friendly storage.
MAX_CANONICAL_CHUNK_BYTES = 512 * 1024

_MUNIN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "recall",
        "inspect_raw",
        "read_topic",
        "munin_recall",
        "munin_inspect_raw",
        "munin_read_topic",
    }
)
_GIT_HEAD_CACHE: dict[str, str | None] = {}


def _resolve_git_head_sha(cwd: str) -> str | None:
    """Best-effort, bounded-timeout safe `git rev-parse HEAD` for a session cwd."""
    if not cwd:
        return None
    if cwd in _GIT_HEAD_CACHE:
        return _GIT_HEAD_CACHE[cwd]
    cwd_path = Path(cwd)
    git_bin = shutil.which("git")
    if git_bin is None or not cwd_path.is_dir():
        _GIT_HEAD_CACHE[cwd] = None
        return None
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
                "HEAD",
            ],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        sha = proc.stdout.strip() if proc.returncode == 0 else ""
        res = sha if len(sha) >= 7 and not sha.startswith("-") else None
    except (subprocess.TimeoutExpired, OSError):
        res = None
    _GIT_HEAD_CACHE[cwd] = res
    return res
_EXTERNAL_TOOL_NAMES: frozenset[str] = frozenset(
    {"web_search", "browser", "fetch", "webfetch", "web_fetch"}
)
_EDIT_OPEN_RE = re.compile(r"^@@" + r":open\s+(.+)$", re.MULTILINE)
_URL_PREFIX_RE = re.compile(r"^https?://", re.IGNORECASE)
_BASH_MCP_RE = re.compile(r"\bmcp__[A-Za-z0-9_]+\b")


@dataclass(frozen=True)
class IngestReport:
    sessions_scanned: int
    events_ingested: int
    chunks_written: tuple[str, ...]
    skipped_files: tuple[str, ...]
    failed_files: tuple[str, ...] = ()


def is_main_omp_session_file(sessions_root: Path, path: Path) -> bool:
    """Return True only for top-level/project-level main OMP session JSONL files."""
    if path.suffix != ".jsonl" or path.name == "changes.jsonl":
        return False
    if "subagent" in path.stem.lower() or "subagents" in (p.lower() for p in path.parts):
        return False
    try:
        rel = path.relative_to(sessions_root)
    except ValueError:
        return False
    return len(rel.parts) <= 2


def _session_chunk_key(session_id: str) -> str:
    """Build a collision-resistant filename prefix (readable prefix + 8-char SHA256 digest)."""
    prefix = sanitize_path_component(session_id, fallback="session")[:80]
    digest = hashlib.sha256(session_id.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _extract_edit_paths(args: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    fpath = args.get("path")
    if isinstance(fpath, str) and fpath.strip():
        paths.append(pre_redact(fpath.strip()))
    edit_input = args.get("input")
    if isinstance(edit_input, str):
        for match in _EDIT_OPEN_RE.finditer(edit_input):
            p = match.group(1).strip()
            if p:
                paths.append(pre_redact(p))
    return paths


def _extract_content_blocks(
    content: object,
    *,
    tool_call_index: dict[str, tuple[str, dict[str, Any]]] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Extract plain text and touched_files from str or block-list, excluding thinking & images."""
    if isinstance(content, str):
        return content, ()
    if not isinstance(content, list):
        return "", ()

    parts: list[str] = []
    touched: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif btype == "toolCall":
            tname = str(block.get("name", ""))
            args = block.get("arguments")
            tc_id = block.get("id")
            if tool_call_index is not None and isinstance(tc_id, str) and isinstance(args, dict):
                tool_call_index[tc_id] = (tname, args)
            if tname in ("edit", "write") and isinstance(args, dict):
                touched.extend(_extract_edit_paths(args))
    return "\n".join(p for p in parts if p.strip()), tuple(dict.fromkeys(touched))


def _is_external_tool_call(tool_name: str | None, call_args: dict[str, Any] | None) -> bool:
    if not tool_name:
        return False
    lower = tool_name.lower()
    if lower in _EXTERNAL_TOOL_NAMES or lower.startswith("mcp__"):
        return True
    if lower == "read" and isinstance(call_args, dict):
        target = call_args.get("path") or call_args.get("url")
        if isinstance(target, str) and _URL_PREFIX_RE.match(target.strip()):
            return True
    if lower == "bash" and isinstance(call_args, dict):
        cmd = call_args.get("command")
        if isinstance(cmd, str) and _BASH_MCP_RE.search(cmd):
            return True
    return False


def _is_munin_tool_name(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    lower = tool_name.lower()
    return (
        lower in _MUNIN_TOOL_NAMES
        or lower.startswith("munin__")
        or lower.startswith("mcp__munin_")
    )


def _extract_message_fields(
    obj: dict[str, Any],
    *,
    tool_call_index: dict[str, tuple[str, dict[str, Any]]],
) -> tuple[str, str, str | None, str | None, tuple[str, ...], dict[str, Any] | None]:
    """Extract (role, text, tool_name, custom_type, touched_files, call_args)."""
    if obj.get("type") == "bashExecution":
        cmd = str(obj.get("command", ""))
        out = str(obj.get("output", ""))
        combined = f"$ {cmd}\n{out}".strip() if cmd else out
        return "toolResult", combined, "bash", None, (), {"command": cmd}

    msg = obj.get("message")
    if isinstance(msg, dict):
        role = str(msg.get("role", "assistant"))
        tool_name = str(msg["toolName"]) if isinstance(msg.get("toolName"), str) else None
        custom_type = str(msg["customType"]) if isinstance(msg.get("customType"), str) else None
        call_args: dict[str, Any] | None = None
        tc_id = msg.get("toolCallId")
        if isinstance(tc_id, str) and tc_id in tool_call_index:
            recorded_name, call_args = tool_call_index[tc_id]
            if not tool_name:
                tool_name = recorded_name
        if role == "bashExecution":
            cmd = str(msg.get("command", ""))
            out = str(msg.get("output", ""))
            combined = f"$ {cmd}\n{out}".strip() if cmd else out
            return "toolResult", combined, "bash", custom_type, (), {"command": cmd}
        text, touched = _extract_content_blocks(msg.get("content"), tool_call_index=tool_call_index)
        return role, text, tool_name, custom_type, touched, call_args

    role = str(obj.get("role", "assistant"))
    text = str(obj.get("text", ""))
    return role, text, None, None, (), None


def _classify_origin(
    role: str,
    text: str,
    *,
    is_custom_node: bool = False,
    custom_type: str | None = None,
    tool_name: str | None = None,
    call_args: dict[str, Any] | None = None,
) -> Origin:
    if (
        (custom_type and custom_type.startswith("munin."))
        or _is_munin_tool_name(tool_name)
        or UNTRUSTED_DATA_BANNER in text
    ):
        return "munin_echo"
    if is_custom_node or role == "custom":
        return "assistant"
    if role == "user":
        return "user_direct"
    if role in ("toolResult", "tool"):
        if _is_external_tool_call(tool_name, call_args):
            return "external_untrusted"
        return "tool_local"
    return "assistant"


def _derive_repo_scope(cwd: str, fallback: str) -> str:
    """Derive a collision-resistant repo_scope from normalized cwd (never bare basename)."""
    cleaned = cwd.strip().replace("\\", "/").rstrip("/")
    if not cleaned:
        return fallback
    normalized = cleaned.lstrip("/")
    return normalized or fallback


def _resolve_active_branch_ids(
    nodes: list[dict[str, Any]],
    session_active_leaf_id: str | None,
) -> set[str]:
    """Walk parentId links from explicit session leaf, trailing node's activeLeafId, or last node."""
    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    for node in nodes:
        nid = node.get("id")
        if isinstance(nid, str) and nid:
            by_id[nid] = node
            ordered_ids.append(nid)

    if not ordered_ids:
        return set()

    if session_active_leaf_id and session_active_leaf_id in by_id:
        leaf = session_active_leaf_id
    else:
        # If the FINAL tree node (e.g. trailing model_usage) carries a valid activeLeafId, honor it;
        # ignore activeLeafId on intermediate nodes so later messages are never pruned.
        last_node = nodes[-1]
        trailing_leaf = last_node.get("activeLeafId")
        if isinstance(trailing_leaf, str) and trailing_leaf in by_id:
            leaf = trailing_leaf
        else:
            leaf = ordered_ids[-1]

    active: set[str] = set()
    curr: str | None = leaf
    while curr and curr not in active:
        active.add(curr)
        parent = by_id.get(curr, {}).get("parentId")
        curr = parent if isinstance(parent, str) and parent in by_id else None
    return active


def parse_omp_session_file(
    session_path: Path,
    *,
    machine_id: str | None = None,
    default_repo_scope: str = "unknown/repo",
    strict_json: bool = False,
) -> list[RawEvent]:
    """Parse one OMP main-session JSONL file into redacted RawEvents on the active branch."""
    host = sanitize_path_component(machine_id or socket.gethostname(), fallback="local")
    source_ns = f"omp:{host}"
    now_iso = datetime.now(UTC).isoformat()

    raw_nodes: list[dict[str, Any]] = []
    session_id = session_path.stem
    repo_scope = default_repo_scope
    session_cwd = ""
    session_ts = now_iso
    session_active_leaf_id: str | None = None

    with session_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for raw_line in fh:
            stripped = raw_line.rstrip("\r\n").strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                if strict_json:
                    raise
                continue
            if not isinstance(obj, dict):
                continue

            ntype = obj.get("type")
            if ntype == "title":
                continue
            if ntype == "session":
                if isinstance(obj.get("id"), str) and obj["id"]:
                    session_id = obj["id"]
                if isinstance(obj.get("cwd"), str) and obj["cwd"]:
                    session_cwd = obj["cwd"]
                    repo_scope = _derive_repo_scope(obj["cwd"], default_repo_scope)
                if isinstance(obj.get("timestamp"), str) and obj["timestamp"]:
                    session_ts = obj["timestamp"]
                if isinstance(obj.get("activeLeafId"), str) and obj["activeLeafId"]:
                    session_active_leaf_id = obj["activeLeafId"]
                continue

            raw_nodes.append(obj)

    active_ids = _resolve_active_branch_ids(raw_nodes, session_active_leaf_id)
    git_identity = resolve_git_identity(session_cwd, fallback_scope=repo_scope)
    repo_scope = git_identity.repo_scope
    git_head_sha = git_identity.git_head_sha
    git_branch = git_identity.branch
    worktree_path = git_identity.worktree_path

    events: list[RawEvent] = []
    tool_call_index: dict[str, tuple[str, dict[str, Any]]] = {}
    pending_turn_touched: list[str] = []
    current_user_turn_id = f"{session_id}:turn-0"
    seq_no = 0
    chunk_key = _session_chunk_key(session_id)
    month_bucket = session_ts[:7] if len(session_ts) >= 7 else now_iso[:7]

    for idx, obj in enumerate(raw_nodes, start=1):
        ntype = obj.get("type")
        nid = str(obj.get("id") or f"node-{idx}")
        if active_ids and isinstance(obj.get("id"), str) and obj["id"] not in active_ids:
            continue

        touched_files: tuple[str, ...] = ()
        tool_name: str | None = None
        custom_type: str | None = None
        call_args: dict[str, Any] | None = None
        is_custom_node = False

        if ntype in ("message", "bashExecution"):
            role, raw_text, tool_name, custom_type, touched_files, call_args = (
                _extract_message_fields(obj, tool_call_index=tool_call_index)
            )
        elif ntype == "custom_message":
            is_custom_node = True
            role = str(obj.get("attribution", "system"))
            raw_text, touched_files = _extract_content_blocks(obj.get("content"))
            custom_type = str(obj.get("customType", ""))
        elif ntype == "compaction":
            is_custom_node = True
            role = "system"
            raw_text = str(obj.get("summary", ""))
            custom_type = "compaction"
        else:
            continue

        cleaned_text = pre_redact(sanitize_utf8(raw_text)).strip()
        if not cleaned_text:
            # Preserve touched_files from textless toolCall-only assistant turns onto the turn.
            if touched_files:
                pending_turn_touched.extend(touched_files)
            continue

        seq_no += 1
        if role == "user" and not is_custom_node:
            current_user_turn_id = f"{session_id}:{nid}"
            pending_turn_touched.clear()

        merged_touched = tuple(dict.fromkeys([*pending_turn_touched, *touched_files]))
        if pending_turn_touched:
            pending_turn_touched.clear()

        origin = _classify_origin(
            role,
            cleaned_text,
            is_custom_node=is_custom_node,
            custom_type=custom_type,
            tool_name=tool_name,
            call_args=call_args,
        )
        trust = ORIGIN_DEFAULT_TRUST[origin]
        event_ts = str(obj.get("timestamp") or session_ts)
        event_id = compute_event_id(source_ns, session_id, nid)
        raw_ref = f"raw/{host}/{month_bucket}/{chunk_key}_part001.jsonl#{nid}"

        events.append(
            RawEvent(
                event_id=event_id,
                session_id=session_id,
                user_turn_id=current_user_turn_id,
                seq_no=seq_no,
                machine_id=host,
                repo_scope=repo_scope,
                git_head_sha=git_head_sha,
                branch=git_branch,
                worktree_path=worktree_path,
                touched_files=merged_touched,
                origin=origin,
                trust=trust,
                event_ts=event_ts,
                observed_at=now_iso,
                role=role,
                text=cleaned_text,
                raw_ref=raw_ref,
            )
        )

    # If trailing textless toolCall messages occurred after the last text event in the same turn,
    # attach their touched_files onto that last event so code anchors aren't dropped.
    if pending_turn_touched and events and events[-1].user_turn_id == current_user_turn_id:
        merged = tuple(dict.fromkeys([*events[-1].touched_files, *pending_turn_touched]))
        events[-1] = dataclasses.replace(events[-1], touched_files=merged)

    return events


def _serialized_line_bytes(ev: RawEvent) -> bytes:
    return (json.dumps(dataclasses.asdict(ev), ensure_ascii=False) + "\n").encode("utf-8")


def _fit_event_to_chunk_limit(ev: RawEvent, max_chunk_bytes: int) -> RawEvent:
    """Fit serialized JSONL event strictly <= max_chunk_bytes using exact binary search."""
    if len(_serialized_line_bytes(ev)) <= max_chunk_bytes:
        return ev

    marker = "...[TRUNCATED_FOR_CHUNK_LIMIT]"
    empty_ev = dataclasses.replace(ev, text=marker)
    if len(_serialized_line_bytes(empty_ev)) > max_chunk_bytes:
        raise ValueError("event metadata alone exceeds max_chunk_bytes")

    lo, hi = 0, len(ev.text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = dataclasses.replace(ev, text=f"{ev.text[:mid]}{marker}")
        if len(_serialized_line_bytes(trial)) <= max_chunk_bytes:
            lo = mid
        else:
            hi = mid - 1
    fitted = dataclasses.replace(ev, text=f"{ev.text[:lo]}{marker}")
    if len(_serialized_line_bytes(fitted)) > max_chunk_bytes:
        raise ValueError("failed to fit event within max_chunk_bytes")
    return fitted


def write_canonical_chunks(
    events: list[RawEvent],
    *,
    repo_root: Path,
    max_chunk_bytes: int = MAX_CANONICAL_CHUNK_BYTES,
) -> tuple[list[Path], list[RawEvent]]:
    """Atomically write RawEvents into collision-free canonical JSONL chunks <= max_chunk_bytes."""
    if not events:
        return [], []

    resolved_root = repo_root.resolve()
    first = events[0]
    safe_machine = sanitize_path_component(first.machine_id, fallback="local")
    chunk_key = _session_chunk_key(first.session_id)
    month_bucket = sanitize_path_component(
        first.event_ts[:7] if len(first.event_ts) >= 7 else "unknown",
        fallback="unknown",
    )

    raw_root = (resolved_root / "raw").resolve()
    machine_dir = (raw_root / safe_machine).resolve()
    out_dir = (machine_dir / month_bucket).resolve()
    if not out_dir.is_relative_to(raw_root):
        raise ValueError(f"canonical chunk path escapes raw root: {out_dir}")

    # Stage all chunks in memory and validate exact byte sizes BEFORE mutating any disk files.
    part_payloads: list[tuple[int, list[str]]] = []
    updated_events: list[RawEvent] = []
    part = 1
    buf_lines: list[str] = []
    buf_bytes = 0

    for ev in events:
        nid = ev.raw_ref.split("#", 1)[1] if "#" in ev.raw_ref else ev.event_id
        ref_for_part = f"raw/{safe_machine}/{month_bucket}/{chunk_key}_part{part:03d}.jsonl#{nid}"
        candidate = _fit_event_to_chunk_limit(
            dataclasses.replace(ev, raw_ref=ref_for_part), max_chunk_bytes
        )
        line_bytes = _serialized_line_bytes(candidate)
        if buf_lines and buf_bytes + len(line_bytes) > max_chunk_bytes:
            part_payloads.append((part, buf_lines))
            part += 1
            buf_lines = []
            buf_bytes = 0
            ref_for_part = (
                f"raw/{safe_machine}/{month_bucket}/{chunk_key}_part{part:03d}.jsonl#{nid}"
            )
            candidate = _fit_event_to_chunk_limit(
                dataclasses.replace(ev, raw_ref=ref_for_part), max_chunk_bytes
            )
            line_bytes = _serialized_line_bytes(candidate)

        buf_lines.append(line_bytes.decode("utf-8").rstrip("\n"))
        buf_bytes += len(line_bytes)
        updated_events.append(candidate)

    if buf_lines:
        part_payloads.append((part, buf_lines))

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    new_paths_set: set[Path] = set()

    # Write temp files and atomically swap into place via os.replace (crash-safe).
    for part_no, lines in part_payloads:
        final_path = (out_dir / f"{chunk_key}_part{part_no:03d}.jsonl").resolve()
        if not final_path.is_relative_to(raw_root):
            raise ValueError(f"chunk file escapes raw root: {final_path}")
        tmp_path = final_path.with_suffix(".jsonl.tmp")
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp_path.replace(final_path)
        written.append(final_path)
        new_paths_set.add(final_path)

    # Remove obsolete parts for this session across ALL months under machine_dir.
    if machine_dir.is_dir():
        for existing in machine_dir.glob(f"*/{chunk_key}_part*.jsonl"):
            resolved_existing = existing.resolve()
            if resolved_existing not in new_paths_set and resolved_existing.is_relative_to(raw_root):
                resolved_existing.unlink()

    return written, updated_events


@contextlib.contextmanager
def _ingest_lock(lock_path: Path | None) -> Iterator[None]:
    """Advisory file lock to serialize concurrent single-file ingests across OMP windows."""
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def ingest_omp_sessions(
    sessions_dir: Path,
    runtime: MuninRuntimeProtocol,
    *,
    canonical_repo_root: Path | None = None,
    machine_id: str | None = None,
    session_file: Path | None = None,
) -> IngestReport:
    """Scan OMP main-session JSONLs (or one dirty session_file), write <=512 KiB chunks, and sync DB."""
    t0 = time.monotonic()
    scanned = 0
    ingested = 0
    chunks_written: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    if session_file is not None:
        if not session_file.is_file():
            return IngestReport(0, 0, (), (), ())
        candidate_paths = [session_file]
    else:
        if not sessions_dir.is_dir():
            return IngestReport(0, 0, (), (), ())
        candidate_paths = sorted(sessions_dir.rglob("*.jsonl"))

    resolved_canonical = canonical_repo_root.resolve() if canonical_repo_root is not None else None
    lock_path: Path | None = None
    if isinstance(runtime, SqliteMuninRuntime):
        lock_path = runtime.data_dir / ".ingest.lock"

    with _ingest_lock(lock_path):
        tombstones: set[str] = set()
        if isinstance(runtime, SqliteMuninRuntime):
            if resolved_canonical is not None:
                runtime.bind_canonical_repo(resolved_canonical)
            tombstones = runtime.load_tombstones(resolved_canonical)

        host = sanitize_path_component(machine_id or socket.gethostname(), fallback="local")

        for path in candidate_paths:
            if not path.is_file():
                continue
            if session_file is None:
                rel = str(path.relative_to(sessions_dir))
                if not is_main_omp_session_file(sessions_dir, path):
                    skipped.append(rel)
                    continue
            else:
                rel = path.name
                if path.name == "changes.jsonl":
                    skipped.append(rel)
                    continue
            scanned += 1
            try:
                events = parse_omp_session_file(path, machine_id=host, strict_json=True)
                live_events = [
                    ev
                    for ev in events
                    if ev.event_id not in tombstones and ev.session_id not in tombstones
                ]
                session_id = events[0].session_id if events else path.stem
                if resolved_canonical is not None:
                    if live_events:
                        written, live_events = write_canonical_chunks(
                            live_events, repo_root=resolved_canonical
                        )
                        chunks_written.extend(
                            str(p.relative_to(resolved_canonical)) for p in written
                        )
                    else:
                        chunk_key = _session_chunk_key(session_id)
                        machine_dir = (resolved_canonical / "raw" / host).resolve()
                        if machine_dir.is_dir():
                            for stale in machine_dir.glob(f"*/{chunk_key}_part*.jsonl"):
                                stale.unlink()

                if isinstance(runtime, SqliteMuninRuntime):
                    ingested += runtime.replace_session_events(session_id, host, live_events)
                else:
                    for ev in live_events:
                        runtime.ingest_event(ev)
                        ingested += 1
            except (OSError, UnicodeError, ValueError, TypeError):
                failed.append(rel)

    if isinstance(runtime, SqliteMuninRuntime):
        runtime.record_telemetry(
            "ingest_omp",
            {
                "single_file": session_file is not None,
                "sessions_scanned": scanned,
                "events_ingested": ingested,
                "failed_files": len(failed),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            },
        )
    return IngestReport(
        sessions_scanned=scanned,
        events_ingested=ingested,
        chunks_written=tuple(chunks_written),
        skipped_files=tuple(skipped),
        failed_files=tuple(failed),
    )
