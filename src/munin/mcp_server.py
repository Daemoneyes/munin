"""Zero-dependency stdio MCP server exposing strictly 3 read-only tools: read_topic, recall, inspect_raw."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import IO, Any

from munin import __version__
from munin.contracts import MuninRuntimeProtocol, RecallRequest
from munin.probe import _scope_matches, parse_okf_frontmatter_meta, render_compact_okf_reference
from munin.store import SqliteMuninRuntime

_MCP_INSTRUCTIONS = (
    "Munin provides read-only local memory via 3 tools: recall (ranked hits + session_leads over full logs), inspect_raw (verbatim turns), and read_topic (distilled OKF highlight index, NOT the complete log). "
    "Start historical questions with recall() using 2-3 short keyword/alias queries; use read_topic() for topic overviews, and always fall back to recall() if a detail is missing or requires counting/aggregating across sessions. "
    "MULTI-SESSION RULE: For totals ('how many'), updates ('latest'/'current'), or timeline questions, NEVER stop at the first older hit — "
    "re-run recall() with exclude_sessions=[seen_ids] or time_from=<last_ts> to verify whether later sessions added or updated facts, and inspect key hits via inspect_raw(). "
    "DRIFT RULE: Treat recalled memory as historical leads, NOT live ground truth; verify code/configs against the live repo before acting."
)

MCP_PROTOCOL_VERSION = "2024-11-05"
_MIN_TOKENS = 64
_MAX_TOKENS = 16000
_MIN_WINDOW_TURNS = 0
_MAX_WINDOW_TURNS = 5
_MAX_QUERIES = 16
_MAX_QUERY_CHARS = 2000
_MAX_EXCLUDE_SESSIONS = 500
_MAX_FRAME_BYTES = 1_048_576  # 1 MiB per JSON-RPC frame

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "read_topic",
        "description": (
            "Read-only L0/L1 progressive OKF reader: omit `topic` (or pass 'index') to list all "
            "canonical topics (okf/index.md); pass a topic slug (e.g. 'tern' or 'munin/design') "
            "for a compact 1-line-per-claim AI reference with event_id pointers. "
            "Note: OKF is a distilled highlight index, NOT the complete log — if a detail is missing "
            "or requires counting/aggregating across sessions, also query `recall`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Optional topic slug (omit or 'index' for L0 topic directory).",
                },
                "include_wiki": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, also append the human-readable Obsidian Wiki body.",
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 1800,
                    "minimum": _MIN_TOKENS,
                    "maximum": _MAX_TOKENS,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "recall",
        "description": (
            "Read-only hybrid lexical+recency recall over local Munin historical context. "
            "Supports multi-query iteration, repo_scope/time filtering, pagination, and "
            "automatic supersede + git stale-code warnings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": _MAX_QUERY_CHARS},
                    "minItems": 0,
                    "maxItems": _MAX_QUERIES,
                    "description": (
                        "Search queries (original terms, symbols, or aliases). "
                        "May be empty [] when browsing by time_from/time_to/session_id."
                    ),
                },
                "repo_scope": {"type": "string", "description": "Optional canonical repo scope filter."},
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID filter (e.g. from session_leads) to drill into one session.",
                },
                "current_session_id": {
                    "type": "string",
                    "description": "Active session ID to exclude from results.",
                },
                "time_from": {"type": "string", "description": "RFC 3339 lower bound."},
                "time_to": {"type": "string", "description": "RFC 3339 upper bound."},
                "exclude_sessions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": _MAX_EXCLUDE_SESSIONS,
                    "description": "Session IDs already inspected.",
                },
                "cursor": {"type": "string", "description": "Pagination cursor from prior recall."},
                "max_tokens": {
                    "type": "integer",
                    "default": 8000,
                    "minimum": _MIN_TOKENS,
                    "maximum": _MAX_TOKENS,
                },
                "include_superseded": {"type": "boolean", "default": False},
            },
            "required": ["queries"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_raw",
        "description": (
            "Read-only bounded inspection of a raw event and its surrounding user turns, "
            "enforcing repo_scope ACL and explicit availability reporting."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "event_id": {"type": "string", "description": "Canonical event_id from recall."},
                "allowed_repo_scope": {
                    "type": "string",
                    "description": "Caller repo_scope enforced by ACL.",
                },
                "window_user_turns": {
                    "type": "integer",
                    "default": 1,
                    "minimum": _MIN_WINDOW_TURNS,
                    "maximum": _MAX_WINDOW_TURNS,
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 2000,
                    "minimum": _MIN_TOKENS,
                    "maximum": _MAX_TOKENS,
                },
                "include_thinking": {"type": "boolean", "default": False},
            },
            "required": ["event_id", "allowed_repo_scope"],
            "additionalProperties": False,
        },
    },
)


JsonRpcId = str | int | None


def _jsonrpc_result(req_id: JsonRpcId, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: JsonRpcId, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _parse_bounded_int(
    args: dict[str, Any],
    key: str,
    *,
    default: int,
    lo: int,
    hi: int,
) -> int:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{key} must be an integer")
    if val < lo or val > hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return val


def _parse_optional_str(args: dict[str, Any], key: str) -> str | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if not isinstance(val, str):
        raise TypeError(f"{key} must be a string")
    return val


def _parse_bool(args: dict[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise TypeError(f"{key} must be a boolean")
    return val


def _resolve_okf_page(canonical_repo_root: Path, topic: str) -> Path | None:
    """Safely resolve a topic slug strictly inside `<canonical_repo>/okf/` (blocks traversal & symlinks)."""
    clean = topic.strip().strip("/")
    if not clean or ".." in clean or "\\" in clean or "\x00" in clean:
        return None
    if clean.endswith(".md"):
        clean = clean[:-3]
    okf_dir = (canonical_repo_root / "okf").resolve()
    if not okf_dir.is_dir():
        return None
    candidates = [okf_dir / f"{clean}.md", okf_dir / clean / "index.md"]
    for cand in candidates:
        if cand.is_symlink() or not cand.is_file():
            continue
        try:
            resolved = cand.resolve()
            resolved.relative_to(okf_dir)
        except (OSError, ValueError):
            continue
        return resolved
    return None


def handle_mcp_request(
    runtime: MuninRuntimeProtocol,
    payload: dict[str, Any],
    *,
    bound_repo_scope: str | None = None,
    bound_worktree_root: Path | None = None,
    bound_canonical_repo: Path | None = None,
) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP message; returns None for any notification (missing id)."""
    method = payload.get("method")
    raw_id = payload.get("id")
    has_id = "id" in payload and raw_id is not None
    req_id: JsonRpcId = raw_id if isinstance(raw_id, str | int) and not isinstance(raw_id, bool) else None
    raw_params = payload.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

    # JSON-RPC 2.0: any request without an `id` is a notification and MUST NOT produce a response.
    if not has_id:
        return None

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "munin", "version": __version__},
                "instructions": _MCP_INSTRUCTIONS,
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": list(TOOL_DEFINITIONS)})

    if method == "tools/call":
        t0 = time.monotonic()
        name = params.get("name")
        args = params.get("arguments")
        if not isinstance(args, dict):
            return _jsonrpc_error(req_id, -32602, "arguments must be an object")

        def _log_mcp(
            tool_name: str,
            *,
            is_error: bool = False,
            acl_denied: bool = False,
            hit_count: int | None = None,
            stale_warnings: int | None = None,
        ) -> None:
            if isinstance(runtime, SqliteMuninRuntime):
                payload_meta: dict[str, Any] = {
                    "tool": tool_name,
                    "is_error": is_error,
                    "acl_denied": acl_denied,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
                if hit_count is not None:
                    payload_meta["hit_count"] = hit_count
                if stale_warnings is not None:
                    payload_meta["stale_warnings"] = stale_warnings
                runtime.record_telemetry("mcp_call", payload_meta, repo_scope=bound_repo_scope)

        if name == "read_topic":
            raw_topic = args.get("topic")
            if raw_topic is not None and not isinstance(raw_topic, str):
                return _jsonrpc_error(req_id, -32602, "topic must be a string")
            topic_arg = (raw_topic or "").strip() or "index"
            try:
                include_wiki = _parse_bool(args, "include_wiki", default=False)
                max_toks = _parse_bounded_int(
                    args, "max_tokens", default=1800, lo=_MIN_TOKENS, hi=_MAX_TOKENS
                )
            except (TypeError, ValueError) as exc:
                return _jsonrpc_error(req_id, -32602, str(exc))

            if bound_canonical_repo is None:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": "No canonical OKF repository bound."}],
                        "isError": topic_arg != "index",
                    },
                )
            page_path = _resolve_okf_page(bound_canonical_repo, topic_arg)
            if page_path is None:
                msg = (
                    "No OKF topics generated yet."
                    if topic_arg == "index"
                    else f"Topic not found: {topic_arg!r}"
                )
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": msg}],
                        "isError": topic_arg != "index",
                    },
                )
            raw_md = page_path.read_text(encoding="utf-8")
            _, _, repo_tags = parse_okf_frontmatter_meta(raw_md)
            if (
                topic_arg != "index"
                and bound_repo_scope is not None
                and not _scope_matches(bound_repo_scope, repo_tags)
            ):
                _log_mcp("read_topic", is_error=True, acl_denied=True)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": "repo_scope ACL denied"}],
                        "isError": True,
                    },
                )
            tombstones = (
                runtime.load_tombstones(bound_canonical_repo)
                if isinstance(runtime, SqliteMuninRuntime)
                else set()
            )
            rendered = render_compact_okf_reference(
                raw_md,
                topic=topic_arg,
                tombstones=tombstones,
                include_wiki=include_wiki,
                max_tokens=max_toks,
            )
            _log_mcp("read_topic")
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": rendered}],
                    "isError": False,
                },
            )

        if name == "recall":
            if "worktree_root" in args:
                return _jsonrpc_error(
                    req_id,
                    -32602,
                    "worktree_root is bound at server startup and not accepted in MCP arguments",
                )
            raw_queries = args.get("queries")
            has_browse_filter = any(
                args.get(k) is not None for k in ("time_from", "time_to", "session_id")
            )
            if (
                not isinstance(raw_queries, list)
                or (not raw_queries and not has_browse_filter)
                or len(raw_queries) > _MAX_QUERIES
                or not all(isinstance(q, str) and len(q) <= _MAX_QUERY_CHARS for q in raw_queries)
            ):
                return _jsonrpc_error(
                    req_id,
                    -32602,
                    f"queries must be 1..{_MAX_QUERIES} strings (or [] when time_from/time_to/session_id is provided)",
                )
            excl_raw = args.get("exclude_sessions")
            excl = [] if excl_raw is None else excl_raw
            if (
                not isinstance(excl, list)
                or len(excl) > _MAX_EXCLUDE_SESSIONS
                or not all(isinstance(s, str) for s in excl)
            ):
                return _jsonrpc_error(
                    req_id,
                    -32602,
                    f"exclude_sessions must be a list of <= {_MAX_EXCLUDE_SESSIONS} strings",
                )

            try:
                req_scope = _parse_optional_str(args, "repo_scope")
                effective_scope = bound_repo_scope if bound_repo_scope is not None else req_scope
                if (
                    bound_repo_scope is not None
                    and req_scope is not None
                    and req_scope != bound_repo_scope
                ):
                    return _jsonrpc_result(
                        req_id,
                        {
                            "content": [{"type": "text", "text": "repo_scope ACL denied"}],
                            "isError": True,
                        },
                    )
                req = RecallRequest(
                    queries=tuple(raw_queries),
                    repo_scope=effective_scope,
                    session_id=_parse_optional_str(args, "session_id"),
                    current_session_id=_parse_optional_str(args, "current_session_id"),
                    worktree_root=bound_worktree_root,
                    time_from=_parse_optional_str(args, "time_from"),
                    time_to=_parse_optional_str(args, "time_to"),
                    exclude_sessions=tuple(excl),
                    cursor=_parse_optional_str(args, "cursor"),
                    max_tokens=_parse_bounded_int(
                        args, "max_tokens", default=8000, lo=_MIN_TOKENS, hi=_MAX_TOKENS
                    ),
                    include_superseded=_parse_bool(args, "include_superseded", default=False),
                )
                resp = runtime.recall(req)
            except (TypeError, ValueError) as exc:
                return _jsonrpc_error(req_id, -32602, str(exc))
            except sqlite3.Error:
                return _jsonrpc_error(req_id, -32603, "internal storage error")

            stale_cnt = sum(1 for h in resp.hits if h.stale_code_warning)
            _log_mcp("recall", hit_count=len(resp.hits), stale_warnings=stale_cnt)
            body = json.dumps(dataclasses.asdict(resp), ensure_ascii=True)
            return _jsonrpc_result(
                req_id,
                {"content": [{"type": "text", "text": body}], "isError": False},
            )

        if name == "inspect_raw":
            ev_id = args.get("event_id")
            scope = args.get("allowed_repo_scope")
            if not isinstance(ev_id, str) or not isinstance(scope, str):
                return _jsonrpc_error(
                    req_id, -32602, "event_id and allowed_repo_scope must be strings"
                )
            effective_scope = bound_repo_scope if bound_repo_scope is not None else scope
            if bound_repo_scope is not None and scope != bound_repo_scope:
                _log_mcp("inspect_raw", is_error=True, acl_denied=True)
                return _jsonrpc_result(
                    req_id,
                    {"content": [{"type": "text", "text": "repo_scope ACL denied"}], "isError": True},
                )
            try:
                window_turns = _parse_bounded_int(
                    args,
                    "window_user_turns",
                    default=1,
                    lo=_MIN_WINDOW_TURNS,
                    hi=_MAX_WINDOW_TURNS,
                )
                max_toks = _parse_bounded_int(
                    args, "max_tokens", default=2000, lo=_MIN_TOKENS, hi=_MAX_TOKENS
                )
                inc_thinking = _parse_bool(args, "include_thinking", default=False)
            except (TypeError, ValueError) as exc:
                return _jsonrpc_error(req_id, -32602, str(exc))

            try:
                ins = runtime.inspect_raw(
                    ev_id,
                    allowed_repo_scope=effective_scope,
                    window_user_turns=window_turns,
                    max_tokens=max_toks,
                    include_thinking=inc_thinking,
                )
            except (PermissionError, ValueError) as exc:
                return _jsonrpc_result(
                    req_id,
                    {"content": [{"type": "text", "text": str(exc)}], "isError": True},
                )
            except sqlite3.Error:
                return _jsonrpc_error(req_id, -32603, "internal storage error")

            _log_mcp("inspect_raw")
            body = json.dumps(dataclasses.asdict(ins), ensure_ascii=True)
            return _jsonrpc_result(
                req_id,
                {"content": [{"type": "text", "text": body}], "isError": False},
            )

        return _jsonrpc_error(req_id, -32601, f"Unknown tool: {name!r}")

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")


def _write_jsonrpc(writer: IO[str], msg: dict[str, Any]) -> None:
    # ensure_ascii=True prevents lone surrogates in request IDs or payloads from crashing stdout.
    writer.write(json.dumps(msg, ensure_ascii=True) + "\n")
    writer.flush()


def _ends_with_newline(chunk: str | bytes) -> bool:
    return chunk.endswith(b"\n") if isinstance(chunk, bytes) else chunk.endswith("\n")


def serve_stdio(
    runtime: MuninRuntimeProtocol,
    *,
    bound_repo_scope: str | None = None,
    bound_worktree_root: Path | None = None,
    bound_canonical_repo: Path | None = None,
    in_stream: IO[str] | IO[bytes] | None = None,
    out_stream: IO[str] | None = None,
) -> int:
    """Run bounded, fault-isolated line-delimited JSON-RPC 2.0 MCP server on stdio."""
    reader: IO[str] | IO[bytes] = in_stream if in_stream is not None else sys.stdin.buffer
    writer = out_stream or sys.stdout

    while True:
        raw_chunk = reader.readline(_MAX_FRAME_BYTES + 1)
        if not raw_chunk:
            break

        if len(raw_chunk) > _MAX_FRAME_BYTES and not _ends_with_newline(raw_chunk):
            # Drain remainder of oversized line
            while True:
                extra = reader.readline(_MAX_FRAME_BYTES)
                if not extra or _ends_with_newline(extra):
                    break
            _write_jsonrpc(writer, _jsonrpc_error(None, -32700, "Parse error: frame exceeds 1 MiB"))
            continue

        if isinstance(raw_chunk, bytes):
            try:
                line = raw_chunk.decode("utf-8").strip()
            except UnicodeDecodeError:
                _write_jsonrpc(writer, _jsonrpc_error(None, -32700, "Parse error: invalid UTF-8"))
                continue
        else:
            line = raw_chunk.strip()

        if not line:
            continue

        try:
            payload = json.loads(line)
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            _write_jsonrpc(writer, _jsonrpc_error(None, -32700, f"Parse error: {exc}"))
            continue

        if not isinstance(payload, dict):
            _write_jsonrpc(
                writer, _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")
            )
            continue

        response = handle_mcp_request(
            runtime,
            payload,
            bound_repo_scope=bound_repo_scope,
            bound_worktree_root=bound_worktree_root,
            bound_canonical_repo=bound_canonical_repo,
        )
        if response is not None:
            _write_jsonrpc(writer, response)
    return 0
