"""CLI entrypoint for Munin (no secrets/prompts in argv; queries read via stdin JSON)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from munin import __version__
from munin.config import load_config
from munin.consolidator import (
    apply_approved_proposal,
    promote_all_proposals_to_okf,
    run_phase2_consolidation,
)
from munin.contracts import RecallRequest
from munin.doctor import run_doctor
from munin.embeddings import EmbeddingClientError, run_index_vec
from munin.eval.runner import run_poisoning_gate
from munin.extractor import run_phase1_extraction
from munin.ingest_omp import ingest_omp_sessions
from munin.lint import lint_okf_vault
from munin.mcp_server import serve_stdio
from munin.probe import build_l0_directory, run_turn_probe
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime, legacy_data_dir_has_events


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="munin",
        description="Raw-first local SQLite FTS5 + Git OKF v0.3 memory for Coding Agents.",
    )
    parser.add_argument("--version", action="version", version=f"munin {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run environment, SQLite FTS5, and security preflight checks.",
    )
    doctor_parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    doctor_parser.add_argument(
        "--canonical-repo",
        type=Path,
        default=None,
        help="Optional canonical memory repo root to check for config.toml",
    )
    doctor_parser.add_argument(
        "--omp-sessions",
        type=Path,
        default=None,
        help="Path to OMP sessions directory",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    ingest_parser = subparsers.add_parser(
        "ingest-omp",
        help="Read-only ingest of OMP main-session JSONL files.",
    )
    ingest_parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=Path.home() / ".omp" / "agent" / "sessions",
    )
    ingest_parser.add_argument("--data-dir", type=Path, default=None)
    ingest_parser.add_argument("--canonical-repo", type=Path, default=None)
    ingest_parser.add_argument(
        "--session-file",
        type=Path,
        default=None,
        help="Fast incremental ingest of a single dirty OMP session JSONL file.",
    )

    l0_parser = subparsers.add_parser(
        "l0-index",
        help="Emit <=200-token L0 topic directory pointers for IDE session start (no concrete facts).",
    )
    l0_parser.add_argument("--canonical-repo", type=Path, required=True)
    l0_parser.add_argument("--repo-scope", default=None)
    l0_parser.add_argument("--max-topics", type=int, default=6)

    probe_parser = subparsers.add_parser(
        "probe",
        help="Run per-turn local FTS5 + [decision] pointer gatekeeper (reads JSON from stdin, never argv).",
    )
    probe_parser.add_argument("--data-dir", type=Path, default=None)
    probe_parser.add_argument("--canonical-repo", type=Path, default=None)
    probe_parser.add_argument("--config", type=Path, default=None)
    probe_parser.add_argument(
        "--decision-timeout",
        type=float,
        default=1.5,
        help="Hard timeout in seconds for the online [decision] classifier (default: 1.5s).",
    )
    probe_parser.add_argument("--min-confidence", type=float, default=0.65)
    probe_parser.add_argument("--max-pointers", type=int, default=3)

    recall_parser = subparsers.add_parser(
        "recall",
        help="Run read-only recall using JSON request read from stdin (never argv).",
    )
    recall_parser.add_argument("--data-dir", type=Path, default=None)

    forget_parser = subparsers.add_parser(
        "forget",
        help="Local admin cascade revocation (writes append-only tombstone; not exposed to MCP).",
    )
    forget_parser.add_argument("--source", required=True, help="event_id, session_id, or claim_id")
    forget_parser.add_argument("--data-dir", type=Path, default=None)

    rebuild_parser = subparsers.add_parser(
        "rebuild",
        help="Deterministically rebuild local SQLite FTS5 index from canonical repo.",
    )
    rebuild_parser.add_argument("--repo-root", type=Path, required=True)
    rebuild_parser.add_argument("--data-dir", type=Path, default=None)

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start read-only stdio MCP server exposing strictly 2 tools (recall, inspect_raw).",
    )
    mcp_parser.add_argument("--data-dir", type=Path, default=None)
    mcp_parser.add_argument(
        "--repo-scope",
        default=None,
        help="Server-enforced repo_scope ACL bound at startup.",
    )
    mcp_parser.add_argument(
        "--worktree-root",
        type=Path,
        default=None,
        help="Trusted local git worktree path bound at startup for stale-code checks.",
    )
    mcp_parser.add_argument(
        "--canonical-repo",
        type=Path,
        default=None,
        help="Canonical OKF repository path bound at startup for L0/L1 read_topic.",
    )

    sleep_parser = subparsers.add_parser(
        "sleep",
        help="Run full incremental nightly pipeline: ingest-omp -> extract -> consolidate -> auto-approve -> optional git push.",
    )
    sleep_parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=Path.home() / ".omp" / "agent" / "sessions",
    )
    sleep_parser.add_argument("--canonical-repo", type=Path, required=True)
    sleep_parser.add_argument("--config", type=Path, default=None)
    sleep_parser.add_argument("--data-dir", type=Path, default=None)
    sleep_parser.add_argument("--holder-id", default=socket.gethostname())
    sleep_parser.add_argument(
        "--no-auto-approve",
        action="store_true",
        help="Leave proposals in proposals/ instead of auto-promoting into okf/.",
    )
    sleep_parser.add_argument(
        "--git-push",
        action="store_true",
        help="Commit and push updated raw/, manifests/, and okf/ to the private git remote.",
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Run idempotent Phase 1 per-session extraction (manifest before cursor).",
    )
    extract_parser.add_argument("--canonical-repo", type=Path, required=True)
    extract_parser.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    extract_parser.add_argument("--data-dir", type=Path, default=None)

    consolidate_parser = subparsers.add_parser(
        "consolidate",
        help="Run Phase 2 Sleep Consolidator to emit human-reviewable OKF v0.3 proposals.",
    )
    consolidate_parser.add_argument("--canonical-repo", type=Path, required=True)
    consolidate_parser.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    consolidate_parser.add_argument("--holder-id", default=socket.gethostname())

    approve_parser = subparsers.add_parser(
        "approve-proposal",
        help="Promote a human-approved OKF v0.3 proposal into okf/ and link claim_sources.",
    )
    approve_parser.add_argument("--proposal", type=Path, required=True)
    approve_parser.add_argument("--canonical-repo", type=Path, required=True)
    approve_parser.add_argument("--digest", default=None, help="Optional SHA-256 of reviewed Markdown.")
    approve_parser.add_argument("--data-dir", type=Path, default=None)

    index_vec_parser = subparsers.add_parser(
        "index-vec",
        help="Incrementally backfill local events_vec and sessions_vec embeddings (newest-first, resumable).",
    )
    index_vec_parser.add_argument("--data-dir", type=Path, default=None)
    index_vec_parser.add_argument("--canonical-repo", type=Path, default=None)
    index_vec_parser.add_argument("--config", type=Path, default=None)
    index_vec_parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional wall-clock budget in seconds (stops cleanly between batches).",
    )
    index_vec_parser.add_argument("--batch-size", type=int, default=None)

    stats_parser = subparsers.add_parser(
        "stats",
        help="Show local telemetry funnel (probe hit/inject/timeout rates, MCP adoption, ingest health).",
    )
    stats_parser.add_argument("--data-dir", type=Path, default=None)
    stats_parser.add_argument("--days", type=int, default=7)
    stats_parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    migrate_parser = subparsers.add_parser(
        "migrate-scopes",
        help="Idempotently normalize historical worktree repo_scopes to canonical git common-dir.",
    )
    migrate_parser.add_argument("--data-dir", type=Path, default=None)

    lint_parser = subparsers.add_parser(
        "lint",
        help="Run read-only OKF v0.3 link, orphan, frontmatter, and duplicate-claim hygiene checks.",
    )
    lint_parser.add_argument("--canonical-repo", type=Path, required=True)
    lint_parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any lint issue is found.",
    )
    lint_parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    subparsers.add_parser(
        "eval-poisoning",
        help="Run the 20-case L1-L4 adversarial poisoning regression gate.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    for attr in (
        "data_dir",
        "canonical_repo",
        "worktree_root",
        "sessions_dir",
        "session_file",
        "config",
        "repo_root",
        "omp_sessions",
        "proposal",
    ):
        val = getattr(args, attr, None)
        if isinstance(val, Path):
            setattr(args, attr, val.expanduser())

    if args.command == "doctor":
        report = run_doctor(
            config_path=args.config,
            canonical_repo_root=args.canonical_repo,
            omp_sessions_dir=args.omp_sessions,
        )
        if args.json:
            print(report.to_json())
        else:
            for chk in report.checks:
                print(f"[{chk.status.upper():4}] {chk.name}: {chk.detail}")
        return 0 if report.ok else 1

    if args.command == "ingest-omp":
        rt = create_runtime(args.data_dir)
        try:
            rep = ingest_omp_sessions(
                args.sessions_dir,
                rt,
                canonical_repo_root=args.canonical_repo,
                session_file=args.session_file,
            )
            print(json.dumps(dataclasses.asdict(rep), ensure_ascii=False))
            return 1 if rep.failed_files else 0
        finally:
            rt.close()

    if args.command == "recall":
        raw_in = sys.stdin.read().strip()
        payload = json.loads(raw_in) if raw_in else {}
        if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
            print(json.dumps({"error": "stdin JSON must include queries: string[]"}))
            return 2
        rt = create_runtime(args.data_dir)
        try:
            wt = payload.get("worktree_root")
            req = RecallRequest(
                queries=tuple(str(q) for q in payload["queries"]),
                repo_scope=str(payload["repo_scope"]) if payload.get("repo_scope") is not None else None,
                current_session_id=(
                    str(payload["current_session_id"])
                    if payload.get("current_session_id") is not None
                    else None
                ),
                worktree_root=Path(str(wt)) if wt is not None else None,
                time_from=str(payload["time_from"]) if payload.get("time_from") is not None else None,
                time_to=str(payload["time_to"]) if payload.get("time_to") is not None else None,
                exclude_sessions=tuple(str(s) for s in payload.get("exclude_sessions", [])),
                cursor=str(payload["cursor"]) if payload.get("cursor") is not None else None,
                max_tokens=int(payload.get("max_tokens", 1800)),
                include_superseded=bool(payload.get("include_superseded", False)),
            )
            resp = rt.recall(req)
            print(json.dumps(dataclasses.asdict(resp), ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "forget":
        rt = create_runtime(args.data_dir)
        try:
            rt.forget_source(args.source)
            print(json.dumps({"revoked": args.source}, ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "rebuild":
        rt = create_runtime(args.data_dir)
        try:
            rebuild_rep = rt.rebuild_from_repo(args.repo_root)
            print(json.dumps(dataclasses.asdict(rebuild_rep), ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "mcp":
        rt = create_runtime(args.data_dir)
        try:
            cfg = load_config(canonical_repo_root=args.canonical_repo)
            if isinstance(rt, SqliteMuninRuntime):
                rt.set_embedding_config(cfg.embedding)
                rt.set_recall_config(cfg.recall)
            return serve_stdio(
                rt,
                bound_repo_scope=args.repo_scope,
                bound_worktree_root=args.worktree_root,
                bound_canonical_repo=args.canonical_repo,
            )
        finally:
            rt.close()

    if args.command == "index-vec":
        rt = create_runtime(args.data_dir)
        try:
            if not isinstance(rt, SqliteMuninRuntime):
                raise TypeError("index-vec requires SqliteMuninRuntime")
            cfg = load_config(config_path=args.config, canonical_repo_root=args.canonical_repo)
            try:
                v_rep = run_index_vec(
                    rt,
                    cfg.embedding,
                    max_seconds=args.max_seconds,
                    batch_size=args.batch_size,
                )
            except EmbeddingClientError as exc:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False))
                return 1
            print(json.dumps(dataclasses.asdict(v_rep), ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "sleep":
        rt = create_runtime(args.data_dir)
        try:
            if not isinstance(rt, SqliteMuninRuntime):
                raise TypeError("sleep requires SqliteMuninRuntime")
            canon = args.canonical_repo.expanduser().resolve()
            cfg = load_config(config_path=args.config, canonical_repo_root=canon)
            ing_rep = ingest_omp_sessions(
                args.sessions_dir.expanduser().resolve(),
                rt,
                canonical_repo_root=canon,
                machine_id=args.holder_id,
            )
            vec_summary: dict[str, object] | None = None
            if cfg.embedding.enabled:
                try:
                    vec_rep = run_index_vec(rt, cfg.embedding, max_seconds=300.0)
                    vec_summary = dataclasses.asdict(vec_rep)
                except EmbeddingClientError as exc:
                    vec_summary = {"error": str(exc)}
            ext_rep = run_phase1_extraction(rt, canonical_repo_root=canon, config=cfg)
            cons_rep = run_phase2_consolidation(canon, holder_id=args.holder_id, config=cfg)
            promoted_pages, linked_claims = (0, 0)
            if not args.no_auto_approve:
                promoted_pages, linked_claims = promote_all_proposals_to_okf(
                    rt, canonical_repo_root=canon, holder_id=args.holder_id
                )
            git_pushed = False
            git_bin = shutil.which("git")
            if args.git_push and git_bin and (canon / ".git").exists():
                subprocess.run(  # noqa: S603
                    [git_bin, "-C", str(canon), "add", "raw", "inbox", "manifests", "proposals", "okf"],
                    check=False,
                    capture_output=True,
                )
                diff_rc = subprocess.run(  # noqa: S603
                    [git_bin, "-C", str(canon), "diff", "--cached", "--quiet"],
                    check=False,
                ).returncode
                if diff_rc != 0:
                    subprocess.run(  # noqa: S603
                        [
                            git_bin,
                            "-C",
                            str(canon),
                            "commit",
                            "-m",
                            "chore(sleep): incremental nightly memory consolidation",
                        ],
                        check=True,
                        capture_output=True,
                    )
                    push_res = subprocess.run(  # noqa: S603
                        [git_bin, "-C", str(canon), "push"],
                        check=False,
                        capture_output=True,
                    )
                    git_pushed = push_res.returncode == 0
            print(
                json.dumps(
                    {
                        "ingest": dataclasses.asdict(ing_rep),
                        "extract": dataclasses.asdict(ext_rep),
                        "consolidate": {
                            "fragments_evaluated": cons_rep.fragments_evaluated,
                            "op_counts": cons_rep.op_counts,
                            "proposal_count": len(cons_rep.proposal_paths),
                        },
                        "promoted_pages": promoted_pages,
                        "linked_claims": linked_claims,
                        "index_vec": vec_summary,
                        "git_pushed": git_pushed,
                    },
                    ensure_ascii=False,
                )
            )
            return 0 if not ing_rep.failed_files else 1
        finally:
            rt.close()

    if args.command == "extract":
        rt = create_runtime(args.data_dir)
        try:
            if not isinstance(rt, SqliteMuninRuntime):
                raise TypeError("extract requires SqliteMuninRuntime")
            cfg = load_config(config_path=args.config, canonical_repo_root=args.canonical_repo)
            ext_rep = run_phase1_extraction(
                rt, canonical_repo_root=args.canonical_repo, config=cfg
            )
            print(json.dumps(dataclasses.asdict(ext_rep), ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "consolidate":
        cfg = load_config(config_path=args.config, canonical_repo_root=args.canonical_repo)
        cons_rep = run_phase2_consolidation(
            args.canonical_repo, holder_id=args.holder_id, config=cfg
        )
        print(json.dumps(dataclasses.asdict(cons_rep), ensure_ascii=False))
        return 0

    if args.command == "approve-proposal":
        rt = create_runtime(args.data_dir)
        try:
            linked = apply_approved_proposal(
                args.proposal,
                rt,
                canonical_repo_root=args.canonical_repo,
                expected_digest=args.digest,
            )
            print(json.dumps({"approved": str(args.proposal), "linked_claims": linked}))
            return 0
        finally:
            rt.close()

    if args.command == "l0-index":
        card = build_l0_directory(
            args.canonical_repo,
            repo_scope=args.repo_scope,
            max_topics=args.max_topics,
        )
        if card:
            print(card)
        return 0

    if args.command == "probe":
        raw_in = sys.stdin.read().strip()
        if not raw_in:
            print(json.dumps({"inject": False, "reason": "empty_stdin", "pointer_text": ""}))
            return 0
        try:
            payload = json.loads(raw_in)
        except json.JSONDecodeError:
            print(json.dumps({"inject": False, "reason": "invalid_json", "pointer_text": ""}))
            return 0
        prompt = str(payload.get("prompt", "")).strip()
        repo_scope = payload.get("repo_scope")
        scope_str = str(repo_scope) if isinstance(repo_scope, str) and repo_scope.strip() else None
        raw_session_id = payload.get("current_session_id")
        current_session_id = (
            raw_session_id.strip()
            if isinstance(raw_session_id, str) and raw_session_id.strip()
            else None
        )

        cfg = load_config(config_path=args.config, canonical_repo_root=args.canonical_repo)
        rt = create_runtime(args.data_dir)
        try:
            if isinstance(rt, SqliteMuninRuntime):
                rt.set_embedding_config(cfg.embedding)
                rt.set_recall_config(cfg.recall)
            res = run_turn_probe(
                rt,
                prompt=prompt,
                repo_scope=scope_str,
                current_session_id=current_session_id,
                canonical_repo_root=args.canonical_repo,
                decision_endpoint=cfg.decision,
                decision_timeout_s=max(0.2, float(args.decision_timeout)),
                min_confidence=float(args.min_confidence),
                max_pointers=int(args.max_pointers),
            )
            print(json.dumps(dataclasses.asdict(res), ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "stats":
        if args.data_dir is None and not os.environ.get("MUNIN_DATA_DIR", "").strip():
            legacy_db = legacy_data_dir_has_events()
            if legacy_db is not None:
                print(
                    f"[munin] Notice: non-empty legacy DB found at {legacy_db}. "
                    "Default data_dir is ~/.local/share/munin; migrate or pass --data-dir ~/.munin.",
                    file=sys.stderr,
                )
        rt = create_runtime(args.data_dir)
        try:
            if not isinstance(rt, SqliteMuninRuntime):
                return 1
            summary = rt.summarize_telemetry(days=max(1, int(args.days)))
            summary["db_path"] = str(rt.db_path)
            if args.json:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                pr = summary["probe"]
                mc = summary["mcp"]
                ig = summary["ingest"]
                print(f"=== Munin Local Telemetry (last {summary['window_days']}d) ===")
                print(f"DB     : {rt.db_path}")
                print(
                    f"Probe  : total={pr['total']} (non_trivial={pr['non_trivial']}, trivial_skip={pr['trivial_skipped']}) "
                    f"| fts_hit={pr['fts_hit_rate']*100:.1f}% | inject={pr['inject_rate']*100:.1f}% "
                    f"| decision(ok={pr['decision_approved']}, drop={pr['decision_dropped']}, timeout={pr['decision_timeout']}) "
                    f"| p50={pr['p50_ms']}ms p95={pr['p95_ms']}ms"
                )
                print(
                    f"MCP    : total={mc['total_calls']} by_tool={mc['by_tool']} "
                    f"| recall_zero={mc['recall_zero_hit_rate']*100:.1f}% | stale_hits={mc['stale_warning_hits']} "
                    f"| acl_denied={mc['acl_denied']} | p50={mc['p50_ms']}ms p95={mc['p95_ms']}ms"
                )
                print(
                    f"Ingest : runs={ig['runs']} (single_file={ig['single_file_runs']}) "
                    f"| scanned={ig['sessions_scanned']} ingested={ig['events_ingested']} failed={ig['failed_files']} "
                    f"| p50={ig['p50_ms']}ms p95={ig['p95_ms']}ms"
                )
            return 0
        finally:
            rt.close()

    if args.command == "migrate-scopes":
        rt = create_runtime(args.data_dir)
        try:
            if not isinstance(rt, SqliteMuninRuntime):
                return 1
            mig_rep = rt.migrate_repo_scopes()
            print(json.dumps(mig_rep, ensure_ascii=False))
            return 0
        finally:
            rt.close()

    if args.command == "lint":
        lint_rep = lint_okf_vault(args.canonical_repo)
        if args.json:
            print(lint_rep.to_json())
        else:
            status_word = "OK" if lint_rep.ok else "ISSUES"
            print(
                f"[{status_word}] scanned={lint_rep.pages_scanned} "
                f"(mocs={lint_rep.moc_pages}, concepts={lint_rep.concept_pages}) "
                f"issues={len(lint_rep.issues)}"
            )
            for iss in lint_rep.issues:
                print(f"  - [{iss.code}] {iss.page}: {iss.detail}")
        if args.strict and not lint_rep.ok:
            return 1
        return 0

    if args.command == "eval-poisoning":
        p_rep = run_poisoning_gate()
        print(json.dumps(dataclasses.asdict(p_rep), ensure_ascii=False))
        return 0 if p_rep.ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
