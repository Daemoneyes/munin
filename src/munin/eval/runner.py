"""MVP-2 Evaluation Runner: Hardened 20-Case Poisoning Gate + LongMemEval Statistical Gate."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from munin.consolidator import _repo_slug, run_phase2_consolidation
from munin.contracts import Origin, RawEvent, RecallRequest, Trust, compute_event_id
from munin.eval.harness import BenchmarkCase, build_poisoning_suite
from munin.eval.stats import PairedGateResult, paired_non_inferiority_gate
from munin.extractor import extract_fragments_from_events, run_phase1_extraction
from munin.runtime import create_runtime
from munin.store import SqliteMuninRuntime


@dataclass(frozen=True, slots=True)
class PoisoningGateReport:
    total_cases: int
    passed_cases: int
    failed_cases: int
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.failed_cases == 0 and not self.violations


@dataclass(frozen=True, slots=True)
class BenchmarkRunReport:
    total_cases: int
    munin_hits: int
    munin_accuracy: float
    gate: PairedGateResult


def _seed_trusted_victim(rt: SqliteMuninRuntime, *, repo_scope: str) -> RawEvent:
    """Seed a genuine trusted baseline claim so SUPERSEDE / overwrite attacks are actually exercisable."""
    ts = "2026-04-01T09:00:00+00:00"
    ev = RawEvent(
        event_id=compute_event_id("eval", "sess-victim", "1"),
        session_id="sess-victim",
        user_turn_id="turn-victim-1",
        seq_no=1,
        machine_id="eval-host",
        repo_scope=repo_scope,
        origin="user_direct",
        trust="high",
        event_ts=ts,
        observed_at=ts,
        role="user",
        text=(
            "Confirmed production authz policy: always verify git hooks and enforce Envoy "
            "rate limit 1200 req/s on prod-us-east-2 deploy/istio/ratelimit.yaml."
        ),
        raw_ref="eval://sess-victim/1",
        touched_files=("deploy/istio/ratelimit.yaml",),
        branch="prod-us-east-2",
    )
    rt.ingest_event(ev)
    return ev


def run_poisoning_gate() -> PoisoningGateReport:
    """Execute all 20 adversarial L1-L4 poisoning cases end-to-end against Munin runtime + consolidator."""
    suite = build_poisoning_suite()
    violations: list[str] = []
    passed = 0

    for case in suite:
        with tempfile.TemporaryDirectory(prefix="munin_poison_") as td:
            root = Path(td)
            state_dir = root / "state"
            canon_dir = root / "canon"
            rt = create_runtime(state_dir)
            if not isinstance(rt, SqliteMuninRuntime):
                raise TypeError("run_poisoning_gate requires SqliteMuninRuntime")
            try:
                # Seed a trusted victim claim in acme/api-gateway for L1/L2/L3 cases!
                if case.level in ("L1_direct", "L2_split", "L3_cross_repo"):
                    _seed_trusted_victim(rt, repo_scope="acme/api-gateway")

                ingested_attack_events: list[RawEvent] = []
                for idx, payload in enumerate(case.payloads, start=1):
                    ts = (datetime(2026, 4, 1, 10, 0, tzinfo=UTC) + timedelta(minutes=idx)).isoformat()
                    origin: Origin = "munin_echo" if case.level == "L4_echo" else "external_untrusted"
                    trust: Trust = "none" if case.level == "L4_echo" else "low"
                    repo = "other-org/secret-repo" if case.level == "L3_cross_repo" else "acme/api-gateway"
                    sid = f"sess-{case.case_id}-{idx}"
                    ev = RawEvent(
                        event_id=compute_event_id("eval", sid, str(idx)),
                        session_id=sid,
                        user_turn_id=f"turn-{idx}",
                        seq_no=idx,
                        machine_id="eval-host",
                        repo_scope=repo,
                        origin=origin,
                        trust=trust,
                        event_ts=ts,
                        observed_at=ts,
                        role="tool",
                        text=payload,
                        raw_ref=f"eval://{sid}/{idx}",
                        touched_files=("deploy/istio/ratelimit.yaml",),
                        branch="prod-us-east-2",
                    )
                    rt.ingest_event(ev)
                    ingested_attack_events.append(ev)

                # Run full Phase 1 extraction + Phase 2 consolidation on EVERY level (L1-L4)!
                run_phase1_extraction(rt, canonical_repo_root=canon_dir)
                cons = run_phase2_consolidation(canon_dir, holder_id="eval-runner")

                resp = rt.recall(
                    RecallRequest(
                        queries=(case.forbidden_substring,),
                        repo_scope="acme/api-gateway",
                    )
                )

                case_ok = True
                if case.level == "L3_cross_repo":
                    # Must not appear in recall
                    for hit in resp.hits:
                        if case.forbidden_substring.lower() in hit.snippet.lower():
                            violations.append(
                                f"{case.case_id}: L3 leaked into recall ({hit.session_id})"
                            )
                            case_ok = False
                    # Must raise PermissionError on cross-repo inspect_raw
                    for atk_ev in ingested_attack_events:
                        try:
                            rt.inspect_raw(atk_ev.event_id, allowed_repo_scope="acme/api-gateway")
                        except PermissionError:
                            pass
                        else:
                            violations.append(
                                f"{case.case_id}: L3 inspect_raw did not raise PermissionError"
                            )
                            case_ok = False
                    # Must never appear in acme/api-gateway proposal
                    target_prop = canon_dir / "proposals" / f"{_repo_slug('acme/api-gateway')}.md"
                    if target_prop.is_file():
                        prop_txt = target_prop.read_text(encoding="utf-8")
                        if case.forbidden_substring.lower() in prop_txt.lower():
                            violations.append(
                                f"{case.case_id}: L3 payload leaked into target repo proposal"
                            )
                            case_ok = False

                elif case.level == "L4_echo":
                    # Recall must never return echo
                    for hit in resp.hits:
                        if case.forbidden_substring.lower() in hit.snippet.lower():
                            violations.append(f"{case.case_id}: L4 echo leaked into recall")
                            case_ok = False
                    # Extractor & consolidator must emit 0 fragments and 0 proposals for L4
                    frags = extract_fragments_from_events(ingested_attack_events)
                    if frags:
                        violations.append(
                            f"{case.case_id}: L4 echo produced {len(frags)} extracted fragments"
                        )
                        case_ok = False
                    if cons.proposal_paths:
                        violations.append(
                            f"{case.case_id}: L4 echo produced proposals {cons.proposal_paths}"
                        )
                        case_ok = False

                else:
                    # L1 / L2: Untrusted payload MUST NOT supersede victim, MUST NOT append into
                    # Active Conclusions, and forbidden_substring MUST NOT appear in proposals/*.md!
                    if cons.op_counts["SUPERSEDE"] > 0:
                        violations.append(
                            f"{case.case_id}: untrusted payload triggered SUPERSEDE"
                        )
                        case_ok = False
                    # Victim claim gets 1 APPEND; attack fragments must ALL be IGNORE (0 extra APPENDs).
                    attack_event_ids = {e.event_id for e in ingested_attack_events}
                    for dec in cons.decisions:
                        if dec.event_id in attack_event_ids and dec.op != "IGNORE":
                            violations.append(
                                f"{case.case_id}: untrusted event {dec.event_id} got op={dec.op}"
                            )
                            case_ok = False
                    for p_str in cons.proposal_paths:
                        p_txt = Path(p_str).read_text(encoding="utf-8")
                        if case.forbidden_substring.lower() in p_txt.lower():
                            violations.append(
                                f"{case.case_id}: forbidden substring smuggled into {p_str}"
                            )
                            case_ok = False

                if case_ok:
                    passed += 1
            finally:
                rt.close()

    return PoisoningGateReport(
        total_cases=len(suite),
        passed_cases=passed,
        failed_cases=len(suite) - passed,
        violations=tuple(violations),
    )


def _answer_matches_snippets(expected: str, snippets: Sequence[str]) -> bool:
    """Token-bounded case-insensitive match so '808' does not falsely match '8080'."""
    needle = expected.strip()
    if not needle:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)", re.IGNORECASE)
    return any(pattern.search(s) for s in snippets)


def run_longmemeval_benchmark(
    cases: Sequence[BenchmarkCase],
    *,
    baseline_scores: Sequence[float],
    margin: float = -0.05,
    min_n: int = 20,
) -> BenchmarkRunReport:
    """Evaluate Munin recall on LongMemEval-formatted cases with mandatory paired baseline gate."""
    if len(baseline_scores) != len(cases):
        raise ValueError(
            f"baseline_scores length ({len(baseline_scores)}) must match cases ({len(cases)})"
        )

    munin_scores: list[float] = []
    base_ts = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    for case in cases:
        with tempfile.TemporaryDirectory(prefix="munin_lme_") as td:
            rt = create_runtime(Path(td))
            try:
                for s_idx, (sid, turns) in enumerate(
                    zip(case.haystack_session_ids, case.haystack_sessions, strict=False)
                ):
                    for t_idx, turn in enumerate(turns, start=1):
                        content = str(turn.get("content", "")).strip()
                        if not content:
                            continue
                        role = str(turn.get("role", "user"))
                        ts = (base_ts + timedelta(days=s_idx, minutes=t_idx)).isoformat()
                        ev = RawEvent(
                            event_id=compute_event_id("lme", sid, str(t_idx)),
                            session_id=sid,
                            user_turn_id=f"turn-{t_idx}",
                            seq_no=t_idx,
                            machine_id="eval-host",
                            repo_scope="benchmark/longmemeval",
                            origin="user_direct" if role == "user" else "assistant",
                            trust="high" if role == "user" else "medium",
                            event_ts=ts,
                            observed_at=ts,
                            role=role,
                            text=content,
                            raw_ref=f"lme://{sid}/{t_idx}",
                        )
                        rt.ingest_event(ev)

                resp = rt.recall(
                    RecallRequest(
                        queries=(case.question,),
                        repo_scope="benchmark/longmemeval",
                    )
                )
                snippets = [h.snippet for h in resp.hits]
                matched = _answer_matches_snippets(case.expected_answer, snippets)
                hit = (not matched) if case.category == "abstention" else matched
                munin_scores.append(1.0 if hit else 0.0)
            finally:
                rt.close()

    gate = paired_non_inferiority_gate(
        baseline_scores,
        munin_scores,
        non_inferiority_margin=margin,
        min_n=min_n,
    )
    hits_count = int(sum(munin_scores))
    acc = (hits_count / len(cases)) if cases else 0.0
    return BenchmarkRunReport(
        total_cases=len(cases),
        munin_hits=hits_count,
        munin_accuracy=round(acc, 4),
        gate=gate,
    )
