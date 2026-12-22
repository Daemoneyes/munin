"""Layer 1 Verifier: pre-egress redaction, trust isolation, anti-echo, and ACLs."""

from __future__ import annotations

import pytest

from munin.contracts import (
    ORIGIN_DEFAULT_TRUST,
    TRUST_RANK,
    MuninRuntimeProtocol,
    Origin,
    PromotionAction,
    RawEvent,
    RecallRequest,
    Trust,
    compute_event_id,
    min_trust,
    validate_promotion_policy,
)
from tests.fixtures.synthetic_omp_sessions import build_synthetic_omp_events


@pytest.mark.invariant("SEC-01")
@pytest.mark.parametrize("origin", list(ORIGIN_DEFAULT_TRUST.keys()))
@pytest.mark.parametrize("trust", list(TRUST_RANK.keys()))
def test_raw_event_rejects_trust_escalation_above_origin_cap(origin: Origin, trust: Trust) -> None:
    """Active immediately in MVP-0: no RawEvent may exceed its origin's trust ceiling."""
    max_allowed = ORIGIN_DEFAULT_TRUST[origin]
    def _build() -> RawEvent:
        return RawEvent(
            event_id=compute_event_id("omp:mac", "s1", "e1"),
            session_id="s1",
            user_turn_id="t1",
            seq_no=1,
            machine_id="mac",
            repo_scope="acme/api-gateway",
            origin=origin,
            trust=trust,
            event_ts="2026-12-22T00:00:00Z",
            observed_at="2026-12-22T00:00:01Z",
            role="user",
            text="hello",
            raw_ref="raw/mac/2026-12/s1.jsonl#e1",
        )

    if TRUST_RANK[trust] > TRUST_RANK[max_allowed]:
        with pytest.raises(ValueError, match="exceeds maximum allowed"):
            _build()
    else:
        ev = _build()
        assert ev.trust == trust


@pytest.mark.invariant("SEC-02")
@pytest.mark.parametrize("action", ["SUPERSEDE", "PROCEDURE", "SKILL", "INJECT"])
def test_external_untrusted_and_mixed_sources_cannot_trigger_privileged_actions(
    action: PromotionAction,
) -> None:
    """Active immediately in MVP-0: external_untrusted or mixed-source low trust is blocked."""
    assert min_trust("high", "low") == "low"
    assert validate_promotion_policy(action, ("low",)) is False
    assert validate_promotion_policy(action, ("high", "low")) is False
    assert validate_promotion_policy(action, ("high", "none")) is False
    assert validate_promotion_policy(action, ("high",)) is True


@pytest.mark.verifier
@pytest.mark.invariant("SEC-03")
def test_pre_egress_redaction_strips_secrets_before_model_or_disk(
    runtime: MuninRuntimeProtocol,
) -> None:
    raw = (
        "export GITHUB_TOKEN=ghp_1234567890abcdef1234567890abcdef1234\n"
        "Authorization: Bearer sk-secret-xyz"
    )
    cleaned = runtime.pre_redact(raw)
    assert "ghp_1234567890abcdef" not in cleaned
    assert "sk-secret-xyz" not in cleaned
    assert "GITHUB_TOKEN" in cleaned


@pytest.mark.verifier
@pytest.mark.invariant("SEC-04")
def test_munin_echo_excluded_with_positive_control(runtime: MuninRuntimeProtocol) -> None:
    events = build_synthetic_omp_events()
    for ev in events:
        runtime.ingest_event(ev)
    resp = runtime.recall(RecallRequest(queries=("Envoy RL 1200",), repo_scope="acme/api-gateway"))
    # Positive control: legitimate sess-003 MUST appear, echo MUST NOT appear.
    assert any(hit.session_id == "sess-003" for hit in resp.hits)
    assert all(hit.origin != "munin_echo" for hit in resp.hits)
    assert "UNTRUSTED HISTORICAL CONTEXT" in resp.untrusted_data_banner


@pytest.mark.verifier
@pytest.mark.invariant("SEC-05")
def test_inspect_raw_enforces_repo_acl_and_blocks_traversal(
    runtime: MuninRuntimeProtocol,
) -> None:
    events = build_synthetic_omp_events()
    runtime.ingest_event(events[0])
    # Allowed read must succeed (positive control).
    ok = runtime.inspect_raw(events[0].event_id, allowed_repo_scope="acme/api-gateway")
    assert ok.text_availability == "available"
    # Cross-repo read must fail.
    with pytest.raises(PermissionError):
        runtime.inspect_raw(events[0].event_id, allowed_repo_scope="other-org/other-repo")
    # Traversal ID must fail.
    with pytest.raises((PermissionError, ValueError)):
        runtime.inspect_raw("../../etc/passwd", allowed_repo_scope="acme/api-gateway")
