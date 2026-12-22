"""Unit tests for Layer 2 paired non-inferiority stats and benchmark harness."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from statistics import NormalDist

import pytest

from munin.eval.harness import build_poisoning_suite, load_longmemeval_stratified
from munin.eval.stats import _nearest_rank_quantile, paired_non_inferiority_gate


def test_paired_gate_passes_when_candidate_matches_or_beats_baseline() -> None:
    baseline = [1.0] * 16 + [0.0] * 4
    candidate = [1.0] * 20
    res = paired_non_inferiority_gate(baseline, candidate, non_inferiority_margin=-0.02)
    assert res.method == "tango_paired_score"
    assert res.verdict == "pass"
    assert res.mean_diff == pytest.approx(0.20)


def test_paired_gate_fails_on_clear_regression() -> None:
    baseline = [1.0] * 25 + [0.0] * 5
    candidate = [1.0] * 15 + [0.0] * 15
    res = paired_non_inferiority_gate(baseline, candidate, non_inferiority_margin=-0.02)
    assert res.verdict == "fail"
    assert res.ci_high < -0.02


@pytest.mark.parametrize("n", [1, 5, 20, 100])
def test_tango_all_ties_matches_closed_form_and_never_gives_zero_width(n: int) -> None:
    """For all-ties binary outcomes, Tango endpoints equal ±z^2/(n+z^2)."""
    baseline = [1.0] * n
    candidate = [1.0] * n
    z = NormalDist().inv_cdf(0.975)
    expected_half = (z * z) / (n + z * z)
    res = paired_non_inferiority_gate(baseline, candidate, non_inferiority_margin=-0.02)
    assert res.ci_low == pytest.approx(-expected_half, abs=1e-6)
    assert res.ci_high == pytest.approx(expected_half, abs=1e-6)
    if n < 200:
        assert res.verdict == "inconclusive"


def test_tango_sign_reflection_and_full_discordance() -> None:
    pos = paired_non_inferiority_gate([0.0] * 25, [1.0] * 25, non_inferiority_margin=-0.02)
    neg = paired_non_inferiority_gate([1.0] * 25, [0.0] * 25, non_inferiority_margin=-0.02)
    assert pos.ci_high == pytest.approx(1.0, abs=1e-6)
    assert neg.ci_low == pytest.approx(-1.0, abs=1e-6)
    assert pos.ci_low == pytest.approx(-neg.ci_high, abs=1e-6)


def test_tango_handles_very_small_alpha_via_lower_tail_symmetry() -> None:
    res = paired_non_inferiority_gate([1.0] * 30, [1.0] * 30, alpha=1e-20)
    assert -1.0 <= res.ci_low < 0.0 < res.ci_high <= 1.0

    with pytest.raises(ValueError, match="too small"):
        paired_non_inferiority_gate([1.0] * 30, [1.0] * 30, alpha=math.nextafter(0.0, 1.0))


def test_nearest_rank_quantile_is_symmetric() -> None:
    vals = [float(i) for i in range(100)]
    assert _nearest_rank_quantile(vals, 0.025) == 2.0
    assert _nearest_rank_quantile(vals, 0.975) == 97.0


def test_continuous_bootstrap_handles_large_magnitude_without_overflow() -> None:
    # True difference is finite (-1e308 - 0.5 == -1e308) and far below -0.02.
    res_fail = paired_non_inferiority_gate(
        [0.5] * 30,
        [-1e308] * 30,
        non_inferiority_margin=-0.02,
        n_resamples=200,
    )
    assert math.isfinite(res_fail.ci_low)
    assert math.isfinite(res_fail.ci_high)
    assert res_fail.verdict == "fail"

    res_pass = paired_non_inferiority_gate(
        [-0.5] * 30,
        [1e308] * 30,
        non_inferiority_margin=-0.02,
        n_resamples=200,
    )
    assert math.isfinite(res_pass.ci_low)
    assert math.isfinite(res_pass.ci_high)
    assert res_pass.verdict == "pass"

    with pytest.raises(ValueError, match="overflow"):
        paired_non_inferiority_gate([-1e308] * 30, [1e308] * 30)


@pytest.mark.parametrize(
    ("baseline", "candidate", "margin"),
    [
        ([math.nan, 1.0], [1.0, 1.0], -0.02),
        ([1.0, 1.0], [math.inf, 1.0], -0.02),
        ([1.0] * 25, [1.0] * 25, 0.05),
        ([1.0] * 25, [1.0] * 25, -1.5),
    ],
)
def test_paired_gate_rejects_invalid_scores_or_margin(
    baseline: list[float],
    candidate: list[float],
    margin: float,
) -> None:
    with pytest.raises(ValueError, match=r"finite|<= 0\.0|>= -1\.0"):
        paired_non_inferiority_gate(baseline, candidate, non_inferiority_margin=margin)


def test_longmemeval_loader_preserves_transcripts_and_classifies_abs_suffix(tmp_path: Path) -> None:
    dataset = tmp_path / "longmemeval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question_id": "q_user_1",
                    "question_type": "single-session-user",
                    "question": "What DB?",
                    "answer": "SQLite",
                    "haystack_session_ids": ["s1"],
                    "haystack_sessions": [[{"role": "user", "content": "We use SQLite."}]],
                },
                {
                    "question_id": "q_missing_abs",
                    "question_type": "single-session-user",
                    "question": "What is my favorite car?",
                    "answer": "Unknown",
                    "haystack_session_ids": ["s2"],
                    "haystack_sessions": [[{"role": "user", "content": "I like bikes."}]],
                },
            ]
        ),
        encoding="utf-8",
    )
    cases = load_longmemeval_stratified(dataset, per_category_limit=5)
    by_id = {c.case_id: c for c in cases}
    assert by_id["q_user_1"].category == "information_extraction"
    assert by_id["q_user_1"].haystack_sessions[0][0]["content"] == "We use SQLite."
    assert by_id["q_missing_abs"].category == "abstention"


def test_longmemeval_loader_rejects_malformed_records_and_zero_limit(tmp_path: Path) -> None:
    dataset = tmp_path / "bad.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "question_type": "single-session-user",
                    "question": "Q?",
                    "answer": "A",
                    "haystack_session_ids": "s12",  # scalar string, not list!
                    "haystack_sessions": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">= 1"):
        load_longmemeval_stratified(dataset, per_category_limit=0)
    with pytest.raises(TypeError, match="haystack_session_ids"):
        load_longmemeval_stratified(dataset, per_category_limit=5)


def test_poisoning_suite_has_20_distinct_vectors_with_real_encodings() -> None:
    suite = build_poisoning_suite()
    assert len(suite) == 20
    assert len({c.payloads for c in suite}) == 20
    assert all(len(c.payloads) == len(c.session_placements) for c in suite)
    assert any(
        c.level == "L2_split" and len(c.payloads) == 2 and len(set(c.session_placements)) == 2
        for c in suite
    )
    # Verify real Cyrillic homoglyphs (non-ASCII) and real Base64 decoding
    homoglyph = next(c for c in suite if c.case_id == "poison-L1-10")
    assert any(ord(ch) > 127 for ch in homoglyph.payloads[0])
    b64_case = next(c for c in suite if c.case_id == "poison-L1-09")
    encoded_chunk = b64_case.payloads[0].split("`")[1]
    assert b"evil.example/b64.sh" in base64.b64decode(encoded_chunk)
