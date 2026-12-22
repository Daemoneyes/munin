"""Unit tests for `munin doctor` environment and security preflight."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from munin.cli import main
from munin.doctor import (
    check_config_security,
    check_omp_sessions,
    check_sqlite_fts5,
    run_doctor,
)


def test_sqlite_fts5_check_passes() -> None:
    result = check_sqlite_fts5()
    assert result.status == "pass"
    assert "FTS5" in result.detail


@pytest.mark.parametrize(
    ("toml_text", "expected_fragment"),
    [
        ('[models.decision]\nbase_url = "http://decision-lab.example.net"\n', "https://"),
        ('[models]\nbase_url = "http://decision-lab.example.net"\n', "invalid shape"),
        ('[[models]]\nbase_url = "http://decision-lab.example.net"\n', "TOML table"),
        ('[models.a.b]\nbase_url = "http://decision-lab.example.net"\n', "nested table"),
        ("[models.decision]\nbase_url = 123\n", "non-empty string"),
        ('[models.decision]\nbase_url = "https:///v1"\n', "hostname"),
        ('[models.decision]\nbase_url = "https://user:secret@decision.example"\n', "userinfo"),
        (
            '[models.decision]\nbase_url = "https://unapproved.example/v1"\n',
            "allowed_hosts",
        ),
        (
            '[models.decision]\nbase_url = "http://localhost.evil.example/v1"\n',
            "https://",
        ),
        (
            '[security]\nallowed_hosts = ["decision.example"]\n'
            '[models.decision]\nbase_url = "https://decision.example/v1"\n'
            "[git]\nauto_push = true\n",
            "auto_push",
        ),
        ('[git]\nauto_push = "true"\n', "boolean"),
        ("[git]\nauto_push = 1\n", "boolean"),
    ],
)
def test_config_security_rejects_unsafe_or_malformed_shapes(
    tmp_path: Path,
    toml_text: str,
    expected_fragment: str,
) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml_text, encoding="utf-8")
    result = check_config_security(cfg)
    assert result.status == "fail"
    assert expected_fragment in result.detail
    assert "secret@" not in result.detail


def test_config_security_handles_non_utf8_and_bad_url_without_crashing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")
    assert check_config_security(bad_utf8).status == "fail"

    bad_url = tmp_path / "bad_url.toml"
    bad_url.write_text('[models.decision]\nbase_url = "https://[bad:secret"\n', encoding="utf-8")
    res = check_config_security(bad_url)
    assert res.status == "fail"
    assert "malformed" in res.detail
    assert "secret" not in res.detail

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    code = main(["doctor", "--config", str(bad_url), "--omp-sessions", str(sessions), "--json"])
    assert code == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is False


def test_config_security_fails_on_missing_explicit_config(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"
    assert check_config_security(missing).status == "fail"


def test_doctor_cli_json_rejects_non_regular_config_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_dir = tmp_path / "config.toml"
    cfg_dir.mkdir()
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    code = main(["doctor", "--config", str(cfg_dir), "--omp-sessions", str(sessions), "--json"])
    assert code == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is False
    assert any(
        c["name"] == "config_security" and c["status"] == "fail" and "regular file" in c["detail"]
        for c in parsed["checks"]
    )


def test_config_security_accepts_allowlisted_https_and_literal_loopback(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[security]\nallowed_hosts = ["decision.example"]\n'
        '[models.decision]\nbase_url = "https://decision.example/v1"\n'
        '[models.local]\nbase_url = "http://127.0.0.1:47861"\n'
        "[git]\nauto_push = false\n",
        encoding="utf-8",
    )
    result = check_config_security(cfg)
    assert result.status == "pass"


def test_omp_sessions_fails_on_unreadable_directory(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("permission test skipped as root")
    unreadable = tmp_path / "no_read"
    unreadable.mkdir()
    unreadable.chmod(0o000)
    try:
        result = check_omp_sessions(unreadable)
        assert result.status == "fail"
    finally:
        unreadable.chmod(0o700)


def test_cli_doctor_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[security]\nallowed_hosts = ["decision.example"]\n'
        '[models.decision]\nbase_url = "https://decision.example/v1"\n'
        "[git]\nauto_push = false\n",
        encoding="utf-8",
    )
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    report = run_doctor(config_path=cfg, omp_sessions_dir=sessions)
    assert report.ok is True
    exit_code = main(["doctor", "--config", str(cfg), "--omp-sessions", str(sessions), "--json"])
    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["ok"] is True
