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


def test_p0_doctor_validates_current_config_sections_and_xdg_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    xdg_cfg = tmp_path / ".config" / "munin" / "config.toml"
    xdg_cfg.parent.mkdir(parents=True)
    xdg_cfg.write_text(
        """
[distiller]
enabled = true
api = "openai-completions"
base_url = "http://127.0.0.1:4001/v1"
model = "test-model"

[embedding]
enabled = true
base_url = "http://127.0.0.1:4002/v1"
model = "embed-model"
dimensions = 512
min_similarity = 0.71

[recall]
default_max_tokens = 8000
max_snippet_chars = 8000
""",
        encoding="utf-8",
    )
    res = check_config_security()
    assert res.status == "pass", res.detail
    assert str(xdg_cfg) in res.detail

    # Unrecognized key in [embedding] must fail
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('[embedding]\nunknown_key = true\n', encoding="utf-8")
    bad_res = check_config_security(bad_cfg)
    assert bad_res.status == "fail"
    assert "unrecognized embedding key" in bad_res.detail


def test_p0_default_data_dir_and_stats_db_path_and_legacy_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from munin.cli import main
    from munin.contracts import RawEvent, compute_event_id
    from munin.store import SqliteMuninRuntime, resolve_data_dir

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MUNIN_DATA_DIR", raising=False)
    assert resolve_data_dir() == (tmp_path / ".local" / "share" / "munin").resolve()

    # Empty legacy ~/.munin/munin.db must NOT emit migration notice
    empty_legacy = SqliteMuninRuntime(tmp_path / ".munin")
    empty_legacy.close()
    assert main(["stats", "--json"]) == 0
    out_empty = capsys.readouterr()
    parsed = json.loads(out_empty.out)
    assert parsed["db_path"] == str((tmp_path / ".local" / "share" / "munin" / "munin.db").resolve())
    assert "legacy DB" not in out_empty.err

    # Non-empty legacy ~/.munin/munin.db MUST emit migration notice on stderr while keeping JSON pure
    populated = SqliteMuninRuntime(tmp_path / ".munin")
    try:
        populated.ingest_event(
            RawEvent(
                event_id=compute_event_id("t", "s1", "1"),
                session_id="s1",
                user_turn_id="u1",
                seq_no=1,
                machine_id="m1",
                repo_scope="workspace/demo",
                origin="user_direct",
                trust="high",
                event_ts="2026-12-24T00:00:00Z",
                observed_at="2026-12-24T00:00:00Z",
                role="user",
                text="legacy event",
                raw_ref="t://1",
            )
        )
    finally:
        populated.close()

    assert main(["stats", "--json"]) == 0
    out_pop = capsys.readouterr()
    parsed_pop = json.loads(out_pop.out)
    assert parsed_pop["db_path"] == str((tmp_path / ".local" / "share" / "munin" / "munin.db").resolve())
    assert "legacy DB" in out_pop.err
