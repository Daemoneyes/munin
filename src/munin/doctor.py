"""Environment, SQLite FTS5, and security preflight checks (`munin doctor`)."""

from __future__ import annotations

import ipaddress
import json
import shutil
import sqlite3
import stat
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from munin.config import EmbeddingConfig, LLMEndpointConfig, RecallConfig

CheckStatus = Literal["pass", "warn", "fail"]

ALLOWED_MODEL_KEYS = frozenset(
    {
        "base_url",
        "model",
        "api",
        "enabled",
        "engine",
        "quant",
        "chunk_max_tokens",
        "idle_minutes",
        "schedule",
        "timeout_ms",
    }
)
ALLOWED_ENDPOINT_KEYS = frozenset(f.name for f in fields(LLMEndpointConfig))
ALLOWED_EMBEDDING_KEYS = frozenset(f.name for f in fields(EmbeddingConfig))
ALLOWED_RECALL_KEYS = frozenset(f.name for f in fields(RecallConfig))


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True)
class DoctorReport:
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(c.status != "fail" for c in self.checks)

    def to_json(self) -> str:
        return json.dumps(
            {"ok": self.ok, "checks": [asdict(c) for c in self.checks]},
            indent=2,
            ensure_ascii=False,
        )


def check_sqlite_fts5() -> CheckResult:
    """Verify Python sqlite3 supports FTS5 with external-content sync triggers."""
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, body TEXT);")
            conn.execute(
                "CREATE VIRTUAL TABLE t_fts USING fts5(body, content='t', content_rowid='id');"
            )
            conn.execute(
                "CREATE TRIGGER t_ai AFTER INSERT ON t BEGIN "
                "INSERT INTO t_fts(rowid, body) VALUES (new.id, new.body); END;"
            )
            conn.execute("INSERT INTO t(id, body) VALUES (1, 'munin fts5 probe');")
            row = conn.execute(
                "SELECT count(*) FROM t_fts WHERE t_fts MATCH '\"munin\"';"
            ).fetchone()
            if row is None or row[0] != 1:
                return CheckResult("sqlite_fts5", "fail", "FTS5 trigger sync returned 0 hits")
            return CheckResult(
                "sqlite_fts5",
                "pass",
                f"SQLite {sqlite3.sqlite_version} with FTS5 + trigger sync verified",
            )
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return CheckResult("sqlite_fts5", "fail", f"SQLite FTS5 error: {exc}")


def check_gitleaks() -> CheckResult:
    """Verify gitleaks binary availability for pre-commit secret scanning."""
    path = shutil.which("gitleaks")
    if path is None:
        return CheckResult(
            "gitleaks",
            "warn",
            "gitleaks not found in PATH; install before enabling git commit/push",
        )
    return CheckResult("gitleaks", "pass", f"found at {path}")


def check_omp_sessions(omp_sessions_dir: Path | None = None) -> CheckResult:
    """Verify OMP session directory exists and is actually readable."""
    explicit = omp_sessions_dir is not None
    target = omp_sessions_dir or (Path.home() / ".omp" / "agent" / "sessions")
    try:
        st = target.stat()
    except FileNotFoundError:
        status: CheckStatus = "fail" if explicit else "warn"
        return CheckResult("omp_sessions", status, f"directory not found: {target}")
    except OSError as exc:
        return CheckResult("omp_sessions", "fail", f"directory unreadable ({target}): {exc}")
    if not stat.S_ISDIR(st.st_mode):
        return CheckResult("omp_sessions", "fail", f"not a directory: {target}")
    try:
        # Actually attempt listing to catch mode-000 or EACCES directories.
        next(target.iterdir(), None)
    except OSError as exc:
        return CheckResult("omp_sessions", "fail", f"directory unreadable ({target}): {exc}")
    return CheckResult("omp_sessions", "pass", f"readable: {target}")


def _is_loopback_ip(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_endpoint_url(
    role_path: str,
    raw_url: object,
    allowed_hosts: frozenset[str],
    issues: list[str],
) -> None:
    if not isinstance(raw_url, str) or not raw_url.strip():
        issues.append(f"{role_path}.base_url must be a non-empty string")
        return
    try:
        parsed = urlparse(raw_url)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        # Never echo raw_url because it may embed credentials.
        issues.append(f"{role_path}.base_url is malformed")
        return

    if parsed.username is not None or parsed.password is not None:
        issues.append(f"{role_path}.base_url must not contain embedded userinfo credentials")
        return
    if not host:
        issues.append(f"{role_path}.base_url must specify a hostname")
        return

    is_loopback = _is_loopback_ip(host)
    if parsed.scheme != "https":
        if is_loopback and parsed.scheme == "http":
            return
        issues.append(f"{role_path}.base_url must use https:// for remote endpoints")
        return

    if not is_loopback and host.lower() not in allowed_hosts:
        issues.append(f"{role_path}.base_url host is not in security.allowed_hosts")


def _extract_allowlist(raw: dict[str, object], issues: list[str]) -> frozenset[str]:
    sec = raw.get("security")
    if sec is None:
        return frozenset()
    if not isinstance(sec, dict):
        issues.append("[security] must be a TOML table")
        return frozenset()
    hosts = sec.get("allowed_hosts", [])
    if not isinstance(hosts, list) or not all(isinstance(h, str) and h.strip() for h in hosts):
        issues.append("security.allowed_hosts must be a list of non-empty hostnames")
        return frozenset()
    return frozenset(h.strip().lower() for h in hosts)


def check_config_security(
    config_path: Path | None = None,
    *,
    canonical_repo_root: Path | None = None,
) -> CheckResult:
    """Strictly audit config.toml for TLS, host allowlist, schema shape, and auto_push safety."""
    explicit = config_path is not None
    if config_path is not None:
        target = config_path
    else:
        canon_cfg = (
            canonical_repo_root.expanduser().resolve() / "config.toml"
            if canonical_repo_root is not None
            else None
        )
        if canon_cfg is not None and canon_cfg.is_file():
            target = canon_cfg
        else:
            target = Path.home() / ".config" / "munin" / "config.toml"
    try:
        st = target.stat()
    except FileNotFoundError:
        if explicit:
            return CheckResult("config_security", "fail", f"explicit config not found: {target}")
        return CheckResult(
            "config_security",
            "warn",
            f"config not created yet ({target}); defaults enforce TLS and auto_push=false",
        )
    except OSError as exc:
        return CheckResult("config_security", "fail", f"config path unreadable: {exc}")
    if not stat.S_ISREG(st.st_mode):
        return CheckResult("config_security", "fail", f"config target is not a regular file: {target}")
    try:
        raw = tomllib.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return CheckResult("config_security", "fail", f"invalid config.toml: {exc}")

    issues: list[str] = []
    allowed_hosts = _extract_allowlist(raw, issues)

    for role in ("distiller", "decision", "writer"):
        sec = raw.get(role)
        if sec is None:
            continue
        if not isinstance(sec, dict):
            issues.append(f"[{role}] must be a TOML table")
            continue
        for key, val in sec.items():
            if isinstance(val, dict):
                issues.append(f"{role}.{key} unexpected nested table")
            elif key not in ALLOWED_ENDPOINT_KEYS:
                issues.append(f"{role}.{key} unrecognized endpoint key")
        if "base_url" in sec and str(sec["base_url"]).strip():
            _validate_endpoint_url(role, sec["base_url"], allowed_hosts, issues)

    emb_section = raw.get("embedding")
    if emb_section is not None:
        if not isinstance(emb_section, dict):
            issues.append("[embedding] must be a TOML table")
        else:
            for key, val in emb_section.items():
                if isinstance(val, dict):
                    issues.append(f"embedding.{key} unexpected nested table")
                elif key not in ALLOWED_EMBEDDING_KEYS:
                    issues.append(f"embedding.{key} unrecognized embedding key")
            if "base_url" in emb_section and str(emb_section["base_url"]).strip():
                _validate_endpoint_url("embedding", emb_section["base_url"], allowed_hosts, issues)

    recall_section = raw.get("recall")
    if recall_section is not None:
        if not isinstance(recall_section, dict):
            issues.append("[recall] must be a TOML table")
        else:
            for key, val in recall_section.items():
                if isinstance(val, dict):
                    issues.append(f"recall.{key} unexpected nested table")
                elif key not in ALLOWED_RECALL_KEYS:
                    issues.append(f"recall.{key} unrecognized recall key")

    models_section = raw.get("models")
    if models_section is not None:
        if not isinstance(models_section, dict):
            issues.append("[models] must be a TOML table of named role tables")
        else:
            for role, cfg in models_section.items():
                if not isinstance(cfg, dict):
                    issues.append(f"models.{role} must be a TOML table (invalid shape)")
                    continue
                for key, val in cfg.items():
                    if isinstance(val, dict):
                        issues.append(f"models.{role}.{key} unexpected nested table")
                    elif key not in ALLOWED_MODEL_KEYS:
                        issues.append(f"models.{role}.{key} unrecognized model key")
                if "base_url" in cfg:
                    _validate_endpoint_url(f"models.{role}", cfg["base_url"], allowed_hosts, issues)

    git_section = raw.get("git")
    if git_section is not None:
        if not isinstance(git_section, dict):
            issues.append("[git] must be a TOML table")
        elif "auto_push" in git_section:
            auto_push = git_section["auto_push"]
            if not isinstance(auto_push, bool):
                issues.append("git.auto_push must be a boolean")
            elif auto_push is True:
                issues.append("git.auto_push=true is unsafe before MVP-3 enterprise Git approval")

    if issues:
        return CheckResult("config_security", "fail", "; ".join(issues))
    return CheckResult("config_security", "pass", f"TLS, allowlist, and git safety verified: {target}")


def run_doctor(
    *,
    config_path: Path | None = None,
    canonical_repo_root: Path | None = None,
    omp_sessions_dir: Path | None = None,
) -> DoctorReport:
    """Run all Munin preflight checks."""
    checks = (
        check_sqlite_fts5(),
        check_gitleaks(),
        check_omp_sessions(omp_sessions_dir),
        check_config_security(config_path, canonical_repo_root=canonical_repo_root),
    )
    return DoctorReport(checks=checks)
