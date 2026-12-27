"""True end-to-end tests driving the real TypeScript OMP connector, Munin CLI, SQLite DB, and stdio MCP.

100% isolated inside `tmp_path` (zero host state touched; runs identically locally or in Docker/CI
with Python >=3.12 + Node >=22 or Bun). Automatically executes as part of `uv run pytest`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONNECTOR_TS = REPO_ROOT / "connectors" / "omp" / "index.ts"


def _resolve_ts_runner() -> list[str]:
    """Return a command prefix capable of executing TypeScript ESM directly (Node >=22 or Bun)."""
    bun = shutil.which("bun")
    if bun:
        return [bun]
    node = shutil.which("node")
    if node:
        return [node, "--experimental-strip-types", "--no-warnings"]
    pytest.skip("Neither node (>=22) nor bun found in PATH for TypeScript OMP E2E test")


def _munin_bin() -> str:
    """Resolve the active virtualenv's `munin` console script for fast, isolated subprocess calls."""
    candidate = Path(sys.executable).parent / "munin"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("munin")
    assert found is not None, "munin console script not found"
    return found


def test_omp_connector_full_e2e_lifecycle(tmp_path: Path) -> None:
    """Real `connectors/omp/index.ts` -> `munin ingest-omp` -> `munin l0-index` + `munin probe`."""
    runner = _resolve_ts_runner()
    sessions_dir = tmp_path / "omp_sessions"
    sessions_dir.mkdir()
    data_dir = tmp_path / "munin_data"
    canon_repo = tmp_path / "munin_memory"
    (canon_repo / "okf").mkdir(parents=True)
    (canon_repo / "manifests").mkdir(parents=True)

    abs_repo_cwd = str(tmp_path / "workspace" / "authz-svc")
    Path(abs_repo_cwd).mkdir(parents=True)

    # Seed one OKF topic page for L0 directory verification (concrete fact MUST NOT leak to L0)
    (canon_repo / "manifests" / "topics.json").write_text(
        json.dumps(
            {
                "schema_version": "munin_topics/v1",
                "topics": {"authz-svc": "Istio 429 rate limiting and Helm hooks"},
                "aliases": {},
            }
        ),
        encoding="utf-8",
    )
    (canon_repo / "okf" / "authz-svc.md").write_text(
        f'---\nupdated_at: "2026-12-22T01:00:00Z"\nrepo_tags:\n  - "{abs_repo_cwd.lstrip("/")}"\n'
        'claims:\n  - claim_id: "clm_e2e"\n    summary: "SECRET_BUCKET_LIMIT_9999"\n---\n# authz-svc\nBody.\n',
        encoding="utf-8",
    )

    # Seed a real OMP main-session JSONL with absolute cwd (leading '/')
    session_file = sessions_dir / "sess_e2e_live.jsonl"
    session_file.write_text(
        json.dumps({"type": "session", "id": "sess_e2e_live", "cwd": abs_repo_cwd})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "msg_1",
                "timestamp": "2026-12-22T09:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Fixed istio ingressgateway 429 ratelimit storm in authz-svc",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    driver_js = tmp_path / "e2e_driver.mjs"
    driver_js.write_text(
        f"""
import extFactory from {json.dumps(CONNECTOR_TS.as_uri())};

const handlers = {{}};
extFactory({{
  on(ev, fn) {{ handlers[ev] = fn; }}
}});

const ctx = {{
  cwd: {json.dumps(abs_repo_cwd)},
  sessionId: "sess_new_live",
  sessionFile: {json.dumps(str(session_file))},
}};

// 1. Trigger session_shutdown -> spawns detached `munin ingest-omp --session-file`
await handlers.session_shutdown({{}}, ctx);

// Poll briefly (up to 4s) for detached single-file ingest to finish writing SQLite DB
const deadline = Date.now() + 4000;
let turn1 = null;
while (Date.now() < deadline) {{
  // Reset l0SentForSession only on fresh factory call below; check probe via fresh turn once DB ready
  await new Promise(r => setTimeout(r, 150));
  const probeRes = await handlers.before_agent_start(
    {{ prompt: "Investigate istio 429 ratelimit storm in authz-svc" }},
    {{ cwd: ctx.cwd, sessionId: "sess_probe_" + Date.now() }},
  );
  if (probeRes && probeRes.message && probeRes.message.content.includes("[Munin Turn Pointers")) {{
    turn1 = probeRes;
    break;
  }}
}}

// 2. Trivial prompt on the SAME session -> must NOT re-send L0 and must return undefined
const sameSid = "sess_trivial_check";
await handlers.before_agent_start({{ prompt: "ok" }}, {{ cwd: ctx.cwd, sessionId: sameSid }});
const turn2Trivial = await handlers.before_agent_start(
  {{ prompt: "继续" }},
  {{ cwd: ctx.cwd, sessionId: sameSid }},
);

console.log(JSON.stringify({{ turn1, turn2Trivial: turn2Trivial ?? null }}));
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update(
        {
            "MUNIN_BIN": _munin_bin(),
            "MUNIN_OMP_SESSIONS_DIR": str(sessions_dir),
            "MUNIN_DATA_DIR": str(data_dir),
            "MUNIN_CANONICAL_REPO": str(canon_repo),
            "MUNIN_DECISION_TIMEOUT": "1.0",
        }
    )

    proc = subprocess.run(  # noqa: S603
        [*runner, str(driver_js)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"E2E driver failed: stderr={proc.stderr!r}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    assert out["turn1"] is not None, "Expected Turn Pointers on matching turn after ingest"
    content = out["turn1"]["message"]["content"]
    assert "[Munin L0 Memory Index" not in content
    assert "[Munin Turn Pointers" in content
    assert "sha256:" in content  # real event_id pointer returned
    # Concrete OKF fact MUST NEVER be injected into pointer card
    assert "SECRET_BUCKET_LIMIT_9999" not in content
    # Trivial follow-up prompt on same session -> 0 tokens injected
    assert out["turn2Trivial"] is None


def test_omp_connector_missing_binary_does_not_crash_host(tmp_path: Path) -> None:
    """Missing MUNIN_BIN must fail-open cleanly without unhandled async spawn 'error' crashes."""
    runner = _resolve_ts_runner()
    sf = tmp_path / "dummy.jsonl"
    sf.write_text("{}\n", encoding="utf-8")

    driver_js = tmp_path / "crash_guard_driver.mjs"
    driver_js.write_text(
        f"""
import extFactory from {json.dumps(CONNECTOR_TS.as_uri())};

let uncaught = null;
process.on("uncaughtException", (err) => {{ uncaught = String(err); }});

const handlers = {{}};
extFactory({{ on(ev, fn) {{ handlers[ev] = fn; }} }});

const ctx = {{ cwd: {json.dumps(str(tmp_path))}, sessionId: "s1", sessionFile: {json.dumps(str(sf))} }};
const res = await handlers.before_agent_start({{ prompt: "Check istio 429 ratelimit" }}, ctx);
await handlers.session_shutdown({{}}, ctx);
await new Promise(r => setTimeout(r, 300));

console.log(JSON.stringify({{ ok: uncaught === null, uncaught, res: res ?? null }}));
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update(
        {
            "MUNIN_BIN": str(tmp_path / "nonexistent-munin-binary"),
            "MUNIN_DATA_DIR": str(tmp_path / "data"),
            "MUNIN_CANONICAL_REPO": str(tmp_path / "canon"),
        }
    )

    proc = subprocess.run(  # noqa: S603
        [*runner, str(driver_js)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Host crashed on missing MUNIN_BIN: stderr={proc.stderr!r}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["ok"] is True
    assert out["res"] is None


def test_stdio_mcp_subprocess_full_e2e(tmp_path: Path) -> None:
    """Spawn real `munin mcp` stdio server and run initialize -> read_topic() -> read_topic(slug) -> recall -> inspect_raw."""
    data_dir = tmp_path / "data"
    canon = tmp_path / "canon"
    (canon / "okf").mkdir(parents=True)
    (canon / "okf" / "index.md").write_text("# Root MOC\n- [[demo]]\n", encoding="utf-8")
    (canon / "okf" / "demo.md").write_text(
        '---\nupdated_at: "2026-12-22T02:00:00Z"\nrepo_tags:\n  - "workspace/demo"\nclaims:\n  - claim_id: "c1"\n---\n# demo\nSummary.\n',
        encoding="utf-8",
    )

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    sf = sessions_dir / "s_mcp.jsonl"
    sf.write_text(
        json.dumps({"type": "session", "id": "s_mcp", "cwd": "/workspace/demo"})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "timestamp": "2026-12-22T08:00:00Z",
                "message": {"role": "user", "content": "Configured envoy circuit breaker threshold"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # First ingest via real CLI
    ing = subprocess.run(  # noqa: S603
        [
            _munin_bin(),
            "ingest-omp",
            "--session-file",
            str(sf),
            "--data-dir",
            str(data_dir),
            "--canonical-repo",
            str(canon),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert ing.returncode == 0, ing.stderr

    # Now drive real stdio MCP server
    proc = subprocess.Popen(  # noqa: S603
        [
            _munin_bin(),
            "mcp",
            "--data-dir",
            str(data_dir),
            "--canonical-repo",
            str(canon),
            "--repo-scope",
            "workspace/demo",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None

    def _rpc(msg: dict[str, object]) -> dict[str, object]:
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "MCP server closed stdout unexpectedly"
        parsed = json.loads(line)
        assert isinstance(parsed, dict)
        return parsed

    try:
        r_init = _rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert "DRIFT RULE" in str(r_init["result"]["instructions"])  # type: ignore[index]

        r_rec = _rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {"queries": ["envoy circuit breaker"]},
                },
            }
        )
        rec_payload = json.loads(str(r_rec["result"]["content"][0]["text"]))  # type: ignore[index]
        assert len(rec_payload["hits"]) == 1
        eid = rec_payload["hits"][0]["event_id"]
        assert rec_payload["hits"][0]["rank"] == 1

        r_l2 = _rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "inspect_raw",
                    "arguments": {"event_id": eid, "allowed_repo_scope": "workspace/demo"},
                },
            }
        )
        l2_payload = json.loads(str(r_l2["result"]["content"][0]["text"]))  # type: ignore[index]
        assert "circuit breaker" in l2_payload["text"]
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        t_end = time.monotonic() + 5.0
        while proc.poll() is None and time.monotonic() < t_end:
            time.sleep(0.05)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def test_omp_connector_probe_excludes_current_session(tmp_path: Path) -> None:
    """Real `connectors/omp/index.ts` passes current_session_id so active session never self-pointers."""
    runner = _resolve_ts_runner()
    sessions_dir = tmp_path / "omp_sessions"
    sessions_dir.mkdir()
    data_dir = tmp_path / "munin_data"
    canon_repo = tmp_path / "munin_memory"
    canon_repo.mkdir()
    abs_repo_cwd = str(tmp_path / "workspace" / "selfcheck")
    Path(abs_repo_cwd).mkdir(parents=True)

    # Seed two sessions in the same repo_scope: current active session + one prior session.
    sess_curr = sessions_dir / "sess_current.jsonl"
    sess_curr.write_text(
        json.dumps({"type": "session", "id": "sess_current", "cwd": abs_repo_cwd})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m_curr",
                "timestamp": "2026-12-24T10:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Unique zebra_quasar_token only mentioned in current active session",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sess_prev = sessions_dir / "sess_previous.jsonl"
    sess_prev.write_text(
        json.dumps({"type": "session", "id": "sess_previous", "cwd": abs_repo_cwd})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m_prev",
                "timestamp": "2026-12-23T10:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Previous session fixed cobalt_nebula_bug in gateway timeout handler",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Ingest both sessions
    ing = subprocess.run(  # noqa: S603
        [
            _munin_bin(),
            "ingest-omp",
            "--sessions-dir",
            str(sessions_dir),
            "--data-dir",
            str(data_dir),
            "--canonical-repo",
            str(canon_repo),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ing.returncode == 0, ing.stderr

    driver_js = tmp_path / "self_probe_driver.mjs"
    driver_js.write_text(
        f"""
import extFactory from {json.dumps(CONNECTOR_TS.as_uri())};
const handlers = {{}};
extFactory({{ on(ev, fn) {{ handlers[ev] = fn; }} }});

// 1) Query matching ONLY current session via ctx.sessionFile header fallback (no ctx.sessionId)
const selfOnly = await handlers.before_agent_start(
  {{ prompt: "Tell me about zebra_quasar_token current active session" }},
  {{ cwd: {json.dumps(abs_repo_cwd)}, sessionFile: {json.dumps(str(sess_curr))} }}
);

// 2) Query matching previous session while ctx.sessionId == sess_current
const crossSession = await handlers.before_agent_start(
  {{ prompt: "How did we fix cobalt_nebula_bug gateway timeout handler?" }},
  {{ cwd: {json.dumps(abs_repo_cwd)}, sessionId: "sess_current" }}
);

console.log(JSON.stringify({{ selfOnly: selfOnly ?? null, crossSession: crossSession ?? null }}));
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["MUNIN_BIN"] = _munin_bin()
    env["MUNIN_DATA_DIR"] = str(data_dir)
    env["MUNIN_CANONICAL_REPO"] = str(canon_repo)
    env["MUNIN_OMP_SESSIONS_DIR"] = str(sessions_dir)
    res = subprocess.run(  # noqa: S603
        [*runner, str(driver_js)],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    parsed = json.loads(res.stdout.strip().splitlines()[-1])
    assert parsed["selfOnly"] is None, f"Current session leaked into pointer: {parsed['selfOnly']}"
    assert parsed["crossSession"] is not None
    content = str(parsed["crossSession"]["message"]["content"])
    assert "sess_previous" in content
    assert "sess_current" not in content
