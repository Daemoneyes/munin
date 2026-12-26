# AGENTS.md — Munin Engineering & Verification Contract

This file defines the mandatory verification gates and architectural invariants for any Coding Agent (OMP, Claude Code, Codex, OpenCode) working on `munin`.

## 1. Mandatory Verification Gate (Run After Every Code or Connector Change)

Every change to `src/munin/` or `connectors/` MUST pass ALL four checks before committing or pushing:

```bash
uv run ruff check src tests
uv run mypy
uv run pytest -q
uv run munin eval-poisoning
```

- **`tests/test_omp_e2e.py` is part of `uv run pytest` and MUST stay green.** It executes the real TypeScript OMP connector (`connectors/omp/index.ts`) via Node >=22 (or Bun) against isolated temporary SQLite/OKF repos and a live `munin mcp` stdio subprocess (zero host state touched; runs identically locally or inside Docker/CI).
- Whenever OMP upgrades or hook/CLI contracts change, run `uv run pytest tests/test_omp_e2e.py -v` immediately to catch boundary regressions (scope normalization, missing-binary crash safety, stdin JSON protocol, stdio MCP framing).

## 2. Hard Architectural Invariants (Never Violate)

1. **Pointer-Only Online Injection**: `munin l0-index` and `munin probe` MUST emit ONLY navigation pointers (topic slugs, dates, matched terms, `event_id`). NEVER inject concrete facts, code snippets, or schema conclusions into `before_agent_start`.
2. **Canonical `repo_scope`**: Always normalize `repo_scope` without leading or trailing `/` (`Users/.../repo`) across `ingest_omp.py`, `probe.py`, `mcp_server.py`, and `connectors/omp/index.ts`.
3. **No Secrets in `argv`**: Online queries/prompts (`munin recall`, `munin probe`) MUST be passed strictly over `stdin` JSON, never CLI flags.
4. **No Double Registration in OMP**: `connectors/omp/index.ts` is installed via `~/.omp/agent/extensions/munin-connector/index.ts` auto-discovery ONLY — never also listed in `~/.omp/agent/config.yml`.
5. **Fail-Open Host Safety**: Detached `spawn()` calls in IDE connectors MUST attach an `error` event listener so missing binaries never emit unhandled errors into the host agent.
6. **Non-Destructive Ingest & Revocation**: Malformed/truncated JSONL lines MUST fail the session ingest without deleting previously indexed events; `forget_source` tombstones MUST be respected across `recall`, `inspect_raw`, `read_topic`, and `rebuild_from_repo`.

## 3. Benchmark Evaluation Discipline (Multi-Turn Agent Session Mandatory)

- **NEVER evaluate Munin with 1-shot single-`recall` pass-through scripts as headline product benchmarks.** Single-pass scripts cannot perform query reformulation, alias expansion, `session_leads` → `session_id`/time-range drill-down, multi-hop follow-ups, or `inspect_raw` verification — running them as end-to-end benchmarks wastes tokens and misrepresents real performance.
- **Every end-to-end benchmark MUST run an authentic multi-turn agent session (allowing 0 memory calls on demand)** driving Munin's real 2-tool MCP interface (`recall`, `inspect_raw`) via native tool calling (e.g., cheap/fast agent model like `mai-code-2-flash` or production host model).
- Single-pass retriever scripts are ONLY permitted for isolated low-level A/B ablation (e.g., pure FTS5 vs. FTS5 + embedding threshold calibration) and MUST be explicitly labeled as retriever-only ablations, never agent end-to-end scores.
- **Benchmark-First Push Gate (Paired Full-Set Mandatory)**: Any change to retrieval ranking, thresholds, MCP tool surfaces, prompt instructions, or memory consolidation MUST be validated by a **paired full-set (or full stratified) multi-turn benchmark** against the prior baseline BEFORE merging/pushing. NEVER cherry-pick only previously-failed cases to claim net gains; ALWAYS report paired wins/losses (`+W/-L`), the **actual paired confidence interval** (e.g. Tango paired score CI from `munin.eval.stats`), and explicit **timeout / budget-exhaustion accounting** across both positive and abstention categories.
