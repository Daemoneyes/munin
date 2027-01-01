# Munin

[English](./README.md) | [简体中文](./README.zh-CN.md)

> **Munin** (*Norse: Muninn, Odin's raven of Memory — gathers across coding sessions by day, consolidates by night.*)
>
> A **raw-first, local SQLite FTS5 + Git-backed Obsidian OKF v0.3 memory system** for AI Coding Agents. Zero vector databases, zero always-on daemons, zero cloud lock-in.

---

## 1. Origin & Design Philosophy

Most modern agentic coding harnesses (OMP, Claude Code, Codex, OpenCode, Cursor, etc.) already persist structured **JSONL session transcripts** locally. Yet many existing agent memory frameworks try to bolt on heavy infrastructure—Postgres + `pgvector`, graph databases, opaque cloud stores, and always-on embedding workers—while still struggling with memory poisoning, silent overwrites, and unreadable black-box state.

Munin starts from **five contrasting engineering principles**:

1. **Raw-First, Rebuildable Local Index**: Immutable, pre-redacted JSONL session logs and plain-text Markdown in a Git repository are the **only** source of truth. The local SQLite3 FTS5 database is a derived cache that can be deleted and deterministically rebuilt from Git at any time.
2. **The Bitter Lesson for Agent Memory (Deferring Compression to Query Time)**: As demonstrated in Arjun Kumar's [*The bitter lesson for agent memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) (Dec 2026) and *ReFind* (`arXiv:2608.12888`), letting an agent run closed-loop SQLite FTS5 search over its own immutable event log beats or matches specialized vector/graph memory stores (at 1/10th–1/20th the cost) and scales directly with model intelligence. Munin treats OKF v0.3 Wiki pages as **derived views / materialized caches ("information scent")** over the immutable raw event log—boosting fast/mid-tier models and cutting search hops while strong models can always drill down to exact raw turns via `inspect_raw`.
3. **Immutable Authority Lattice (`origin` + `trust`)**: Coding agents routinely read untrusted external content (GitHub issues, PR comments, web pages, third-party READMEs) alongside direct user decisions and their own recalled output. Munin assigns immutable `origin` and `trust` (`high > medium > low > none`) at ingest time:
   - `none` (`munin_echo`): dropped everywhere to prevent *Memory Echo* feedback loops (`arXiv:2610.17763`).
   - `low` (`external_untrusted`): quarantined from active OKF memory—can never trigger `SUPERSEDE` or `PROCEDURE`.
   - `medium` (`assistant`, `tool_local`): can never override `user_direct` (`high`) decisions; `tool_local` stays in Layer 1 raw evidence by default so raw terminal noise (`ls`, `ps`, stack traces) never pollutes long-term memory.
4. **Topic-First, xMemory-Style Adaptive Obsidian Wiki (OKF v0.3)**: Session `cwd` is often misleading (developers discuss multiple tools/projects inside one terminal). Munin clusters memory by coarse canonical **topics** maintained automatically in `manifests/topics.json` (`repo` becomes an optional `repo_tags` filter). Small topics live as clean single files (`okf/tern.md`); once a topic grows to `>= 30` active claims, sleep consolidation automatically triggers a two-level `SPLIT` (`okf/<topic>/index.md` + `okf/<topic>/<subtopic>.md`) with Obsidian `[[wikilinks]]`, `tags:`, and a root `okf/index.md` Map of Content.
5. **AI-Top / Human-Bottom Split + Progressive MCP (`L0 → L1 → L2`)**: Every OKF v0.3 Markdown file puts machine provenance (`claims:` with `claim_id`, `source_event_id`, verbatim `evidence_quote`, `precondition`, `superseded_by`) in YAML frontmatter for AI indexing and raw-log tracing, and clean human-authored prose/runbooks below for Obsidian browsing. The stdio MCP server exposes **strictly 3 read-only** progressive tools: `read_topic` (L0 index when omitted; compact 1-line-per-claim AI reference when given a slug) → `recall` (L1) → `inspect_raw` (L2).

---

## 2. Architecture

```mermaid
flowchart TB
  subgraph SLEEP["Nightly Incremental Sleep (`munin sleep`, e.g. 23:00 via launchd/cron)"]
    direction TB
    S0["Session JSONL Logs"] -->|"Ingest Adapter + pre_redact + origin/trust"| S1["Layer 1: raw/ (Git) + SQLite FTS5"]
    S1 -->|"Phase 1 [distiller]: 4-worker parallel English distillation\n+ relative→ISO date + 100% verbatim quote gate"| S2["inbox/*.jsonl (incremental cursor)"]
    S2 -->|"Phase 2 [decision]: System-1 probability classifier\nTopic alias MERGE_TOPIC + 6-op (SKIP|MERGE|SUPERSEDE|APPEND)"| S3["manifests/topics.json + 6-op ledger"]
    S3 -->|"Phase 2 [writer]: MERGE synthesis + Obsidian Wiki body\n(skipped for untouched topics via claims_fingerprint)"| S4["okf/ (Obsidian OKF v0.3) + layer='okf' FTS5 + claim_sources"]
  end

  subgraph MCP["Agent Runtime · Strictly Read-Only Progressive MCP"]
    direction TB
    Q["Coding Agent"] -->|"L0: read_topic()"| L0["okf/index.md (Root MOC)"]
    Q -->|"L1: recall(queries, time_from/to)"| R1["SQLite FTS5 (okf ∪ raw_turn)\nBM25 + coverage + centered snippet\n+ supersede collapse + git stale warning"]
    L0 -->|"L1: read_topic(topic)"| L1["okf/<topic>.md (YAML index + Human Wiki)"]
    L1 -->|"L2: inspect_raw(event_id)"| L2["Exact raw turn + surrounding context"]
    R1 -->|"L2: inspect_raw(event_id)"| L2
  end

  S4 -.-> L0
  S4 -.-> R1
  S1 -.-> L2
```

---

## 3. Literature & Research References

Munin's architecture and verifier gates are directly informed by the following research:

| Topic | Paper / Reference | Concrete Design Takeaway in Munin |
|---|---|---|
| **Bitter Lesson & Raw-Log Agentic Search** | [*The bitter lesson for agent memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) (Arjun Kumar / Hatchery, Dec 2026); [*MemoryTax: The Bitter Lesson of Agent Memory*](https://arxiv.org/abs/2610.29823) (Zedong Peng, Oct 2026) | Core motivation for Munin's raw-first immutable event log + SQLite FTS5 closed-loop retrieval: *"a stronger reader does not recover what a weaker writer left out."* OKF Wiki serves only as a derived cache / information scent over raw logs, never replacing `inspect_raw`. |
| **Hierarchical Memory & Top-Down Retrieval** | *xMemory: Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation* (Hu et al., NeurIPS 2026, `arXiv:2602.02007`) | Directly inspired Munin's four-level hierarchy (raw messages → session episodes → atomic semantic claims → canonical topic pages/hubs), adaptive two-level `SPLIT` at `>=30` claims to control redundancy, and top-down progressive MCP retrieval (`read_topic()` L0 → `read_topic(slug)` compact AI ref L1 → `inspect_raw` L2). |
| **Iterative Agent Search** | *ReFind* (`arXiv:2608.12888`, Table 4) | Multi-query iterative lexical search with session deduplication beats single-shot retrieval; `recall` supports multi-query, time bounds, seen-session exclusion, and pagination. |
| **Memory Echo Loops** | *Memory Echo* (`arXiv:2610.17763`) | Recalled memory echoed back into transcripts causes self-reinforcing hallucination loops; `munin_echo` (`trust="none"`) is dropped at ingest, FTS5, extraction, and consolidation. |
| **Consolidation Risk & Gaming** | `arXiv:2605.12978`; `arXiv:2609.33013` | Naive append-only/LLM consolidation can degrade accuracy vs. raw trajectories, and "never promote" games governance metrics; Munin tracks `ignore_rate_alert` (>85%) and verifies sleep consolidation against paired non-inferiority gates. |
| **Coding-Task Negative Transfer** | *VibeMemBench* (`arXiv:2609.23570`); *REM* (`arXiv:2610.27377`) | Unbounded memory injection hurts strong coding models via form degradation; Munin enforces strict `max_tokens` caps, keyword-centered snippet windows, and Git `touched_files` stale-code warnings. |
| **Domain & Model Sensitivity** | *MemDelta* (`arXiv:2606.29914`) | Literature scores do not guarantee local transfer; Munin ships verifier-first contract suites (`tests/verifiers/`) and Tango/Bootstrap paired statistical gates (`src/munin/eval/stats.py`). |
| **Long-Term Memory Benchmarks** | *LongMemEval* (ICLR 2025, `xiaowu0162/LongMemEval`); *Hindsight* (ACL 2026, `2026.acl-demo.27`) | Stratified 5-category benchmark harness (`information_extraction`, `multi_session`, `temporal_reasoning`, `knowledge_update`, `abstention`) + relative-to-absolute ISO date normalization in Phase 1 distillation. |
| **Prompt Injection & Poisoning** | Agent Memory Poisoning (*MINJA*) & Data/Control Separation (*CaMeL*) | 4-tier trust lattice, deterministic `pre_redact` + `verify_fragment_quote`, cascade `tombstones.jsonl` revocation, and a 20-case L1–L4 adversarial poisoning regression gate (`munin eval-poisoning`). |

---

## 4. Configuration Philosophy

Munin separates **immutable safety invariants** (enforced in core Python, never relaxable) from **swappable model & policy configuration**:

### 4.1 Three-Role Model Split (`config.toml`)
Copy `config.toml.example` to `<canonical_repo>/config.toml` or `~/.config/munin/config.toml`. Never store plaintext API keys—reference `api_key_file` or `api_key_env`.

1. **`[distiller]` (Phase 1 Extraction)**: Fast, strong instruction-following model (e.g., `claude-haiku-5.5`, `gpt-4.1`, or local vLLM open-weights via OpenAI-compatible `/v1/chat/completions`). Reads redacted `user_direct` + `assistant` transcripts in parallel chunks (`max_chunk_chars = 64000`), outputs concise **English** atomic claims + **byte-for-byte original-language** `evidence_quote`.
2. **`[decision]` (Phase 2 Classifier — "Smart If/Else")**: Dedicated lightweight classifier (`api = "systemone"` zero-text-generation typed probability endpoint OR any fast OpenAI-compatible `/v1/chat/completions` model). Outputs **only** discrete labels (`SKIP | MERGE | SUPERSEDE | APPEND` and `MERGE_TOPIC | KEEP_SEPARATE`)—never writes prose.
3. **`[writer]` (Phase 2 Synthesis)**: Invoked **only** when `[decision]` returns `MERGE` and to render the human-readable Obsidian Wiki body of changed topics (untouched topics are skipped via `claims_fingerprint`). Falls back to `[distiller]` if omitted.

### 4.2 Harness-Agnostic Extraction Policy (`munin.policy.json`)
Place an optional `munin.policy.json` in your canonical memory repo to customize signal-to-noise without touching code:
```json
{
  "extractable_origins": ["user_direct", "assistant"],
  "drop_pure_questions": true,
  "noise_patterns": [],
  "topic_decisions": [
    {
      "name": "ignore_ephemeral_debug",
      "pattern": "temporary-debug-marker",
      "action": "IGNORE"
    }
  ]
}
```

### 4.3 Self-Maintained Topic Registry (`manifests/topics.json`)
Munin automatically maintains canonical coarse topic slugs and sleep-time aliases in `manifests/topics.json`. Because it is plain JSON in Git, you can rename or alias any topic by hand at any time.

---

## 5. Quickstart

```bash
# 1. Install (Python >= 3.12, uv)
uv sync --all-groups

# 2. Initialize a private Git repo for your personal memory
mkdir -p ~/munin-memory && git -C ~/munin-memory init
cp config.toml.example ~/munin-memory/config.toml
# Edit ~/munin-memory/config.toml with your local/proxy endpoints

# 3. Run one-shot incremental sleep (ingest -> distill -> consolidate -> promote okf/)
uv run munin sleep \
  --sessions-dir ~/.omp/agent/sessions \
  --canonical-repo ~/munin-memory \
  --data-dir ~/.local/share/munin

# 4. Open ~/munin-memory/okf in Obsidian to browse your knowledge graph!

# 5. Mount read-only MCP server in your coding agent (e.g. ~/.omp/agent/mcp.json)
```

```json
{
  "mcpServers": {
    "munin": {
      "command": "uv",
      "args": [
        "--directory", "/path/to/munin",
        "run", "munin", "mcp",
        "--data-dir", "~/.local/share/munin",
        "--canonical-repo", "~/munin-memory"
      ]
    }
  }
}
```

---

## 6. OMP Connector Setup & Configuration Linkage

Munin integrates with **OMP** through **two thin, complementary layers** (and shares the exact same `munin mcp` / `munin l0-index` / `munin probe` core with other IDEs such as OpenCode, VS Code / Copilot, and Claude Code):

1. **Read-Only MCP (`~/.omp/agent/mcp.json`)** — exposes strictly **2 lossless evidence tools**: `recall` (ranked hits + `session_leads` + time-range browse, default `8000` tokens / `8000`-char snippets configurable via `[recall]`) and `inspect_raw` (verbatim surrounding turns). Nightly `okf/*.md` pages remain clean human-readable Obsidian notes without seducing agents into stopping early on lossy summaries.
2. **Thin OMP Extension (`~/.omp/agent/extensions/munin-connector/index.ts`)** — strictly raw-first, zero concrete fact or Turn-1 wiki injection:
   - **Every user turn (`before_agent_start`)**: pipes `{prompt, repo_scope}` via `stdin` (never `argv`) to `munin probe`, which runs local FTS5 (and optional `[embedding]`) pre-filtering + your `[decision]` classifier (`config.toml`, default timeout `1.5s`) and injects `<=120`-token **navigation pointers** (`event_id` / date) **only** when approved.
   - **Turn end / shutdown (`agent_end`, `session_shutdown`)**: asynchronously runs single-file `munin ingest-omp --session-file <path>` (zero LLM, `flock`-serialized) so same-day sessions become searchable within seconds.

### How the Config Files Connect

| File | Role | Key Shared Paths / Settings |
|---|---|---|
| `<canonical_repo>/config.toml` | Model endpoints (`[distiller]`, `[decision]`, `[writer]`, retries) | `[decision]` is reused both by nightly `munin sleep` and online `munin probe` |
| `<canonical_repo>/purpose.md` *(optional)* | Layer-0 memory Focus / Ignore / Topic routing rules | Injected into Phase 1 `[distiller]` only when present (0 change when absent) |
| `~/.omp/agent/mcp.json` | Mounts read-only `munin mcp` | `--data-dir` and `--canonical-repo` MUST point to the same directories as the extension |
| `~/.omp/agent/extensions/munin-connector/index.ts` | Auto-discovered OMP runtime connector | Copy from `connectors/omp/index.ts` (**do NOT** also add it to `~/.omp/agent/config.yml` or hooks will fire twice) |
| Optional `launchd` / `cron` (`23:00`) | Nightly `munin sleep` | Runs full OKF consolidation & Wiki update using the same `--data-dir` & `--canonical-repo` (check vault hygiene anytime with `munin lint --canonical-repo <repo> --strict`) |

### Install the OMP Connector

```bash
mkdir -p ~/.omp/agent/extensions/munin-connector
cp connectors/omp/index.ts ~/.omp/agent/extensions/munin-connector/index.ts
```

Optional environment overrides (defaults work out of the box when using `~/.local/share/munin` and `~/munin-memory`):
- `MUNIN_REPO_DIR`: path to your local `munin` checkout (or set `MUNIN_BIN` if installed globally).
- `MUNIN_DATA_DIR`: SQLite state directory (default: `~/.local/share/munin`).
- `MUNIN_CANONICAL_REPO`: Git memory repository containing `okf/` and `config.toml` (default: `~/munin-memory`).
- `MUNIN_DECISION_TIMEOUT`: online `[decision]` gatekeeper timeout in seconds (default: `1.5`).

---

## 7. Optional Local Semantic Embeddings (`[embedding]` — OFF by default)

Munin works out of the box with pure local SQLite FTS5 (`[embedding]` is **disabled by default**). When enabled, `recall` automatically fuses **FTS5 (with Exact-Lane symbol preservation)** + **`events_vec`** + **`sessions_vec`** via weighted RRF inside the same single-file `munin.db` — and fails open to pure FTS5 within `<1.5s` if your local embedding server is offline.

Install the optional `numpy` vector accelerator for sub-10ms scans:

```bash
uv pip install -e ".[vec]"
```

### macOS (Apple Silicon — Native MLX, Recommended)

Serve **EmbeddingGemma 2** (`8,192`-token window, BF16 `1.52 GB` full fidelity) natively on Apple Silicon via **Rapid-MLX** (OpenAI-compatible `/v1/embeddings`):

```bash
# Option A: Rapid-MLX (native Apple Silicon MLX, one-liner via uvx)
uvx --python 3.12 rapid-mlx serve \
  --embedding-model embeddinggemma-2-bf16 \
  --host 127.0.0.1 --port 11435

# Option B: Ollama on macOS
ollama pull embeddinggemma-2
```

> **Tip — Keep Rapid-MLX running across reboots & IDE restarts (`launchd`)**: Do **not** rely on an IDE/terminal background shell to host `:11435` (it dies when the host restarts). Save `~/Library/LaunchAgents/local.munin.embed.plist` and register it once with `launchctl`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.munin.embed</string>
  <key>ProgramArguments</key>
  <array>
    <string>/opt/homebrew/bin/uvx</string>
    <string>--python</string><string>3.12</string>
    <string>rapid-mlx</string><string>serve</string>
    <string>--embedding-model</string><string>embeddinggemma-2-bf16</string>
    <string>--host</string><string>127.0.0.1</string>
    <string>--port</string><string>11435</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>/Users/YOU/.local/share/munin/embed.out.log</string>
  <key>StandardErrorPath</key><string>/Users/YOU/.local/share/munin/embed.err.log</string>
</dict>
</plist>
```

```bash
# Register and start (replace /Users/YOU above with your home directory)
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/local.munin.embed.plist
launchctl kickstart -k "gui/$(id -u)/local.munin.embed"
```

Add `[embedding]` to `<canonical_repo>/config.toml` (or `~/.config/munin/config.toml`):

```toml
[embedding]
enabled = true
base_url = "http://127.0.0.1:11435/v1"       # or http://127.0.0.1:11434/v1 for Ollama
model = "mlx-community/embeddinggemma-2-bf16" # or "embeddinggemma-2" for Ollama
dimensions = 512                              # MRL truncation + L2 re-normalization
query_prefix = "task: search result | query: "
doc_prefix = "title: none | text: "
query_timeout_seconds = 1.5
batch_size = 32
min_similarity = 0.71                         # calibrated for EmbeddingGemma 2 (512d); tune per model
```

### Windows / Linux (CPU-Only or GPU — Ollama / `llama.cpp`)

Runs comfortably on CPU-only workstations (e.g., 12th-gen Intel i7, 32 GB RAM, no discrete GPU):

```powershell
# Option A: Ollama (Windows PowerShell / Linux)
ollama pull embeddinggemma-2
# Ollama exposes http://127.0.0.1:11434/v1/embeddings automatically

# Option B: llama.cpp server (Q8_0 GGUF recommended on CPU-only x86_64)
llama-server -m embeddinggemma-2-q8_0.gguf --embeddings --host 127.0.0.1 --port 11435 -t 8
```

```toml
[embedding]
enabled = true
base_url = "http://127.0.0.1:11434/v1"   # Ollama default (or :11435/v1 for llama-server)
model = "embeddinggemma-2"
dimensions = 512
query_prefix = "task: search result | query: "
doc_prefix = "title: none | text: "
query_timeout_seconds = 1.5
batch_size = 16                          # smaller batch size keeps CPU RAM flat
```

### Backfill Historical Vectors (Resumable & Bounded)

```bash
# One-time backfill (newest-first, commits per batch; safe to Ctrl+C and resume)
uv run munin index-vec --data-dir ~/.local/share/munin --canonical-repo ~/munin-memory --max-seconds 300
```

Once enabled, nightly `munin sleep` automatically runs incremental `index-vec` after Phase 2 consolidation.

---

### Verification & Public Benchmarks

See **[BENCHMARKS.md](./BENCHMARKS.md)** for full-scale third-party public benchmark results (full **LongMemEval-S** 500/500, full **LoCoMo** 10 dialogues / 1,540+446 QA, and full **Continual Learning Bench** `schema_drift` 40/40 × 3 arms).

```bash
uv run ruff check src tests
uv run mypy
uv run pytest -v
uv run munin eval-poisoning
```

---

## License

[MIT](./LICENSE)
