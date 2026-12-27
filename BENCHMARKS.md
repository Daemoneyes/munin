# Munin Public Benchmarks Report

This report records third-party open-source benchmarks run locally against Munin in isolated temporary directories. **Protocol, sample size, model, token budget, and confounders differ across sections and are explicitly labeled on each table** — do not compare scores across different protocols or host models directly:

1. **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned`) — full **500 / 500** 1-pass baseline + **100-question** (`20`/category) & **50-question** (`10`/category) stratified dev/ablation slices
2. **LoCoMo** (`snap-research/locomo`) — **10 / 10 conversations** (`1,986` QA pairs total; `1,983` completed in multi-turn MCP run)
3. **Continual Learning Bench** (`pgasawa/continual-learning-bench` · `database_exploration / schema_drift`) — **40 / 40** single-seed stateful SQL episodes × 3 arms
4. **VibeMemBench** (Python SWE-rebench subset) — **10-task** custom injection-adapter pilot (**inconclusive**, not a production-protocol certification)

---

## 1. Full LongMemEval-S (500 / 500 Questions)

Dataset: `longmemeval_s_cleaned.json` (all 500 questions, real `haystack_dates` and official `question_date`).
- **`rg` lex vs. `Munin` lex**: Both constrained to a **1,800-token** recall budget, evaluated with token-bounded literal substring matching (not semantic evidence recall; lexical `abstention` 100% reflects substring absence, not refusal).
- **`Munin` 1-Pass Official-Protocol QA**: Single `munin recall` (≤2,800 tok) + `inspect_raw` on top-1 hit (≤1,200 tok) + `claude-haiku-5.5` Reader & category-aware Official Judge (including `question_date` and preference rubrics, zero vector DB, zero write-time LLM).

| Category | n | `rg` Lexical | **`Munin` Lexical (FTS5)** | Delta (`Munin − rg`) | **`Munin` 1-Pass Official QA (`haiku-5.5`)** |
|---|---:|---:|---:|---:|---:|
| `abstention` | 30 | 100.0% | **100.0%** | `0.0%` | **60.0%** |
| `information_extraction` | 150 | 48.0% | **50.0%** | **`+2.0%`** | **70.7%** |
| `knowledge_update` | 72 | 68.1% | **73.6%** | **`+5.5%`** | **81.9%** |
| `multi_session` | 121 | 30.6% | **33.9%** | **`+3.3%`** | **45.5%** |
| `temporal_reasoning` | 127 | 18.1% | **22.8%** | **`+4.7%`** | **56.7%** |
| **OVERALL (Full Set)** | **500** | **42.2%** | **45.6%** | **`+3.4%` (+17 items)** | **62.0%** |

### Retrieval vs. Reader Attribution (100-Question Stratified 4-Arm Control, `claude-haiku-5.5`)

To separate retrieval loss from reader loss under the exact same official protocol and model (`20` questions per category):

| Arm (`n = 100`, `claude-haiku-5.5`) | Avg Tool Calls | `abstention` | `info_extract` | `know_update` | `multi_sess` | `temporal` | **Overall** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Munin` 1-Pass (`recall` + top-1 `inspect_raw`)** | **2.00** | 60.0% | **70.0%** | 50.0% | **50.0%** | **65.0%** | **59.0%** |
| `rg` Multi-Turn (`≤5` turns) | 3.28 | 80.0% | 55.0% | **65.0%** | 25.0% | 40.0% | 53.0% |
| `Munin` Multi-Turn (`≤5` turns) | 3.26 | **85.0%** | **70.0%** | 45.0% | 30.0% | 20.0% | 50.0% |
| **`Oracle` Gold Sessions (reference)** | — | 55.0% | 90.0% | 90.0% | 60.0% | 75.0% | **74.0%** |

- **Takeaway**: On the exact same 100-question stratified slice, zero-vector `Munin` 1-Pass (`59.0%`, 2 calls: `recall` + `inspect_raw`) is 15 percentage points below the `Oracle` gold-session reference (`74.0%`) and ahead of `rg` multi-turn (`53.0%`, 3.28 calls). Full-set 500/500 QA is **`62.0%`**.

### Authentic Multi-Turn MCP Agent Evaluation (`EmbeddingGemma 2 BF16` 512d + `session_summaries`, `n = 50` Stratified)

Following `AGENTS.md` Section 3 (authentic multi-turn tool-calling session over Munin's real 3-tool MCP server `read_topic` / `recall` / `inspect_raw`, `min_similarity = 0.71`, zero write-time LLM graph extraction, native Apple Silicon MLX `mlx-community/embeddinggemma-2-bf16`, `mai-code-2-flash` host agent, `claude-haiku-5.5` Official Judge, exact first 10 questions/category from the `seed = 42` slice):

| Category (`n = 10` / cat) | Prior FTS5 Multi-Turn (`haiku-5.5`) | Prior FTS5 1-Pass (`haiku-5.5`) | **Munin Multi-Turn MCP Agent (`mai-code-2-flash` + `EmbeddingGemma 2`)** |
|---|---:|---:|---:|
| `abstention` | 100.0% | 100.0% | **70.0%** (7/10) |
| `information_extraction` | 40.0% | 50.0% | **60.0%** (6/10) |
| `knowledge_update` | 10.0% | 50.0% | **80.0%** (8/10) |
| `multi_session` | 0.0% | 20.0% | **70.0%** (7/10) |
| `temporal_reasoning` | 0.0% | 10.0% | **70.0%** (7/10) |
| **OVERALL (`n = 50`)** | **30.0%** | **46.0%** | **70.0% (35/50 · avg `2.20` MCP calls)** |

**Paired 100-Q Stratified Dev-Slice Ablation (3-Tool Dream + L0 vs. 2-Tool Raw-First `recall` + `inspect_raw`, `mai-code-2-flash`, 8K budget)**:
- *Scope note*: This 100-Q stratified slice (`seed=42`) has been reused across development iterations and is a **regression/ablation dev set**, not an independent held-out benchmark.
- Removing Turn-1 `l0-index` and `read_topic` lifted **`multi_session` by `+20.0pt`** (`35.0% → 55.0%`, `+6/-2`), lifted **all 4 answerable categories (`n=80`) from `60.0% → 63.8%` (`+3.8pt`)**, and cut `calls=0` from `8 → 3`.
- However, `abstention` (`n=20`) dropped `55.0% → 40.0%` (`+2/-5`) under the wider 8K raw context, keeping overall 100-Q accuracy tied at **`59.0%`** (`+14/-14` paired, Tango 95% CI `[-10.7pt, +10.7pt]`).
- Session-level replay on the 41 failures showed only **`2/100` (2%)** completely missed gold sessions in `recall()`; the remaining failures split between missing specific turns within a hit session (lack of `inspect_raw` expansion), partial multi-session coverage, and over-answering on abstention.

---

## 2. Full LoCoMo (10 / 10 Conversations, 1,540 Answerable + 446 Adversarial QA)

Dataset: `snap-research/locomo` (`data/locomo10.json`, all 10 multi-session dialogues including photo `blip_caption` metadata; note that all 1,986 QA items are clustered within 10 conversations).
Setup: Single-shot `munin recall` (≤2,000 tokens, zero vector DB) + `claude-haiku-5.5` Reader & Judge.

| Category | n | `Munin` Single-Shot FTS5 (`haiku-5.5`) | **`Munin` Single-Shot + `EmbeddingGemma 2 BF16` (`min_similarity=0.71`)** | Delta |
|---|---:|---:|---:|---:|
| Cat 1 (`multi_hop`) | 282 | 27.0% | **31.6%** | **`+4.6pt`** |
| Cat 2 (`temporal`) | 321 | **43.0%** | 42.4% | `-0.6pt` |
| Cat 3 (`open_domain`) | 96 | 10.4% | **16.7%** | **`+6.3pt`** |
| Cat 4 (`single_hop`) | 841 | 55.9% | **56.6%** | **`+0.7pt`** |
| **Headline — Standard Answerable (Cat 1–4)** | **1,540** | **45.1%** | **46.6%** | **`+1.5pt`** |
| *Separate — Adversarial / Unanswerable (Cat 5)* | *446* | **81.8%** | **81.6%** | `-0.2pt` |
| *All 5 Categories Combined* | *1,986* | *53.3%* | **54.4%** | **`+1.1pt`** |

**Full-System Multi-Turn MCP Evaluation (`n = 1,983 / 1,986`, `mai-code-2-flash`, 8K Budget, `EmbeddingGemma 2 BF16 @ 0.71`)**:
- *Confounder note*: Compared against the single-shot table above, this run changed **host model (`haiku-5.5` → `mai-code-2-flash`), recall token budget (`2K` → `8K`), and multi-turn calling** simultaneously; the `+17.7pt` delta cannot be attributed to memory architecture alone.
- **Standard Cat 1–4 (`n = 1,537`)**: **`62.8%`** (`multi_hop` `40.8%`, `temporal` `61.8%`, `open_domain` `53.1%`, `single_hop` `71.7%`; avg `2.19` calls).
- **Failure Attribution (`572` failed Cat 1–4)**: **`160/572` (`28.0%`)** were `read_topic`-only (never called `recall()`; `30.1%` acc vs **`68.4%`** on the `1,287` questions that called `recall()`). Among called-`recall` failures (100-Q exact replay), **`59.0%`** had all gold sessions delivered yet failed at the fast Reader (`mai-code-2-flash`), confirming that removing `read_topic` / `l0-index` from the default AI path is the highest-leverage architecture simplification.

---

## 3. Full Continual Learning Bench (`database_exploration / schema_drift`, 40 / 40 Episodes)

Dataset: `pgasawa/continual-learning-bench` (`schema_drift` schedule: 20 episodes on `products.db` followed by a mid-run database migration + 20 episodes on `products_drifted.db`, `max_queries_per_question = 15`, `seed = 42`, model = `claude-haiku-5.5`).
Official metric: `reward = 1 - regret / 15` (`regret = exploratory_queries` if correct, else `15`).

| Arm (40 Episodes Each) | Accuracy | Mean Reward | Pre-Drift Reward (Ep 1–20) | Post-Drift Reward (Ep 21–40) | Avg Exploratory SQL Queries |
|---|---:|---:|---:|---:|---:|
| **Stateless** (no memory) | 17.5% | 0.1133 | 0.1533 | 0.0733 | 7.92 |
| **`Munin Raw-Only`** (Layer 1 FTS5 recall) | **22.5% (`+5.0%`)** | **0.1183** | **0.1567** | **0.0800** | 8.38 |
| **`Munin Raw + Proactive Sleep OKF Injection`** | 10.0% | 0.0683 | 0.1367 | **0.0000** | **6.42 (`-19%`)** |

### Key Findings & Caveats
- **Raw-Only vs. Stateless (small-sample signal, single seed `n = 40`)**: `Munin Raw-Only` solved `9/40` vs. `7/40` episodes (`+0.005` mean reward, with slightly more queries `8.38` vs. `7.92`). On a single seed at low baseline accuracy, this shows non-regression rather than a proven large gain.
- **Proactive Sleep OKF Wiki injection collapsed post-drift (`0.0000` post-drift reward)**:
  - Pre-drift (Ep 1–20), proactive injection reduced exploratory queries (`5.80` vs. `9.30` for Stateless Ep 1–20), though pre-drift reward was already slightly lower (`0.1367` vs. `0.1533`).
  - Post-drift (Ep 21–40), no episode earned positive reward (`0.0000`) even though average queries rose to `~7.04` — showing severe negative transfer when stale schema summaries are unconditionally injected into the prompt.
  - **Exploratory pull-only note**: A separate exploratory run adding explicit `READ_TOPIC`/`RECALL` actions (not strictly controller-matched with the 3-arm table above) avoided post-drift collapse (`0.0400` vs. `0.0000`) with 35 pulls, but had a stricter step-15 cutoff and distracted `haiku-5.5` (`7.5%` acc). Controller-matched multi-seed runs on stronger host models (`mai-code-2` / `helium`) remain next work.

---

## 4. VibeMemBench 10-Python Custom Adapter Pilot (**Inconclusive**)

Dataset: First 10 Python SWE-rebench container tasks (`mai-code-2-flash`, `step_limit=45`, single seed `seed0`, official Podman unit-test harness).
- **Protocol warning**: This pilot exercised a **custom VibeMemBench injection adapter** (compressing prior repo episodes into `<=3,600`-char issue+summary+diff single events and unconditionally injecting top-1 into Turn 1), **NOT** Munin's production 2-tool on-demand MCP pull (`recall` + `inspect_raw`) + pointer-only `probe`.
- **Timeout / budget accounting**: On `alteryx__woodwork-1557`, BASE hit `LimitsExceeded` (`api_calls=45`, empty patch — a valid fixed-budget failure, retained in the prespecified 10-task primary analysis), while MUNIN submitted at `api_calls=12` and the evaluation container timed out at `600s`.

| Analysis | Resolved (BASE vs MUNIN) | Paired W/L (Tango 95% CI) | Mean `api_calls` (BASE vs MUNIN) | Total `prompt_tokens` (BASE vs MUNIN) |
|---|---:|---:|---:|---:|
| **Prespecified 10-Task Primary** | `3/10` (30.0%) vs `3/10` (30.0%) | `+1 / -1` (`[-34.2pt, +34.2pt]`) | **`18.3` vs `15.2`** (183 vs 152) | `1.73M` vs `1.88M` (`+9.0%`) |
| *9-Task Sensitivity (excl. eval-timeout `woodwork-1557`)* | `3/9` (33.3%) vs `3/9` (33.3%) | `+1 / -1` (`[-37.5pt, +37.5pt]`) | `15.3` vs `15.6` (138 vs 140) | — |

- **Interpretation**: **Inconclusive** (wide `±34.2pt` paired CI; single-seed `+1` win on `cfn-lint-2387` and `-1` regression on `flake8-comprehensions-553` are observed differences, not causal proof of either net benefit or zero negative transfer).

---

## 5. Summary of Honest Findings

1. **What is validated (Retrieval Engine Baseline)**:
   - Full 500/500 LongMemEval-S lexical FTS5 reaches **45.6%** vs. **`rg` 42.2%** (`+3.4%`, `+17/500` items, beating or tying `rg` in all 5 categories).
   - On the matched 100-Q stratified slice (`claude-haiku-5.5`), single-pass `Munin` reaches **`59.0%`** vs. **`74.0%`** Oracle and **`53.0%`** `rg` multi-turn; full 500/500 1-pass QA is **`62.0%`**.
   - Local hybrid search (`FTS5` + local MLX `EmbeddingGemma 2 BF16` @ `min_similarity=0.71` + `session_summaries`) is live in `src/munin/`, and the default AI MCP surface has been simplified to strictly 2 read-only raw-first tools (`recall`, `inspect_raw`) with zero Turn-1 L0 wiki injection.
   - Unconditional proactive OKF Wiki prompt injection causes severe post-drift negative transfer (`0.0000` post-drift reward on CL-Bench).
2. **What is NOT yet validated (Product / Coding Net Benefit)**:
   - Known retrieval weaknesses remain **abstention (`40%` on 100-Q 8K dev slice)** and exhaustive multi-session aggregation.
   - **Net coding-task benefit over "no memory + `git`/`grep`" under the real production 2-tool MCP protocol is not yet established.** The next validation step is a pre-registered 3-arm replay on real local OMP coding tasks (strict pre-task history, allowing 0 memory calls, reporting paired CI and all-attempt token cost).
