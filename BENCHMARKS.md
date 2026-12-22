# Munin Public Benchmarks Report

This report contains **only full-scale, third-party open-source benchmarks** run locally against Munin (no unit tests, linters, or self-authored suites). All three datasets were executed at **100% full scale** in isolated temporary directories with zero cherry-picking:

1. **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned`) — **all 500 / 500 questions** (~115K tokens/case)
2. **LoCoMo** (`snap-research/locomo`) — **all 10 / 10 conversations, all 1,986 / 1,986 QA pairs**
3. **Continual Learning Bench** (`pgasawa/continual-learning-bench` · `database_exploration / schema_drift`) — **all 40 / 40 stateful SQL episodes × 3 arms** (20 pre-migration + 20 post-migration)

---

## 1. Full LongMemEval-S (500 / 500 Questions)

Dataset: `longmemeval_s_cleaned.json` (all 500 questions, real `haystack_dates` and official `question_date`).
- **`rg` lex vs. `Munin` lex**: Both constrained to a **1,800-token** recall budget, evaluated with token-bounded literal answer matching (zero answering LLM).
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
| **`Munin` 1-Pass** | **1.00** | 60.0% | **70.0%** | 50.0% | **50.0%** | **65.0%** | **59.0%** |
| `rg` Multi-Turn (`≤5` turns) | 3.28 | 80.0% | 55.0% | **65.0%** | 25.0% | 40.0% | 53.0% |
| `Munin` Multi-Turn (`≤5` turns) | 3.26 | **85.0%** | **70.0%** | 45.0% | 30.0% | 20.0% | 50.0% |
| **`Oracle` Gold Sessions (ceiling)** | — | 55.0% | 90.0% | 90.0% | 60.0% | 75.0% | **74.0%** |

- **Takeaway**: Zero-vector, single-pass `Munin` (**`62.0%`** full 500; `59.0%` 100-Q control) captures **~84% of the raw-transcript Oracle ceiling (`74.0%`)** and outperforms `rg` multi-turn (`53.0%`) at 1/3 the tool calls. Closing the remaining retrieval gap to Oracle on conversational benchmarks requires semantic synonym recall (optional local embedding channel), while exceeding raw-transcript Oracle (as heavy write-time systems like Hindsight do at 85–94%) requires write-time structured distillation.

---

## 2. Full LoCoMo (10 / 10 Conversations, 1,540 Answerable + 446 Adversarial QA)

Dataset: `snap-research/locomo` (`data/locomo10.json`, all 10 multi-session dialogues including photo `blip_caption` metadata; note that all 1,986 QA items are clustered within 10 conversations).
Setup: Single-shot `munin recall` (≤2,000 tokens, zero vector DB) + `claude-haiku-5.5` Reader & Judge.

| Category | n | `Munin` Single-Shot QA (`haiku-5.5`) |
|---|---:|---:|
| Cat 1 (`multi_hop`) | 282 | 27.0% |
| Cat 2 (`temporal`) | 321 | 43.0% |
| Cat 3 (`open_domain`) | 96 | 10.4% |
| Cat 4 (`single_hop`) | 841 | 55.9% |
| **Headline — Standard Answerable (Cat 1–4)** | **1,540** | **45.1%** |
| *Separate — Adversarial / Unanswerable (Cat 5)* | *446* | **81.8%** |

**Key Takeaway**: Single-shot lexical `recall` handles `single_hop` (55.9%), `temporal` (43.0%), and `adversarial` abstention (81.8%) cleanly without embeddings, while `multi_hop` (27.0%) and `open_domain` (10.4%) again highlight the ceiling of single-shot retrieval compared to multi-turn agentic search.

---

## 3. Full Continual Learning Bench (`database_exploration / schema_drift`, 40 / 40 Episodes)

Dataset: `pgasawa/continual-learning-bench` (`schema_drift` schedule: 20 episodes on `products.db` followed by a mid-run database migration + 20 episodes on `products_drifted.db`, `max_queries_per_question = 15`, `seed = 42`, model = `claude-haiku-5.5`).
Official metric: `reward = 1 - regret / 15` (`regret = exploratory_queries` if correct, else `15`).

| Arm (40 Episodes Each) | Accuracy | Mean Reward | Pre-Drift Reward (Ep 1–20) | Post-Drift Reward (Ep 21–40) | Avg Exploratory SQL Queries |
|---|---:|---:|---:|---:|---:|
| **Stateless** (no memory) | 17.5% | 0.1133 | 0.1533 | 0.0733 | 7.92 |
| **`Munin Raw-Only`** (Layer 1 FTS5 recall) | **22.5% (`+5.0%`)** | **0.1183** | **0.1567** | **0.0800** | 8.38 |
| **`Munin Raw + Proactive Sleep OKF Injection`** | 10.0% | 0.0683 | 0.1367 | **0.0000** | **6.42 (`-19%`)** |
| **`Mode C` (L0 Index + Live `[decision]` 1.5s + Pull-Only MCP)** | 7.5% | 0.0533 | 0.0667 | **0.0400** | 10.47 (35 pulls) |

### Key Findings & Caveats
- **Raw-Only vs. Stateless (small-sample signal, single seed `n = 40`)**: `Munin Raw-Only` solved `9/40` vs. `7/40` episodes (`+0.005` mean reward, with slightly more queries `8.38` vs. `7.92`). On a single seed at low baseline accuracy, this shows non-regression rather than a proven large gain.
- **Proactive Sleep OKF Wiki injection collapsed post-drift (`0.0000` post-drift reward)**:
  - Pre-drift (Ep 1–20), proactive injection reduced exploratory queries (`5.80` vs. `9.30` for Stateless Ep 1–20), though pre-drift reward was already slightly lower (`0.1367` vs. `0.1533`).
  - Post-drift (Ep 21–40), no episode earned positive reward (`0.0000`) even though average queries rose to `~7.04` — showing severe negative transfer when stale schema summaries are unconditionally injected into the prompt.
  - **Mode C (`pull-only` + live Karpo `[decision]` 1.5s) observation**: Actively woke up the agent (`35` memory pulls across 40 episodes) and avoided post-drift collapse (`0.0400` vs. `0.0000`), though adding two extra memory actions distracted `haiku-5.5` during SQL exploration (`10.47` vs. `7.92` queries). Multi-seed runs on stronger coding host models (`mai-code-2` / `helium`) remain next work.

---

## 4. Summary of Honest Findings

1. **What is validated**:
   - Full 500/500 LongMemEval-S lexical FTS5 reaches **45.6%** vs. **`rg` 42.2%** (`+3.4%`, `+17/500` items, beating or tying `rg` in all 5 categories).
   - Under the official LongMemEval protocol, single-shot `Munin` (**`62.0%`** full 500, including **`81.9%`** on `knowledge_update`; `59.0%` 100-Q control) captures **~84% of the raw-transcript Oracle ceiling (`74.0%`)** and outperforms `rg` multi-turn (`53.0%`) with 1/3 the tool calls.
   - Unconditional proactive OKF Wiki prompt injection causes severe post-drift negative transfer (`0.0000` post-drift reward on CL-Bench) and is rejected in favor of pointer-only L0/turn probes + read-only pull MCP.
2. **Where headroom & next evaluations lie**:
   - **Closing the remaining 15-point retrieval gap on chat benchmarks**: Optional local embedding channel (e.g., `sqlite-vec`) for synonym/paraphrase recall without sacrificing zero-cloud single-file portability.
   - **Coding-domain benchmarks on production host models**: Multi-seed `CL-Bench` and real OMP session replay on strong host models (`mai-code-2` / `helium`) with read-time dependency anchors (Git + external schema fingerprints).
