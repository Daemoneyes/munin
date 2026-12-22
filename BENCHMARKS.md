# Munin Public Benchmarks Report

This report contains **only full-scale, third-party open-source benchmarks** run locally against Munin (no unit tests, linters, or self-authored suites). All three datasets were executed at **100% full scale** in isolated temporary directories with zero cherry-picking:

1. **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned`) — **all 500 / 500 questions** (~115K tokens/case)
2. **LoCoMo** (`snap-research/locomo`) — **all 10 / 10 conversations, all 1,986 / 1,986 QA pairs**
3. **Continual Learning Bench** (`pgasawa/continual-learning-bench` · `database_exploration / schema_drift`) — **all 40 / 40 stateful SQL episodes × 3 arms** (20 pre-migration + 20 post-migration)

---

## 1. Full LongMemEval-S (500 / 500 Questions)

Dataset: `longmemeval_s_cleaned.json` (all 500 questions, real `haystack_dates`).
- **`rg` lex vs. `Munin` lex**: Both constrained to a **1,800-token** recall budget, evaluated with token-bounded literal answer matching (zero answering LLM).
- **`Munin` 1-Pass Agent QA**: Query expansion (`2` keyword queries) + single `munin recall` (≤2,400 tok) + `inspect_raw` on top-1 hit (≤1,000 tok) + `claude-haiku-5.5` Reader & Judge (no multi-turn agentic refinement loop).

| Category | n | `rg` Lexical | **`Munin` Lexical (FTS5)** | Delta (`Munin − rg`) | `Munin` 1-Pass Agent QA (`haiku-5.5`) |
|---|---:|---:|---:|---:|---:|
| `abstention` | 30 | 100.0% | **100.0%** | `0.0%` | 86.7% |
| `information_extraction` | 150 | 48.0% | **48.0%** | `0.0%` | 49.3% |
| `knowledge_update` | 72 | 68.1% | 61.1% | `-7.0%` | **72.2%** |
| `multi_session` | 121 | 30.6% | **33.9%** | **`+3.3%`** | 14.9% |
| `temporal_reasoning` | 127 | 18.1% | **20.5%** | **`+2.4%`** | 23.6% |
| **OVERALL (Full Set)** | **500** | **42.2%** | **42.6%** | **`+0.4%`** | **40.0%** |

- **Tango Paired Non-Inferiority Gate** (`Munin` lex vs. `rg`, `n = 500`, `margin = -0.05`):
  - `mean_diff = +0.004` (`+2 / 500` items), 95% CI `[-0.022, +0.030]` → **`PASS`** (**statistically non-inferior to `rg`**, not statistically superior; CI crosses 0, and `knowledge_update` is `-5` items).
  - Note: Lexical `abstention` (100.0% for both) reflects absence of the target string in recalled snippets, not model-judged refusal; the `n = 470` answerable subset is `38.9%` (`Munin`) vs. `38.5%` (`rg`).
- **Key Takeaway on 1-Pass vs. Multi-Turn**:
  - 1-pass `recall` + `haiku-5.5` reaches **72.2%** on `knowledge_update` and **86.7%** on `abstention`, but drops to **14.9%** on `multi_session` (with `information_extraction` at **49.3%**). Separating retrieval loss from reader loss (oracle-evidence + matched-budget multi-turn baselines) remains next work; in production, multi-turn querying is executed by the host agent itself.

---

## 2. Full LoCoMo (10 / 10 Conversations, 1,540 Answerable + 446 Adversarial QA)

Dataset: `snap-research/locomo` (`data/locomo10.json`, all 10 multi-session dialogues including photo `blip_caption` metadata; note that all 1,986 QA items are clustered within 10 conversations).
Setup: Single-shot `munin recall` (≤2,000 tokens, zero vector DB) + `claude-haiku-5.5` Reader & Judge.

| Category | n | `Munin` Single-Shot QA (`haiku-5.5`) |
|---|---:|---:|
| Cat 1 (`multi_hop`) | 282 | 27.7% |
| Cat 2 (`temporal`) | 321 | 45.8% |
| Cat 3 (`open_domain`) | 96 | 13.5% |
| Cat 4 (`single_hop`) | 841 | 58.0% |
| **Headline — Standard Answerable (Cat 1–4)** | **1,540** | **47.1%** |
| *Separate — Adversarial / Unanswerable (Cat 5)* | *446* | *78.5%* |

**Key Takeaway**: Single-shot lexical `recall` handles `single_hop` (58.0%), `temporal` (45.8%), and `adversarial` abstention (78.5%) cleanly without embeddings, while `multi_hop` (27.7%) and `open_domain` (13.5%) again highlight the ceiling of single-shot retrieval compared to multi-turn agentic search.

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
  - **Scope caveat**: This run tested **proactive injection** only, not a **pull-only OKF** arm. It conservatively rules out unconditional prompt injection, while pull-only OKF + dependency anchors remain to be benchmarked in a follow-up multi-seed run.

---

## 4. Summary of Honest Findings

1. **What is validated**:
   - Full 500/500 LongMemEval-S lexical FTS5 **passes the Tango paired non-inferiority gate against `rg`** (`42.6%` vs. `42.2%`, `+2/500`, `PASS`), providing provenance, repo scoping, and incremental indexing without losing lexical coverage.
   - Single-shot `recall` + `haiku-5.5` achieves **72.2%** on LongMemEval-S `knowledge_update` and **78.5%** on LoCoMo Cat 5 adversarial abstention with zero vector infrastructure.
   - Unconditional proactive OKF Wiki prompt injection causes severe post-drift negative transfer (`0.0000` post-drift reward on CL-Bench) and is explicitly rejected by Munin's architecture.
2. **Where headroom & next evaluations lie**:
   - **Evidence attribution & multi-turn baselines**: Single-hop (`49.3%` LongMemEval-S `information_extraction`, `58.0%` LoCoMo `single_hop`) and multi-session (`14.9%`) need oracle-evidence + matched-budget multi-turn baselines to separate retrieval loss from reader loss.
   - **Drift-safe OKF**: Pull-only OKF paired with explicit read-time dependency anchors (Git + external schema fingerprints) needs multi-seed verification on CL-Bench and real OMP session replay.
