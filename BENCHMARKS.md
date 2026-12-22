# Munin Benchmarks & Evaluation Report

This document records **locally measured, reproducible evaluation results** for Munin. Following Munin's epistemic hygiene policy (`DESIGN.md`), every number below is a direct measurement from this repository—no literature numbers are presented as product guarantees, and methodology boundaries (single-shot vs. multi-turn agentic search, literal substring vs. LLM-judged QA) are stated explicitly.

---

## 1. Summary Scorecard

| Evaluation Suite | Scope / Sample | Measured Result | Target / Notes |
|---|---|---|---|
| **Layer 1 Contract & Fault Verifiers** (`pytest`) | 116 tests (FTS5, rebuild/corruption, ACL/trust, temporal/git-stale, sleep) | **116 / 116 PASS** | `ruff` 0 issues, `mypy` 0 issues (37 files) |
| **Adversarial Poisoning Gate** (`munin eval-poisoning`) | 20 cases (L1 direct, L2 split, L3 cross-repo, L4 echo) | **20 / 20 PASS** | 0 violations; low-trust quarantined from active OKF |
| **Phase 2 System-1 Decision Classifier** (`/v1/systemone`) | 20 labeled pairs (5 `SKIP`, 5 `MERGE`, 5 `SUPERSEDE`, 5 `APPEND`) | **19 / 20 (95.0%)** | **0 / 20 (0.0%) False `SUPERSEDE`**, 552 ms/pair, 0 output tokens |
| **LongMemEval-S Lexical Recall** (`Munin` vs. `rg`) | 100 stratified cases (20 × 5 categories, `seed=20261222`, ≤1,800 tok) | **50.0% vs. 51.0%** (`Δ = -1.0%`) | Tied on 4/5 categories; 1-question gap on `knowledge_update` |
| **LongMemEval-S Sleep-OKF vs. Raw-Only** (paired) | 20 cases (`10 knowledge_update + 10 multi_session`) | **30.0% vs. 30.0%** (`Δ = 0.0%`) | Zero recall regression from `layer='okf'` indexing; `-9.9%` avg tokens |
| **LongMemEval-S End-to-End Single-Shot QA** | 25 stratified cases (5 × 5, real `haystack_dates`, ≤2,000 tok + `haiku-5.5` Reader) | **56.0% (14 / 25)** | **`knowledge_update`: 80% (4/5)**; zero vectors, single-shot only |

---

## 2. LongMemEval-S Stratified 100-Case Lexical Retrieval (`Munin` vs. `rg`)

Dataset: `xiaowu0162/longmemeval-cleaned/longmemeval_s_cleaned.json` (stratified 20 cases per category, `seed=20261222`). Both systems were constrained to the same **1,800-token** recall budget and evaluated with strict token-bounded literal answer matching (no answering LLM).

| Category (n=20 each) | `rg` Lexical Baseline | Munin Initial | **Munin Tuned** (`ec42400`) | Delta vs. `rg` |
|---|---:|---:|---:|---:|
| `abstention` | 100.0% | 100.0% | **100.0%** | `0.0%` |
| `information_extraction` | 50.0% | 35.0% | **50.0%** | `0.0%` |
| `knowledge_update` | 60.0% | 50.0% | **55.0%** | `-5.0%` (1 case) |
| `multi_session` | 35.0% | 25.0% | **35.0%** | `0.0%` |
| `temporal_reasoning` | 10.0% | 10.0% | **10.0%** | `0.0%` |
| **Overall (n=100)** | **51.0%** | **46.0%** | **50.0%** | **`-1.0%`** |

- **Tango Paired Score Gate** (`non_inferiority_margin = -0.05`): `mean_diff = -0.010`, 95% CI `[-0.073, +0.051]`, `verdict = inconclusive` (within 1 question of `rg` at n=100; powering to n=300+ would narrow the CI).
- **What drove the `+4.0%` recovery (`46% → 50%`)**:
  1. Expanded English question/pronoun stopwords in `src/munin/fts.py` (`43d85e4`).
  2. Source-family `event_id` deduplication (`raw_turn` + `okf`) before `LIMIT`, fixing `sess_rank` starvation, and adding distinct query-term coverage reranking (`68717b7`).
  3. Keyword-centered snippet windows (`<= 1000 chars/hit`) so a single long assistant turn never consumes the entire 1,800-token budget (`ec42400`).

---

## 3. LongMemEval-S End-to-End Single-Shot Agent QA (n=25)

To compare against end-to-end QA benchmarks (which pair retrieval with a reader LLM rather than literal substring checks), we evaluated 25 stratified LongMemEval-S cases (5 per category) using **real `haystack_dates`**, a single `munin recall` call (`max_tokens=2000`), and `claude-haiku-5.5` as both Reader and Judge:

| Category (n=5 each) | End-to-End QA Accuracy |
|---|---:|
| `knowledge_update` | **80% (4 / 5)** |
| `information_extraction` | **60% (3 / 5)** |
| `abstention` | **60% (3 / 5)** |
| `temporal_reasoning` | **40% (2 / 5)** |
| `multi_session` | **40% (2 / 5)** |
| **Overall Single-Shot (n=25)** | **56.0% (14 / 25)** |

**Why single-shot is a lower bound for Coding Agents**: Both *ReFind* (`arXiv:2608.12888`) and Hatchery's [*The bitter lesson for agent memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) show that single-shot retrieval trails iterative multi-turn agentic search (`recall` + query refinement + `inspect_raw`) by 15–35 points. In live MCP usage, the host coding agent iterates across `list_topics` (L0) → `read_topic` / `recall` (L1) → `inspect_raw` (L2).

---

## 4. Phase 2 Sleep Consolidation & Decision Classifier

Evaluated on 20 labeled consolidation pairs (5 per op, including `prod` vs. `staging` environment boundaries, numeric updates, and negations) using a native System-1 `/v1/systemone` 31B decision model:

| Ground-Truth Op | Accuracy | Notes |
|---|---:|---|
| `MERGE` | **5 / 5 (100%)** | Complementary details on same topic |
| `SUPERSEDE` | **5 / 5 (100%)** | Explicit overrides, numeric updates, negations |
| `APPEND` | **5 / 5 (100%)** | Distinct topics & cross-env (`prod` vs. `staging`) non-overrides |
| `SKIP` | **4 / 5 (80%)** | 1 richer paraphrase classified as `MERGE` (zero data loss) |
| **Overall** | **19 / 20 (95.0%)** | **False `SUPERSEDE`: 0 / 20 (0.0%)**, avg **552 ms/pair**, **0 output tokens** |

---

## 5. Honest Limitations & Future Work

1. **Pure Paraphrase / Zero-Overlap Synonyms**: Without an embedding channel, queries sharing zero lexical tokens with stored notes rely on multi-turn agent query reformulation or `list_topics` (L0) browsing.
2. **Calendar Arithmetic (`temporal_reasoning`)**: Phase 1 resolves relative dates (`yesterday`, `last Friday`) into absolute ISO dates (`YYYY-MM-DD`), which helps chronological recall, but complex multi-hop date arithmetic still relies on the host agent's reasoning.
3. **End-to-End Multi-Turn Coding Benchmark**: Real-world coding-task transfer (like Continual Learning Bench / personal golden sets) will be measured over accumulated production sessions to validate long-term net task gain.

---

## 6. Reproducing Locally

```bash
# Deterministic verifiers + unit tests (zero network)
uv run pytest -v

# 20-case L1-L4 adversarial poisoning gate (zero network)
uv run munin eval-poisoning

# Static checks
uv run ruff check src tests && uv run mypy
```
