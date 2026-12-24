# Munin

[English](./README.md) | [简体中文](./README.zh-CN.md)

> **Munin**（北欧神话 *Muninn*，奥丁的“记忆”渡鸦：白昼穿梭于各编程会话采撷见闻，夜晚沉睡反刍沉淀知识。）
>
> 一个面向 AI Coding Agent 的 **Raw-First、本地 SQLite FTS5 + Git 驱动的 Obsidian OKF v0.3 长期记忆系统**。零向量库、零常驻守护进程、零云端绑定。

---

## 1. 思路源头与设计哲学

新一代 Agentic Coding Harness（OMP、Claude Code、Codex、OpenCode、Cursor 等）本质上都在本地围绕 **结构化 JSONL 会话日志** 运转。但市面上多数通用记忆框架（Mem0 / OpenViking / Hindsight 等）动辄引入 Postgres + `pgvector`、图数据库、虚拟文件系统或云端服务，不仅运维重，在编程场景下还容易遇到**外部网页投毒、AI 幻觉误覆盖用户决定、以及黑盒难以审计**的问题。

Munin 从 **5 条克制而硬核的工程原则** 出发：

1. **Raw-First，一切以 Git 纯文本为唯一真相源**：经过前置脱敏的不可变 JSONL 原始分片与纯文本 Markdown 存在你自己的私有 Git 仓库里；本地 SQLite3 FTS5 数据库只是派生缓存，随时可删并 100% 确定性重建。
2. **Agent 记忆的 Bitter Lesson（把压缩推迟到查询时）**：正如 Arjun Kumar 的 [*The bitter lesson for agent memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)（2026 年 12 月）与 *ReFind*（`arXiv:2608.12888`）所验证的，让 Agent 直接在不可变原始事件日志上做闭环 SQLite FTS5 检索，即可在主流记忆基准上追平甚至击败重型向量/图谱方案（成本仅为其 1/10–1/20），且随模型智力自然扩展。Munin 把 OKF v0.3 Wiki 定位为原始日志之上的**派生视图与物化缓存（Information Scent）**——既能显著加速和辅助中轻量模型、减少检索跳数，又保证强模型随时能通过 `inspect_raw` 下钻原始日志，绝不因过早压缩丢失信息。
3. **不可变权威格（`origin` + `trust` 信任隔离）**：编程会话混杂了用户拍板、AI 推理、本地工具输出、外部不可信网页/PR、以及记忆系统自身的回声。Munin 在摄入时确定性打标（`high > medium > low > none`）：
   - `none`（`munin_echo`）：全链路丢弃，彻底杜绝 *Memory Echo* 自循环污染（`arXiv:2610.17763`）；
   - `low`（`external_untrusted`）：强制隔离，永远不能进入 Active OKF，禁止 `SUPERSEDE` 或 `PROCEDURE`；
   - `medium`（`assistant`、`tool_local`）：永远不能覆盖 `user_direct`（`high`）拍板的结论；`tool_local` 默认留在 Layer 1 原始证据层供 `recall`/`inspect_raw` 溯源，防止 `ls`/`ps`/栈日志污染长期记忆。
4. **Topic-First + 类 xMemory 自适应分层 Obsidian Wiki（OKF v0.3）**：会话启动目录 `cwd` 经常和实际讨论内容无关。Munin 通过自维护主题词表 `manifests/topics.json` 按粗粒度语义 `topic` 聚类（仓库路径退居可选 `repo_tags`）：
   - 小主题（Active Claims < 30）保持洁净单页 `okf/<topic>.md`；
   - 大主题（≥ 30 条）在睡眠阶段自动触发两级 `SPLIT`（`okf/<topic>/index.md` + `okf/<topic>/<subtopic>.md`），上限两层目录，辅以 Obsidian `[[wikilinks]]`、`tags:` 与根总目录 `okf/index.md`。
5. **上层 AI 读、下层人读 + 极简 3 工具只读 MCP（`L0 → L1 → L2`）**：每张 OKF v0.3 文档上半部分是完整的机器 YAML 索引（`claim_id`、`source_event_id`、原语言逐字 `evidence_quote`、`precondition`、`superseded_by`），下半部分是清爽的人读概念 Wiki（磁盘文件原样不变）。MCP 严格只暴露 3 个只读工具：`read_topic`（无参看 L0 目录，带参返回紧凑 1 行 1 条 AI Reference）→ `recall`（L1）→ `inspect_raw`（L2）。

---

## 2. 系统架构

```mermaid
flowchart TB
  subgraph SLEEP["每晚增量自动睡眠（`munin sleep`，例如 launchd / cron 23:00）"]
    direction TB
    S0["各 Agent JSONL 会话日志"] -->|"Ingest Adapter + pre_redact + origin/trust"| S1["Layer 1: raw/ (Git) + SQLite FTS5"]
    S1 -->|"Phase 1 [distiller]: 4并发英文蒸馏\n+ 相对日期转 ISO + 100% 逐字 quote 校验"| S2["inbox/*.jsonl（增量游标跳过未变会话）"]
    S2 -->|"Phase 2 [decision]: System-1 概率分类\n主题别名 MERGE_TOPIC + 6-op (SKIP|MERGE|SUPERSEDE|APPEND)"| S3["manifests/topics.json + 6-op 决策账本"]
    S3 -->|"Phase 2 [writer]: MERGE 融合 + 人读 Obsidian Wiki\n（未变动主题凭 claims_fingerprint 零 LLM 跳过）"| S4["okf/ (Obsidian OKF v0.3) + layer='okf' FTS5 + claim_sources"]
  end

  subgraph MCP["对话运行时 · 严格只读渐进加载 MCP"]
    direction TB
    Q["Coding Agent"] -->|"L0: read_topic()"| L0["okf/index.md（根 MOC 总目录）"]
    Q -->|"L1: recall(queries, time_from/to)"| R1["SQLite FTS5 (okf ∪ raw_turn)\nBM25 + 覆盖度 + 关键词居中窗口\n+ 自动折叠已 SUPERSEDE 旧结论 + Git 过期告警"]
    L0 -->|"L1: read_topic(topic)"| L1["okf/<topic>.md（上层 YAML + 下层人读 Wiki）"]
    L1 -->|"L2: inspect_raw(event_id)"| L2["精确原始对话轮次 + 前后上下文"]
    R1 -->|"L2: inspect_raw(event_id)"| L2
  end

  S4 -.-> L0
  S4 -.-> R1
  S1 -.-> L2
```

---

## 3. 论文与研究参考目录

Munin 的核心架构取舍与 Verifier 闸门均来自以下文献与公开基准：

| 主题 | 论文 / 参考来源 | 在 Munin 中的具体落地 |
|---|---|---|
| **Bitter Lesson 与原始日志闭环检索** | [*The bitter lesson for agent memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)（Arjun Kumar / Hatchery, 2026-12）；[*MemoryTax: The Bitter Lesson of Agent Memory*](https://arxiv.org/abs/2610.29823)（Zedong Peng, 2026-10） | Munin 的核心思想源头：*“再强的阅读模型也找不回弱写入模型漏掉的信息”*——必须保留不可变原始事件日志 + SQLite FTS5 闭环检索，把压缩推迟到查询时；OKF Wiki 仅作为原始日志之上的派生缓存与信息气味，绝不替代 `inspect_raw`。 |
| **分层记忆与自顶向下检索** | *xMemory: Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation*（Hu et al., NeurIPS 2026, `arXiv:2602.02007`） | 直接启发了 Munin 的四层记忆层次（原始消息 → 会话片段 → 原子语义 Claim → 规范主题页/Hub）、≥30 条自适应两级 `SPLIT` 去冗余机制、以及自顶向下渐进式 MCP 检索（`read_topic()` L0 → `read_topic(slug)` 紧凑 AI 索引 L1 → `inspect_raw` L2）。 |
| **多轮 Agent 迭代检索** | *ReFind*（`arXiv:2608.12888`, Table 4） | 证明多轮迭代词法检索 + 会话去重显著优于单轮检索；`recall` 原生支持多 query、时间窗、已看会话排除与分页。 |
| **记忆回声循环污染** | *Memory Echo*（`arXiv:2610.17763`） | 记忆系统自身输出被二次摄入会放大幻觉；`munin_echo`（`trust="none"`）在摄入、FTS5、提取、合并四层全链路拦截。 |
| **睡眠合并退化与刷分风险** | `arXiv:2605.12978`；`arXiv:2609.33013` | 盲目合并可能不如原始轨迹，“全部忽略”可骗过治理指标；Munin 监控 `ignore_rate > 85%` 告警，并用配对非劣效统计闸门验收。 |
| **编程任务负迁移** | *VibeMemBench*（`arXiv:2609.23570`）；*REM*（`arXiv:2610.27377`） | 过长记忆注入会损害强模型代码质量；Munin 强制 `max_tokens` 上限、单条关键词居中截断，并基于 Git `touched_files` 提示代码过期。 |
| **领域与模型敏感性** | *MemDelta*（`arXiv:2606.29914`） | 不迷信论文绝对分数；内置 Verifier-First 契约测试（`tests/verifiers/`）与 Tango/Bootstrap 配对统计闸门（`src/munin/eval/stats.py`）。 |
| **长程记忆公开基准** | *LongMemEval*（ICLR 2025, `xiaowu0162/LongMemEval`）；*Hindsight*（ACL 2026, `2026.acl-demo.27`） | 内置 5 类分层抽样评测框架，并在 Phase 1 蒸馏时将相对时间（“昨天/上周”）归一化为绝对 ISO 日期（`YYYY-MM-DD`）。 |
| **提示注入与记忆投毒** | Agent Memory Poisoning（*MINJA*）与数据/控制流分离（*CaMeL*） | 4 级信任格、`pre_redact` + `verify_fragment_quote` 确定性门禁、`tombstones.jsonl` 级联遗忘、以及 20 例 L1–L4 对抗投毒闸门（`munin eval-poisoning`）。 |

---

## 4. 配置思路

Munin 严格区分**不可放宽的安全不变量（核心代码硬锁）**与**可自由替换的模型与策略配置**：

### 4.1 三角色模型解耦（`config.toml`）
复制 `config.toml.example` 到 `<canonical_repo>/config.toml` 或 `~/.config/munin/config.toml`。严禁明文写密钥，统一通过 `api_key_file` 或 `api_key_env` 引用。

1. **`[distiller]`（Phase 1 蒸馏）**：轻量强指令遵循模型（如 `claude-haiku-5.5`、`gpt-4.1` 或本地 vLLM 开源模型，走标准 OpenAI-compatible `/v1/chat/completions`）。4 并发按 64K 字符分块阅读脱敏会话，统一输出**英文原子结论** + **原语言逐字节 `evidence_quote`**。
2. **`[decision]`（Phase 2 裁决 — “Smart If/Else”）**：专用轻量分类器（支持零文本生成的原生 `api = "systemone"` 概率接口，或任意 OpenAI-compatible 小模型）。**只输出离散标签**（`SKIP | MERGE | SUPERSEDE | APPEND` 与 `MERGE_TOPIC | KEEP_SEPARATE`），绝不写长文。
3. **`[writer]`（Phase 2 重写）**：**仅在 `[decision]` 判 `MERGE` 以及渲染变动主题的人读 Obsidian Wiki 正文时调用**（未变动主题凭 `claims_fingerprint` 零调用跳过）。不配时默认复用 `[distiller]`。

### 4.2 泛用提取与话题治理策略（`munin.policy.json`）
可在记忆库根目录放置可选 `munin.policy.json`，零代码调整信噪比与话题规则：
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

### 4.3 自维护主题词表（`manifests/topics.json`）
Munin 自动维护规范粗粒度主题与睡眠别名映射，纯 JSON 存在 Git 中，人随时可直接编辑改名或合并。

---

## 5. 快速上手

```bash
# 1. 安装（Python >= 3.12, uv）
uv sync --all-groups

# 2. 初始化私有 Git 记忆仓库
mkdir -p ~/munin-memory && git -C ~/munin-memory init
cp config.toml.example ~/munin-memory/config.toml
# 按你的本地/代理模型地址修改 ~/munin-memory/config.toml

# 3. 执行一键增量睡眠（ingest -> distill -> consolidate -> 自动升格 okf/）
uv run munin sleep \
  --sessions-dir ~/.omp/agent/sessions \
  --canonical-repo ~/munin-memory \
  --data-dir ~/.local/share/munin

# 4. 用 Obsidian 直接打开 ~/munin-memory/okf 即可浏览整棵知识图谱！
```

### 接入只读 MCP（如 `~/.omp/agent/mcp.json`）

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

## 6. OMP Connector 接入与配置衔接指南

Munin 通过**两层极薄的机制**与 **OMP** 衔接（底层 `munin mcp` / `munin l0-index` / `munin probe` 100% 跨工具通用，未来可直接接入 OpenCode、VS Code / Copilot、Claude Code 共享同一份本地记忆库）：

1. **只读 MCP（`~/.omp/agent/mcp.json`）**：严格暴露 **2 个无损证据工具**：`recall`（排序原文命中 + `session_leads` + 时间范围浏览，默认 `8000` tokens / `8000` 字符可在 `[recall]` 配置）与 `inspect_raw`（完整原话上下文）。夜间 `okf/*.md` 保持为纯粹的人读 Obsidian Wiki，不作为默认 Agent 捷径以防有损摘要诱导过早停搜。
2. **薄 OMP Extension（`~/.omp/agent/extensions/munin-connector/index.ts`）**：严守无损优先与“只塞路标、不塞结论”（不注入 Turn-1 L0 Wiki 卡片）：
   - **每轮用户输入前（`before_agent_start`）**：通过 `stdin`（绝不走 `argv`）把 `{prompt, repo_scope}` 传给 `munin probe`，跑本地 FTS5（及可选 `[embedding]`）预筛 + `config.toml` 里的 `[decision]` 分类器把关（默认超时 `1.5s`），**仅在判 `INJECT` 时注入 ≤120 token 路标指针**（日期/`event_id`），无关问题 0 token 静默；
   - **每轮结束 / 退出时（`agent_end`、`session_shutdown`）**：后台异步执行单文件 `munin ingest-omp --session-file <path>`（零 LLM、`flock` 串行保护），上午聊完的内容下午立刻可查。

### 各配置文件如何衔接

| 配置文件 | 职责 | 关键衔接约定 |
|---|---|---|
| `<canonical_repo>/config.toml` | 三角色模型地址（`[distiller]`、`[decision]`、`[writer]`） | `[decision]` 同时服务于夜间 `munin sleep` 和在线每轮 `munin probe` 门控 |
| `~/.omp/agent/mcp.json` | 挂载只读 `munin mcp` | `--data-dir` 和 `--canonical-repo` 必须与 Extension 指向同一路径 |
| `~/.omp/agent/extensions/munin-connector/index.ts` | OMP 自动发现的运行时连接器 | 从 `connectors/omp/index.ts` 复制即可；**切勿**同时写进 `~/.omp/agent/config.yml`，否则会双重注册触发两次 |
| 可选 `launchd` / `cron`（23:00） | 夜间定时 `munin sleep` | 复用同一 `--data-dir` 与 `--canonical-repo` 完成 OKF Wiki 蒸馏与合并 |

### 安装 OMP Connector

```bash
mkdir -p ~/.omp/agent/extensions/munin-connector
cp connectors/omp/index.ts ~/.omp/agent/extensions/munin-connector/index.ts
```

可选环境变量覆盖（默认路径 `~/.local/share/munin` 与 `~/munin-memory` 开箱即用）：
- `MUNIN_REPO_DIR`：本地 `munin` 仓库路径（若全局安装可直接设 `MUNIN_BIN`）。
- `MUNIN_DATA_DIR`：SQLite 状态目录（默认 `~/.local/share/munin`）。
- `MUNIN_CANONICAL_REPO`：包含 `okf/` 与 `config.toml` 的 Git 记忆仓路径（默认 `~/munin-memory`）。
- `MUNIN_DECISION_TIMEOUT`：在线 `[decision]` 门控超时秒数（默认 `1.5`）。

---

## 7. 可选本地语义向量检索（`[embedding]`，默认关闭）

Munin 默认零额外依赖、纯本地 SQLite FTS5 开箱即用。启用 `[embedding]` 后，`recall` 会在同一个单文件 `munin.db` 中自动融合 **FTS5（带 Exact-Lane 精确代码符号保底）** + **`events_vec`** + **`sessions_vec`**；若本地向量服务离线，会在 `1.5s` 内自动熔断降级为纯 FTS5，绝不阻塞主对话。

推荐安装可选 `numpy` 加速包（数万条向量毫秒级扫描）：

```bash
uv pip install -e ".[vec]"
```

### macOS（Apple Silicon — 原生 MLX，推荐）

在 Apple Silicon 上使用 **Rapid-MLX** 原生运行 **EmbeddingGemma 2**（8,192 token 窗口、BF16 满血 `1.52 GB`，提供标准 OpenAI `/v1/embeddings` 接口）：

```bash
# 方式 A：Rapid-MLX（原生 Apple Silicon MLX，uvx 一行拉起）
uvx --python 3.12 rapid-mlx serve \
  --embedding-model embeddinggemma-2-bf16 \
  --host 127.0.0.1 --port 11435

# 方式 B：Ollama
ollama pull embeddinggemma-2
```

在 `<canonical_repo>/config.toml`（或 `~/.config/munin/config.toml`）中加入：

```toml
[embedding]
enabled = true
base_url = "http://127.0.0.1:11435/v1"       # Ollama 请改为 http://127.0.0.1:11434/v1
model = "mlx-community/embeddinggemma-2-bf16" # Ollama 请改为 "embeddinggemma-2"
dimensions = 512                              # MRL 截断至 512 维 + L2 归一化
query_prefix = "task: search result | query: "
doc_prefix = "title: none | text: "
query_timeout_seconds = 1.5
batch_size = 32
min_similarity = 0.71                         # 针对 EmbeddingGemma 2 (512d) 实测校准；更换模型时请按余弦底噪调整
```

### Windows / Linux（无独立显卡 CPU 机器同样可用 — Ollama / `llama.cpp`）

适配无独显办公本（如 12 代 Intel i7 + 32 GB 内存）：

```powershell
# 方式 A：Ollama（Windows PowerShell / Linux，开箱即用）
ollama pull embeddinggemma-2
# 默认自动监听 http://127.0.0.1:11434/v1/embeddings

# 方式 B：llama.cpp（x86_64 纯 CPU 推荐 Q8_0 量化 GGUF）
llama-server -m embeddinggemma-2-q8_0.gguf --embeddings --host 127.0.0.1 --port 11435 -t 8
```

```toml
[embedding]
enabled = true
base_url = "http://127.0.0.1:11434/v1"   # Ollama 默认端口（llama-server 改为 11435）
model = "embeddinggemma-2"
dimensions = 512
query_prefix = "task: search result | query: "
doc_prefix = "title: none | text: "
query_timeout_seconds = 1.5
batch_size = 16                          # 纯 CPU 建议用较小批大小以控制内存
```

### 一次性增量回填历史数据（支持断点续跑与限时）

```bash
# 从最新对话开始分批回填，每批提交，随时 Ctrl+C 下次自动续跑
uv run munin index-vec --data-dir ~/.local/share/munin --canonical-repo ~/munin-memory --max-seconds 300
```

启用后，每晚定时 `munin sleep` 也会在 Phase 2 合并完成后自动增量回填新增向量。

---

### 本地验证与公开基准评测

全量第三方公开基准实测数据见 **[BENCHMARKS.md](./BENCHMARKS.md)**（全量 **LongMemEval-S** 500/500、全量 **LoCoMo** 10 段对话 1,540+446 题、全量 **Continual Learning Bench** `schema_drift` 40/40 × 3 组）。

```bash
uv run ruff check src tests
uv run mypy
uv run pytest -v
uv run munin eval-poisoning
```

---

## 开源协议

[MIT](./LICENSE)
