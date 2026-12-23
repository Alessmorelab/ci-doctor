# ci-doctor

基于 [Pi Coding Agent](https://github.com/earendil-works/pi) 核心架构思想、**纯 Python 零重型框架手写**的 **CI 失败诊断 Agent 运行时与对照评测系统**。

> 不引入 LangChain / LangGraph / CrewAI，从零亲手实现流式多厂商模型适配、异步 `AgentLoop`（支持中断 / Steering / 错误自愈）、Append-only 树形 JSONL 会话管理、安全上下文压缩（Compaction）、多 Job 并行 Subagent 扇出，以及「固定工作流 vs 自主 Agent」的自动化量化评测闭环。

---

## 一、四层严格解耦架构（对标 Pi 分层）

依赖严格单向向下：`cli / evals` → `diagnosis` → `core` → `llm`。`core/` 运行时内核不耦合任何 CI 业务或终端打印，只通过 `AsyncIterator[AgentEvent]` 向外发射结构化事件。

```text
Layer 4 · 消费与展示层   src/cli.py · evals/{runner.py, logdx.py} · trace-viewer.html
                            │  消费标准事件流 AsyncIterator[AgentEvent] / events.jsonl
Layer 3 · 业务与编排层   src/diagnosis/{tools.py, workflow.py, orchestrator.py, github_adapter.py}
                            │  4 个只读工具 · 固定工作流基线 · 多 Job 并行 Subagent 扇出
Layer 2 · 通用运行时内核 src/core/{loop.py, events.py, tools.py, session.py, compaction.py}
                            │  对标 pi-agent-core + SessionManager + Compaction
Layer 1 · 模型流式适配层 src/llm/{types.py, provider.py, mock.py}
                               对标 pi-ai（OpenAI 兼容流式分片拼装 + 脚本化假模型）
```

### 与 Pi 源码的精确映射

| 本项目模块 | 对标 Pi 源码模块 | 实现的核心原理 |
|---|---|---|
| `src/llm/provider.py` | `packages/ai` (`pi-ai`) | 按 `index` 缓冲区增量拼装流式碎片化 `tool_calls` JSON；残缺 JSON 降级防崩溃；`stream_options.include_usage` 收集真实 Token |
| `src/core/loop.py` | `packages/agent/src/agent-loop.ts` | 异步事件循环、WAL 预写落盘、取消中止（`cancel_event`）、运行中插话改向（`steering_queue` + 补齐 `skipped` 配对）、`max_turns` / `length` 截断守卫 |
| `src/core/tools.py` | Tool Execution Wrapper | **错误即观测（Error-as-Observation）**：Pydantic 参数校验、超时熔断、按比例首尾截断，全部错误转 `is_error=True` 回喂模型自愈 |
| `src/core/session.py` | `SessionManager` | **Append-only 树形 JSONL（`id / parent_id / leaf_id`）**：文件永不原地修改，O(1) `checkout()` 零拷贝切分支，`--resume` 断点恢复并绑定原样本防串台 |
| `src/core/compaction.py` | `Compaction` | 滚动摘要压缩 + 安全切分红线（绝不把 `assistant(tool_calls)` 与 `tool(tool_result)` 从中间切开）+ 原子提交（取消/截断绝不落盘半截摘要） |

---

## 二、真实模型对照评测：Fixed Workflow vs Autonomous Agent

使用阿里云百炼 **`qwen4-max`**，在同一组离线 CI 失败样本和相同输出约束下，对比：
- **Fixed Workflow**（`src/diagnosis/workflow.py`）：固定 1 轮调用，写死读取 `test_report.json` + 日志末尾 80 行 + `git.diff`；
- **Autonomous Agent**（`src/core/loop.py`）：自主组合 `read_test_report`、`search_log`、`read_log_slice`（单次最多 150 行，超长自动分页）、`get_git_diff`（大 diff 先列文件，再按文件或行号分段读）渐进取证。

| Fixture | Mode | Root Cause | Evidence Hits | Hit Rate | Turns | Tools | Latency (ms) | Total Tokens | Missing Evidence |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `case_01_timezone_bug` | workflow | ✓ | 4/4 | 100% | 1 | 0 | 37,871 | 4,428 | — |
| `case_01_timezone_bug` | **agent** | ✓ | **4/4** | **100%** | 4 | 5 | 19,430 | 8,090 | — |
| `case_02_noisy_log_oom` | workflow | ✓ | 4/5 | 80% | 1 | 0 | 52,470 | 8,028 | `ci.log:1` |
| `case_02_noisy_log_oom` | **agent** | ✓ | **5/5** | **100%** | 4 | 5 | 36,068 | 12,199 | — |
| `case_03_buried_middle_error` | workflow | ✓ | 1/4 | 25% | 1 | 0 | 41,867 | 6,174 | `ci.log:165, ci.log:166, ci.log:167` |
| `case_03_buried_middle_error` | **agent** | ✓ | **4/4** | **100%** | 4 | 5 | 21,067 | 8,733 | — |

> 2026-12-23 实测，每个样本只跑 1 次，三个样本并行执行；样本少且没有重复，数字只能看趋势。所有回答都正常结束，且没有引用未读过的日志行。

现在的打分规则（`evals/runner.py`）：
- **证据命中**：引用必须指向 `ci.log`，且该行确实出现在模型读过的材料里。
- **根因**：结论部分必须覆盖 `ground_truth.json` 中 `root_cause_concepts` 的每组概念。这是可复现的关键词判定，不理解语义。
- **引用了未读过的行**：单独列出，用于发现编造的行号。
- 两种模式的原始答案和 `results.json` 都会存入 `runs/eval-*/`，规则变化后可以离线重算。

### 公开基准：LogDx-CI

上面的 3 个样本是自制的，而且只看 diff 就能猜中根因。因此另外接入公开基准 [LogDx-CI](https://github.com/eyuansu62/LogDx)：35 个真实 GitHub Actions 失败日志（最大 12.8 MB），**没有 diff**，只能靠读日志定位。`evals/logdx.py` 固定数据版本并逐文件校验哈希，直接调用官方打分器，指标为 `diagnosis_score_v1_1`（0–1）。

`qwen4-max` 在全部 35 个样本上的结果（2026-12-23，每个样本 1 次，[逐样本成绩](evals/logdx_report.md)）：

| 样本分组 | 样本数 | Agent | Workflow（末尾 200 行） | 官方 Agent 基线 |
|---|---:|---:|---:|---:|
| **全部** | 35 | **0.740** | 0.642 | 0.688 |
| 日志末尾能看到至少一半关键行 | 23 | 0.777 | 0.782 | 0.754 |
| 日志末尾看不到多数关键行 | 12 | **0.670** | 0.375 | 0.562 |
| 平均 Token | 35 | 40,947 | 14,323 | — |

- **Agent 的优势集中在报错不在末尾的日志**：这 12 个样本上领先 0.30；其余 23 个样本两者打平，Agent 的 Token 用量却是 Workflow 的 2.2 倍。全量平均领先 0.098（配对自助法 95% 区间 0.011–0.185）。分组是看到结果后做的，只作解释用。
- **不能说超过官方基线**：差 0.052，95% 区间 −0.024 到 0.130，包含 0。条件也不同：官方用 Claude Sonnet 4.6、最多 5 轮；这里最多 10 轮，有 15 个样本超过 5 轮。
- **已知失败**：`airflow-precommit-tsc` 已读到全部关键行，但 10 轮用完仍未作答，记 0 分。此后已改为最后一轮停用工具并强制作答（见第三节），上表是修复前的成绩，未重算；`jest-nextjs` 把 git 目录归属权限问题误判成 Jest 配置问题。
- **官方打分会误伤**：它按子串匹配禁用说法，不识别否定句。Agent 的 3 个“自信但错误”（`dependabot-cargo`、`spring-boot-checkformat`、`cpython-tcl`）都是因为写了 “not a … test failure” 之类的排除说明，根因其实正确。这里保留官方原始分数，未作修正。
- 标准答案由 AI 起草、作者一人核对；单次运行有波动，重复跑过的 5 个样本中，Agent 有 1 个、Workflow 有 4 个分数发生变化。

### 关键架构结论（什么时候该用 Agent / 什么时候该用编排）
1. **中段埋藏报错（`case_03`，515 行日志，报错埋在 L165–L167、尾部有 340 行覆盖率与清理噪音）**：固定截尾工作流的证据命中率只有 **25%**，自主 Agent 凭「先正则搜行号、再切片精读」达到 **100%**，Token 多用 **41%**。但两者都判对了根因：这个样本只看 diff 就能推出原因，Agent 的优势在于**给出可核对的日志证据**，而不是结论更准。
2. **短日志或尾部报错（`case_01` / `case_02`）**：固定工作流同样判对根因，Token 少用 **34%–45%**，只在 `case_02` 漏掉日志开头的内存上限配置——说明工程落地不应盲目把一切塞进 Agent，简单确定性场景优先用 Workflow。
3. **克制的多 Agent 编排边界（`src/diagnosis/orchestrator.py`）**：坚决不做把单次排查强拆成「读日志 Agent → 搜代码 Agent → 总结 Agent」的负优化流水线；仅在**同一次提交挂了多个彼此独立的 CI Job** 时，用 `asyncio.gather` 并行扇出上下文隔离的只读 Subagent，再由主控汇总精炼结论。

---

## 三、运行时健壮性加固（通过边界审查与回归测试锁定）

针对 Agent 运行时高频线上隐患，在 `tests/test_hardening.py` 等测试中用确定性用例锁定了 6 条边界：
1. **WAL 预写落盘顺序**：工具执行完后先写入 `session.jsonl` 再 `yield ToolExecutionEndEvent`，防止消费端中途关闭异步迭代器导致 `assistant(tool_calls)` 缺少对应的 `tool_result`。
2. **Compaction 原子提交**：仅当摘要流完整正常结束（`finish_reason == "stop"` 且未取消）时才追加 `CompactionEntry`，杜绝半截摘要覆盖关键证据。
3. **不完整输出拦截**：输出触及上限（`length`）、被内容审核截断（`content_filter`），或流结束时缺少可识别的结束原因（`incomplete`）时，不发射残缺工具调用、不误标为 `completed`，也不会发布到 PR。
4. **工具输出不静默丢内容**：日志切片、搜索和 diff 都按完整行分页，超出长度时说明停在哪一行、如何继续；超长单行只展示命中位置附近，搜索最多运行约 5 秒并如实报告进度。
5. **轮数用尽前必须作答**：最后一轮停用工具，要求模型仅凭已有证据给出结论并说明不确定之处，结果标记 `hit_turn_limit`，CLI 和 PR 评论会提示结论可能不完整。真实模型压到 2–4 轮的 6 次运行全部正常作答；`airflow` 样本压到 4 轮得 0.56（修复前 10 轮得 0）。
6. **`--resume` 样本亲和校验**：会话头部写入 `SessionHeaderEntry(fixture=...)`，恢复时自动沿用原样本，若误传不同 `--fixture` 则拒绝串样本恢复。

---

## 四、快速上手

### 1. 安装依赖与跑全量离线单测（0 API Key 即可跑通）
```bash
uv sync
uv run pytest -v
```

### 2. 配置模型 API（默认兼容阿里云百炼 DashScope，也支持 DeepSeek / OpenAI）
```bash
cp .env.example .env
# 编辑 .env 填入你的 DASHSCOPE_API_KEY（或 LLM_API_KEY）与 LLM_MODEL
```

### 3. 运行单样本诊断 CLI（支持自动压缩与断点续聊）
```bash
# 运行基础时区回归样本
uv run python src/cli.py --fixture fixtures/case_01_timezone_bug

# 运行 423 行 OOM 噪音日志样本，并开启阈值 1800 的自动 Compaction
uv run python src/cli.py --fixture fixtures/case_02_noisy_log_oom --compact-threshold 1800

# 从已保存的 session.jsonl 断点恢复并继续追问（自动沿用原绑定样本）
uv run python src/cli.py --resume runs/run-xxxx/session.jsonl --task "给出最小修复代码 diff"
```

### 4. 诊断 GitHub Actions 失败并预览 PR 评论

在终端或本地 `.env` 配置模型密钥和 `GITHUB_TOKEN`。将下面的仓库、Run ID 和 PR 编号替换成自己的值。

```bash
uv run python src/cli.py \
  --github-run-url https://github.com/OWNER/REPO/actions/runs/123 \
  --repo OWNER/REPO --compact-threshold 12000 \
  --post-pr-comment 7 --dry-run
```

- `--dry-run` 仍会读取 GitHub 并调用模型，只预览评论。去掉它会创建或更新当前账号的诊断评论。只需要诊断时，省略最后一行的两个参数。
- 失败 Job 的元数据、日志和 diff 保存在 `runs/<run_id>/fixture/`。模型可通过四个只读工具获取其中的片段。启用前请确认这些内容可以发送给所选模型服务，避免在构建输出或代码中写入密钥。
- 仓库的 `CI` 工作流在推送和 PR 时运行测试。为 Actions 配置 `DASHSCOPE_API_KEY` 或 `LLM_API_KEY` Secret 后，`CI Doctor` 会在 CI 失败时自动诊断。可通过仓库变量 `LLM_BASE_URL`、`LLM_MODEL` 指定服务和模型。两项密钥都未配置时会跳过诊断。
- 也可在默认分支手动运行 `CI Doctor`，输入本仓库失败 Run 的完整 URL。诊断结果写入 Actions 任务摘要。仅在能唯一确认仍指向失败提交的开放 PR 时自动更新评论，否则使用提交 diff 并跳过评论。
- **真实线上验证案例**：[PR #1 自动诊断评论](https://github.com/Alessmorelab/ci-doctor/pull/1#issuecomment-7672907893)（故意破坏 `TokenUsage.total_tokens` 触发真实 CI 失败，`CI Doctor` 38 秒内自动定位 `src/llm/types.py` 根因并引用 4 个失败用例精确行号，同时验证了 `concurrency` 串行化与 `<!-- ci-doctor:pr-triage -->` 原地更新防刷屏）。

### 5. 一键跑 Workflow vs Agent 对照评测 & 可视化回放 Trace
```bash
# 批量跑全部样本并生成 Markdown 对比报表与 Agent Trace
uv run python evals/runner.py

# 公开基准 LogDx-CI：默认 5 个样本，--all 跑全部 35 个，--prepare 只下载并校验数据（约 40 MB）
uv run python evals/logdx.py

# 串行 vs 并行多 Job Subagent 扇出对比实验
uv run python src/diagnosis/orchestrator.py --mode compare

# 打开零依赖单页 Trace 回放面板，把任意 runs/.../events.jsonl 拖入浏览器即可查看
open trace-viewer.html
```
