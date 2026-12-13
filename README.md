# ci-doctor

基于 [Pi Coding Agent](https://github.com/earendil-works/pi) 核心架构思想、**纯 Python 零重型框架手写**的 **CI 失败诊断 Agent 运行时与对照评测系统**。

> 不引入 LangChain / LangGraph / CrewAI，从零亲手实现流式多厂商模型适配、异步 `AgentLoop`（支持中断 / Steering / 错误自愈）、Append-only 树形 JSONL 会话管理、安全上下文压缩（Compaction）、多 Job 并行 Subagent 扇出，以及「固定工作流 vs 自主 Agent」的自动化量化评测闭环。

---

## 一、四层严格解耦架构（对标 Pi 分层）

依赖严格单向向下：`cli / evals` → `diagnosis` → `core` → `llm`。`core/` 运行时内核不耦合任何 CI 业务或终端打印，只通过 `AsyncIterator[AgentEvent]` 向外发射结构化事件。

```text
Layer 4 · 消费与展示层   src/cli.py · evals/runner.py · trace-viewer.html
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
- **Autonomous Agent**（`src/core/loop.py`）：自主组合 `read_test_report`、`search_log`、`read_log_slice`（硬限 150 行）、`get_git_diff` 渐进取证。

| Fixture | Mode | Evidence Hits | Hit Rate | Turns | Tools | Latency (ms) | Total Tokens | Missing Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `case_01_timezone_bug` | workflow | 4/4 | 100% | 1 | 0 | 35,652 | 4,466 | — |
| `case_01_timezone_bug` | **agent** | **4/4** | **100%** | 4 | 5 | 19,609 | 7,335 | — |
| `case_02_noisy_log_oom` | workflow | 5/5 | 100% | 1 | 0 | 60,016 | 8,679 | — |
| `case_02_noisy_log_oom` | **agent** | **5/5** | **100%** | 5 | 7 | 29,813 | 14,530 | — |
| `case_03_buried_middle_error` | workflow | 1/4 | **25%** | 1 | 0 | 40,778 | 6,358 | `ci.log:165, ci.log:166, ci.log:167` |
| `case_03_buried_middle_error` | **agent** | **4/4** | **100%** | 4 | 5 | 19,531 | 8,059 | — |

### 关键架构结论（什么时候该用 Agent / 什么时候该用编排）
1. **中段埋藏报错（`case_03`，515 行日志，报错埋在 L165–L167、尾部有 340 行覆盖率与清理噪音）**：固定截尾工作流命中率崩至 **25%**，自主 Agent 凭「先正则搜行号、再切片精读」保持 **100% 命中率**，Token 仅增加 **+26.8%**。
2. **短日志或尾部报错（`case_01` / `case_02`）**：固定工作流同样 100% 命中且节省约 **40% Token**——说明工程落地不应盲目把一切塞进 Agent，简单确定性场景优先用 Workflow。
3. **克制的多 Agent 编排边界（`src/diagnosis/orchestrator.py`）**：坚决不做把单次排查强拆成「读日志 Agent → 搜代码 Agent → 总结 Agent」的负优化流水线；仅在**同一次提交挂了多个彼此独立的 CI Job** 时，用 `asyncio.gather` 并行扇出上下文隔离的只读 Subagent，再由主控汇总精炼结论。

---

## 三、运行时健壮性加固（通过边界审查与回归测试锁定）

针对 Agent 运行时高频线上隐患，在 `tests/test_hardening.py` 中用确定性测试锁定了 4 条边界：
1. **WAL 预写落盘顺序**：工具执行完后先写入 `session.jsonl` 再 `yield ToolExecutionEndEvent`，防止消费端中途关闭异步迭代器导致 `assistant(tool_calls)` 缺少对应的 `tool_result`。
2. **Compaction 原子提交**：仅当摘要流完整正常结束（`finish_reason == "stop"` 且未取消）时才追加 `CompactionEntry`，杜绝半截摘要覆盖关键证据。
3. **`finish_reason == "length"` 截断拦截**：输出触及上限时不发射残缺工具调用、不误标为 `completed`，而是安全退出为 `stop_reason="max_output_tokens"`。
4. **`--resume` 样本亲和校验**：会话头部写入 `SessionHeaderEntry(fixture=...)`，恢复时自动沿用原样本，若误传不同 `--fixture` 则拒绝串样本恢复。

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

# 串行 vs 并行多 Job Subagent 扇出对比实验
uv run python src/diagnosis/orchestrator.py --mode compare

# 打开零依赖单页 Trace 回放面板，把任意 runs/.../events.jsonl 拖入浏览器即可查看
open trace-viewer.html
```
