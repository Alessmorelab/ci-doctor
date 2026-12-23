import time
from pathlib import Path

from pydantic import BaseModel

from llm.provider import LLMProvider
from llm.types import FinishReason, Message, StreamDone, TextDelta, TokenUsage, UsageUpdate

WORKFLOW_SYSTEM_PROMPT = """你是一名资深后端与 CI 故障诊断工程师。
下面会一次性提供测试报告、CI 日志末尾片段和本次 git diff。请仅基于给定材料输出：
1. **根本原因**（精确到文件与改动逻辑）
2. **关键证据**（引用具体文件名与行号，如 ci.log:L2；若材料中缺失日志行号证据，请明确说明缺失，切勿编造）
3. **修复建议与验证方法**
"""


class FixedWorkflowResult(BaseModel):
    """固定工作流基线的单次运行结果（用于与自主 Agent 做公平对照评测）。"""

    fixture: str
    output_text: str
    usage: TokenUsage
    duration_ms: int
    turns: int = 1
    tool_calls: int = 0
    tail_lines_included: int = 80
    finish_reason: FinishReason = "stop"


def read_tail_lines_with_numbers(log_path: Path, tail_lines: int = 80) -> str:
    """固定工作流的典型做法：只截取日志末尾 N 行，带上原始 1-based 行号。"""
    if not log_path.exists():
        return "(ci.log missing)"
    all_lines = log_path.read_text(encoding="utf-8").splitlines()
    total = len(all_lines)
    start_idx = max(0, total - tail_lines)
    numbered = [
        f"L{idx + 1}: {all_lines[idx]}" for idx in range(start_idx, total)
    ]
    header = (
        f"[Showing last {len(numbered)} of {total} lines "
        f"(L{start_idx + 1}..L{total})]"
    )
    return header + "\n" + "\n".join(numbered)


async def run_fixed_workflow(
    fixture_dir: Path,
    provider: LLMProvider,
    *,
    tail_lines: int = 80,
    task: str = "请诊断这次 CI 构建失败的根本原因，给出带行号的证据和修复建议。",
) -> FixedWorkflowResult:
    """确定性固定工作流基线（对照组）：

    写死 3 步取证（测试报告 + 日志末尾 N 行 + git diff）→ 单次调用 LLM 总结（tools=[]）。
    用于和自主选工具的 AgentLoop 对比：
    - 优点：固定 1 轮调用、延迟低、Token 可预期；
    - 致命盲区：当真实报错埋在超长日志中段、末尾全是清理噪音时（如 case_03），会漏掉关键证据。
    """
    start = time.perf_counter()

    report_path = fixture_dir / "test_report.json"
    diff_path = fixture_dir / "git.diff"
    log_path = fixture_dir / "ci.log"

    report_text = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else "(test_report.json missing)"
    )
    diff_text = (
        diff_path.read_text(encoding="utf-8")
        if diff_path.exists()
        else "(git.diff missing)"
    )
    log_tail = read_tail_lines_with_numbers(log_path, tail_lines=tail_lines)

    user_prompt = (
        f"任务：{task}\n\n"
        f"=== test_report.json ===\n{report_text}\n\n"
        f"=== ci.log (tail {tail_lines} lines) ===\n{log_tail}\n\n"
        f"=== git.diff ===\n{diff_text}\n"
    )

    messages = [
        Message(role="system", content=WORKFLOW_SYSTEM_PROMPT),
        Message(role="user", content=user_prompt),
    ]

    text_parts: list[str] = []
    usage = TokenUsage()
    finish_reason: FinishReason = "incomplete"
    async for chunk in provider.stream(messages=messages, tools=[]):
        if isinstance(chunk, TextDelta):
            text_parts.append(chunk.delta)
        elif isinstance(chunk, UsageUpdate):
            usage = chunk.usage
        elif isinstance(chunk, StreamDone):
            finish_reason = chunk.finish_reason

    duration_ms = int((time.perf_counter() - start) * 1000)
    return FixedWorkflowResult(
        fixture=fixture_dir.name,
        output_text="".join(text_parts),
        usage=usage,
        duration_ms=duration_ms,
        tail_lines_included=tail_lines,
        finish_reason=finish_reason,
    )
