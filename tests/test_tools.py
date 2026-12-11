import asyncio
from pathlib import Path

from pydantic import BaseModel

from core.tools import BaseTool, ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.types import ToolCall

CASE_01_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "case_01_timezone_bug"


class _EmptyArgs(BaseModel):
    pass


class _SlowTool(BaseTool):
    name = "slow_tool"
    description = "用于测试超时熔断的慢工具"
    args_schema = _EmptyArgs
    timeout_sec = 0.05

    async def execute(self, args: _EmptyArgs) -> str:
        await asyncio.sleep(0.5)
        return "should never return"


class _NoisyTool(BaseTool):
    name = "noisy_tool"
    description = "用于测试超长输出截断的工具"
    args_schema = _EmptyArgs

    async def execute(self, args: _EmptyArgs) -> str:
        return "A" * 250 + "B" * 250


async def test_diagnosis_tools_happy_path():
    """测：4 个 CI 只读工具在 case_01 上都能正常取证并输出标准 JSON Schema"""
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    assert len(executor.schemas) == 4

    report = await executor.execute(
        ToolCall(id="c1", name="read_test_report", arguments={})
    )
    assert report.is_error is False
    assert "test_invoice_created_at_utc" in report.content

    hits = await executor.execute(
        ToolCall(id="c2", name="search_log", arguments={"pattern": "TZ=|WARNING"})
    )
    assert hits.is_error is False
    assert "L2:" in hits.content and "TZ=Asia/Shanghai" in hits.content
    assert "L22:" in hits.content and "Naive datetime" in hits.content

    log_slice = await executor.execute(
        ToolCall(id="c3", name="read_log_slice", arguments={"start_line": 17, "end_line": 22})
    )
    assert log_slice.is_error is False
    assert "L18:" in log_slice.content and "AssertionError" in log_slice.content

    diff = await executor.execute(
        ToolCall(id="c4", name="get_git_diff", arguments={})
    )
    assert diff.is_error is False
    assert "datetime.now(timezone.utc)" in diff.content


async def test_unknown_tool_returns_error_observation():
    """测：调用不存在的工具不会抛异常，而是返回 is_error=True"""
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    res = await executor.execute(
        ToolCall(id="c1", name="delete_everything", arguments={})
    )
    assert res.is_error is True
    assert res.tool_call_id == "c1"
    assert "Unknown tool" in res.content


async def test_invalid_args_returns_validation_error_observation():
    """测：非法参数被 Pydantic 拦截并转成可读错误回喂给模型"""
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    res = await executor.execute(
        ToolCall(id="c2", name="read_log_slice", arguments={"start_line": 0, "end_line": 10})
    )
    assert res.is_error is True
    assert "Invalid arguments" in res.content


async def test_slice_limit_and_invalid_range_return_error_observation():
    """测：单次超过 150 行或 start > end 被拦截，防止撑爆上下文"""
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))

    too_wide = await executor.execute(
        ToolCall(id="c3", name="read_log_slice", arguments={"start_line": 1, "end_line": 200})
    )
    assert too_wide.is_error is True
    assert "150" in too_wide.content

    bad_range = await executor.execute(
        ToolCall(id="c4", name="read_log_slice", arguments={"start_line": 20, "end_line": 10})
    )
    assert bad_range.is_error is True
    assert "must be >=" in bad_range.content


async def test_timeout_returns_error_observation():
    """测：工具超时被 asyncio.wait_for 熔断，返回 is_error=True"""
    executor = ToolExecutor([_SlowTool()])
    res = await executor.execute(ToolCall(id="c5", name="slow_tool", arguments={}))
    assert res.is_error is True
    assert "timed out" in res.content


async def test_output_truncation_respects_max_chars():
    """测：超长输出按比例截断，保留首尾并给出正数的省略字符提示"""
    executor = ToolExecutor([_NoisyTool()], max_output_chars=100)
    res = await executor.execute(ToolCall(id="c6", name="noisy_tool", arguments={}))
    assert res.is_error is False
    assert res.content.startswith("A" * 50)
    assert res.content.endswith("B" * 37)
    assert "已省略 413 字符" in res.content
