import asyncio
import re
from pathlib import Path

from pydantic import BaseModel

from core.tools import DEFAULT_MAX_OUTPUT_CHARS, BaseTool, ToolExecutor
from diagnosis import tools as diagnosis_tools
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


def _file_diff(path: str, body: list[str]) -> str:
    return "\n".join(
        [
            f"diff --git a/{path} b/{path}",
            f"--- a/{path}",
            f"+++ b/{path}",
            f"@@ -1 +1,{len(body)} @@",
            *body,
        ]
    )


async def _git_diff(tmp_path: Path, **arguments):
    executor = ToolExecutor(build_diagnosis_tools(tmp_path))
    return await executor.execute(
        ToolCall(id="d", name="get_git_diff", arguments=arguments)
    )


async def test_large_diff_middle_is_reachable(tmp_path: Path):
    """回归：大 diff 先给文件列表，再按 path 读到中间文件，全程不触发首尾截断"""
    noise = [f"+noise line {i}" for i in range(300)]
    diff = "\n".join(
        [
            _file_diff("src/first.py", noise),
            _file_diff("src/middle.py", ["-old", "+ROOT_CAUSE", "+++ b/fake.py"]),
            _file_diff("src/last.py", noise),
        ]
    )
    (tmp_path / "git.diff").write_text(diff + "\n", encoding="utf-8")

    overview = await _git_diff(tmp_path)
    assert overview.is_error is False
    assert "3 个文件" in overview.content
    assert "第 305-311 行 +2 -1 src/middle.py" in overview.content

    middle = await _git_diff(tmp_path, path="middle.py")
    assert "+ROOT_CAUSE" in middle.content
    assert "noise" not in middle.content
    assert "未读完" not in middle.content

    missing = await _git_diff(tmp_path, path="src/nope.py")
    assert missing.is_error is True and "没有文件" in missing.content
    outside = await _git_diff(tmp_path, path="src/middle.py", start_line=900)
    assert outside.is_error is True and "305-311" in outside.content


async def test_following_diff_hints_reads_every_line(tmp_path: Path):
    """测：照着“未读完”提示一直读，能不重不漏拼回完整 diff（含特殊换行符）"""
    body = [f"+line {i} " + "x" * (i % 90) for i in range(400)]
    body[200] = "+form\x0cfeed\u2028separator"
    diff = _file_diff("src/big.py", body)
    (tmp_path / "git.diff").write_text(diff + "\n", encoding="utf-8")

    collected: list[str] = []
    arguments: dict = {"path": "src/big.py"}
    for _ in range(50):
        res = await _git_diff(tmp_path, **arguments)
        assert res.is_error is False
        assert len(res.content) <= DEFAULT_MAX_OUTPUT_CHARS
        assert "请缩小查询范围" not in res.content
        lines = res.content.split("\n")
        hint = re.search(r"start_line=(\d+)", lines[1])
        collected += lines[2:] if hint else lines[1:]
        if not hint:
            break
        arguments = {"start_line": int(hint[1])}
    assert "\n".join(collected) == diff


async def test_oversized_diff_line_and_overview_still_make_progress(tmp_path: Path):
    """测：单行超长（压缩文件）或文件极多时，仍受长度限制且能继续往后读"""
    diff = _file_diff("dist/app.min.js", ["+" + "a" * 9000, "+AFTER"])
    (tmp_path / "git.diff").write_text(diff, encoding="utf-8")
    long_line = await _git_diff(tmp_path, start_line=5)
    assert "本行过长" in long_line.content and "start_line=6" in long_line.content
    assert "+AFTER" in (await _git_diff(tmp_path, start_line=6)).content

    many = "\n".join(_file_diff(f"src/module_{i}/file.py", ["+x"]) for i in range(300))
    (tmp_path / "git.diff").write_text(many, encoding="utf-8")
    overview = await _git_diff(tmp_path)
    assert len(overview.content) <= DEFAULT_MAX_OUTPUT_CHARS
    assert "个文件未列出" in overview.content


async def test_malformed_diff_arguments_are_rejected(tmp_path: Path):
    """测：参数全部可选时，残缺 JSON 仍要报错回喂，不能当成无参数调用"""
    (tmp_path / "git.diff").write_text(_file_diff("a.py", ["+x"]), encoding="utf-8")
    res = await _git_diff(tmp_path, __invalid_json__='{"path": "a')
    assert res.is_error is True and "Invalid arguments" in res.content


async def _log_tool(tmp_path: Path, name: str, **arguments):
    executor = ToolExecutor(build_diagnosis_tools(tmp_path))
    return await executor.execute(ToolCall(id="l", name=name, arguments=arguments))


async def test_log_slice_never_hides_lines_silently(tmp_path: Path):
    """回归：真实日志行较长，读 150 行时不能丢掉中间的行，照提示应能连续读完"""
    lines = [f"2026-05-08T03:25:36Z step {i} " + "x" * 90 for i in range(1, 151)]
    (tmp_path / "ci.log").write_text("\n".join(lines), encoding="utf-8")

    seen: list[int] = []
    start = 1
    while start:
        res = await _log_tool(tmp_path, "read_log_slice", start_line=start, end_line=150)
        assert res.is_error is False
        assert len(res.content) <= DEFAULT_MAX_OUTPUT_CHARS
        assert "请缩小查询范围" not in res.content
        seen += [int(n) for n in re.findall(r"^L(\d+): ", res.content, re.MULTILINE)]
        hint = re.search(r"start_line=(\d+)\]$", res.content)
        start = int(hint[1]) if hint else 0
    assert seen == list(range(1, 151))


async def test_search_reports_total_and_can_continue(tmp_path: Path):
    """回归：命中很多时给出总数，并能用 start_line 看到后面的命中"""
    lines = [f"error number {i} " + "y" * 200 for i in range(1, 201)]
    (tmp_path / "ci.log").write_text("\n".join(lines), encoding="utf-8")
    first = await _log_tool(tmp_path, "search_log", pattern="error", max_matches=100)
    assert "共 200 行命中" in first.content
    assert "请缩小查询范围" not in first.content
    shown = re.findall(r"^L(\d+): ", first.content, re.MULTILINE)
    assert f"start_line={int(shown[-1]) + 1}" in first.content

    last = await _log_tool(tmp_path, "search_log", pattern="error", start_line=200)
    assert last.content.startswith("L200: ") and "共" not in last.content


async def test_huge_single_line_is_searched_quickly_and_clipped(tmp_path: Path):
    """回归：十几万字符的单行不能拖垮搜索，也不能挤掉其他命中；命中位置要可见"""
    huge = "z" * 90_000 + " FATAL_HERE " + "z" * 90_000
    (tmp_path / "ci.log").write_text(f"{huge}\nFATAL_HERE again", encoding="utf-8")
    res = await _log_tool(tmp_path, "search_log", pattern=".*FATAL_HERE")
    assert "L1: " in res.content and " FATAL_HERE " in res.content.splitlines()[0]
    assert "L2: FATAL_HERE again" in res.content

    miss = await _log_tool(tmp_path, "search_log", pattern="(?i).*not_there")
    assert miss.content == "No matches found."
    assert miss.duration_ms < 5000  # 不分窗口时约 10 秒以上


async def test_search_timeout_is_reported_not_hidden(tmp_path: Path, monkeypatch):
    """测：搜索超时要说明只搜到哪一行，不能谎报“没有命中”"""
    (tmp_path / "ci.log").write_text("a\nb\nneedle", encoding="utf-8")
    monkeypatch.setattr(diagnosis_tools, "MAX_SEARCH_SECONDS", -1.0)
    res = await _log_tool(tmp_path, "search_log", pattern="needle")
    assert "搜索超时" in res.content and "start_line=1" in res.content


async def test_leading_wildcard_keeps_same_hits(tmp_path: Path):
    """测：去掉开头的 .* 不改变命中的行"""
    (tmp_path / "ci.log").write_text("foo\nbar\nxx foo\n", encoding="utf-8")
    for pattern in ("foo", ".*foo", "(?i).*FOO", ".*?foo.*"):
        res = await _log_tool(tmp_path, "search_log", pattern=pattern)
        assert re.findall(r"^L(\d+)", res.content, re.MULTILINE) == ["1", "3"], pattern
    everything = await _log_tool(tmp_path, "search_log", pattern=".*")
    assert everything.content.count("L") == 3
