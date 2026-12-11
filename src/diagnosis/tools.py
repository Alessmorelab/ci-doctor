import re
from pathlib import Path

from pydantic import BaseModel, Field

from core.tools import BaseTool

MAX_SLICE_LINES = 150


class EmptyArgs(BaseModel):
    pass


class SearchLogArgs(BaseModel):
    pattern: str = Field(min_length=1, description="要在 ci.log 中匹配的正则表达式或关键词")
    max_matches: int = Field(default=20, ge=1, le=100, description="最多返回的匹配行数")


class ReadLogSliceArgs(BaseModel):
    start_line: int = Field(ge=1, description="起始行号（从 1 开始，包含）")
    end_line: int = Field(ge=1, description="结束行号（包含，单次最多读取 150 行）")


class ReadTestReportTool(BaseTool):
    name = "read_test_report"
    description = "读取 CI 测试报告（test_report.json），获取失败的测试用例和错误摘要。"
    args_schema = EmptyArgs

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    async def execute(self, args: EmptyArgs) -> str:
        report_path = self._fixture_dir / "test_report.json"
        if not report_path.exists():
            raise FileNotFoundError(f"test_report.json not found in {self._fixture_dir}")
        return report_path.read_text(encoding="utf-8")


class SearchLogTool(BaseTool):
    name = "search_log"
    description = "用正则表达式搜索 ci.log，返回带行号（1-based）的命中行，用于先定位再切片精读。"
    args_schema = SearchLogArgs

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    async def execute(self, args: SearchLogArgs) -> str:
        log_path = self._fixture_dir / "ci.log"
        if not log_path.exists():
            raise FileNotFoundError(f"ci.log not found in {self._fixture_dir}")

        # 非法正则会直接抛出 re.error，由外层 ToolExecutor 捕获并回喂给模型修正
        regex = re.compile(args.pattern)
        lines = log_path.read_text(encoding="utf-8").splitlines()

        matches: list[str] = []
        has_more = False
        for idx, line in enumerate(lines, start=1):
            if regex.search(line):
                if len(matches) >= args.max_matches:
                    has_more = True
                    break
                matches.append(f"L{idx}: {line}")

        if not matches:
            return "No matches found."

        if has_more:
            matches.append(
                f"... (reached max_matches={args.max_matches}; narrow your pattern or use read_log_slice)"
            )
        return "\n".join(matches)


class ReadLogSliceTool(BaseTool):
    name = "read_log_slice"
    description = "按起止行号（1-based）精读 ci.log 的片段，单次最多读取 150 行。"
    args_schema = ReadLogSliceArgs

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    async def execute(self, args: ReadLogSliceArgs) -> str:
        if args.end_line < args.start_line:
            raise ValueError(
                f"end_line ({args.end_line}) must be >= start_line ({args.start_line})"
            )
        if args.end_line - args.start_line + 1 > MAX_SLICE_LINES:
            raise ValueError(
                f"Requested slice exceeds limit of {MAX_SLICE_LINES} lines; read a smaller range."
            )

        log_path = self._fixture_dir / "ci.log"
        if not log_path.exists():
            raise FileNotFoundError(f"ci.log not found in {self._fixture_dir}")

        lines = log_path.read_text(encoding="utf-8").splitlines()
        total = len(lines)
        if args.start_line > total:
            raise ValueError(
                f"start_line ({args.start_line}) exceeds total log lines ({total})."
            )

        end = min(args.end_line, total)
        sliced = [
            f"L{line_no}: {lines[line_no - 1]}"
            for line_no in range(args.start_line, end + 1)
        ]
        return "\n".join(sliced)


class GetGitDiffTool(BaseTool):
    name = "get_git_diff"
    description = "读取本次提交的改动摘要（git.diff），用于交叉比对代码变更与 CI 报错。"
    args_schema = EmptyArgs

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    async def execute(self, args: EmptyArgs) -> str:
        diff_path = self._fixture_dir / "git.diff"
        if not diff_path.exists():
            raise FileNotFoundError(f"git.diff not found in {self._fixture_dir}")
        return diff_path.read_text(encoding="utf-8")


def build_diagnosis_tools(fixture_dir: Path) -> list[BaseTool]:
    """构建一套面向指定 CI 失败样本目录的只读诊断工具集。"""
    return [
        ReadTestReportTool(fixture_dir),
        SearchLogTool(fixture_dir),
        ReadLogSliceTool(fixture_dir),
        GetGitDiffTool(fixture_dir),
    ]
