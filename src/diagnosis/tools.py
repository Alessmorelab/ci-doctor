import re
import time
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from core.tools import DEFAULT_MAX_OUTPUT_CHARS, BaseTool

MAX_SLICE_LINES = 150
# 给分段提示留出余量，确保 ToolExecutor 不会再把正文从中间截断
MAX_BODY_CHARS = DEFAULT_MAX_OUTPUT_CHARS - 400
MAX_LOG_LINE_CHARS = 600
MATCH_CONTEXT_CHARS = 300
_SEARCH_WINDOW = 2000
_SEARCH_OVERLAP = 500
MAX_SEARCH_SECONDS = 5.0


class EmptyArgs(BaseModel):
    pass


class SearchLogArgs(BaseModel):
    pattern: str = Field(min_length=1, description="要在 ci.log 中匹配的正则表达式或关键词")
    max_matches: int = Field(default=20, ge=1, le=100, description="最多返回的匹配行数")
    start_line: int = Field(
        default=1, ge=1, description="从第几行开始搜，用于继续查看后面的命中"
    )


class ReadLogSliceArgs(BaseModel):
    start_line: int = Field(ge=1, description="起始行号（从 1 开始，包含）")
    end_line: int = Field(ge=1, description="结束行号（包含，单次最多读取 150 行）")


def _take_lines(lines: list[str], budget: int) -> list[str]:
    """从头取尽量多的完整行。单独一行就超出预算时截短它，保证每次至少前进一行。"""
    taken: list[str] = []
    for line in lines:
        if len(line) + 1 > budget:
            if taken:
                break
            keep = budget - 40
            return [f"{line[:keep]} ...（本行过长，省略 {len(line) - keep} 字符）"]
        taken.append(line)
        budget -= len(line) + 1
    return taken


def _read_log_lines(fixture_dir: Path) -> list[str]:
    log_path = fixture_dir / "ci.log"
    if not log_path.exists():
        raise FileNotFoundError(f"ci.log not found in {fixture_dir}")
    return log_path.read_text(encoding="utf-8").splitlines()


def _clip(line: str, start: int, limit: int) -> str:
    """只保留从 start 起的 limit 个字符，并注明两侧省略了多少。"""
    if len(line) <= limit:
        return line
    start = max(0, min(start, len(line) - limit))
    before, after = start, len(line) - start - limit
    return (
        (f"…（省略 {before} 字符）" if before else "")
        + line[start : start + limit]
        + (f"…（省略 {after} 字符）" if after else "")
    )


def _compile_search(pattern: str) -> re.Pattern[str]:
    """去掉开头多余的 `.*`：命中的行不变，但能避免平方级回溯，并让命中位置更准确。"""
    trimmed = re.sub(r"^((?:\(\?[aimsux]+\))?)(?:\.\*\??(?![+*?{]))+", r"\1", pattern)
    return re.compile(trimmed if re.sub(r"^\(\?[aimsux]+\)", "", trimmed) else pattern)


def _search_line(regex: re.Pattern[str], line: str) -> re.Match[str] | None:
    """真实日志有十几万字符的单行，`.*foo` 会退化成平方级耗时，因此长行分窗口搜索。"""
    if len(line) <= _SEARCH_WINDOW:
        return regex.search(line)
    for pos in range(0, len(line), _SEARCH_WINDOW - _SEARCH_OVERLAP):
        if match := regex.search(line, pos, pos + _SEARCH_WINDOW):
            return match
    return None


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
        lines = _read_log_lines(self._fixture_dir)
        # 非法正则会直接抛出 re.error，由外层 ToolExecutor 捕获并回喂给模型修正
        regex = _compile_search(args.pattern)
        # 正则是同步执行的，外层 wait_for 打断不了它，只能在行与行之间自行检查超时
        deadline = time.monotonic() + MAX_SEARCH_SECONDS
        stopped_at: int | None = None

        hits: list[tuple[int, str]] = []
        total = 0
        for idx, line in enumerate(lines[args.start_line - 1 :], start=args.start_line):
            if time.monotonic() > deadline:
                stopped_at = idx
                break
            if match := _search_line(regex, line):
                total += 1
                if len(hits) < args.max_matches:
                    # 长行只展示命中位置附近，避免一行占满全部输出
                    around = match.start() - MATCH_CONTEXT_CHARS // 3
                    clipped = _clip(line, around, MATCH_CONTEXT_CHARS)
                    hits.append((idx, f"L{idx}: {clipped}"))

        timeout_note = (
            f"[搜索超时，只搜到 L{stopped_at - 1}。请简化 pattern，"
            f"或用 start_line={stopped_at} 继续]"
            if stopped_at is not None
            else ""
        )
        if not hits:
            return timeout_note or "No matches found."

        shown = _take_lines([text for _, text in hits], MAX_BODY_CHARS)
        if len(shown) < total:
            last = hits[len(shown) - 1][0]
            shown.append(
                f"[共 {total} 行命中，仅显示前 {len(shown)} 行。请缩小 pattern，"
                f"或用 start_line={last + 1} 继续查看后面的命中]"
            )
        if timeout_note:
            shown.append(timeout_note)
        return "\n".join(shown)


class ReadLogSliceTool(BaseTool):
    name = "read_log_slice"
    description = (
        "按起止行号（1-based）精读 ci.log 的片段，单次最多读取 150 行。"
        "行较长时会提前停在完整的一行，并提示从哪里继续；请直接从最关心的行开始读。"
    )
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

        lines = _read_log_lines(self._fixture_dir)
        total = len(lines)
        if args.start_line > total:
            raise ValueError(
                f"start_line ({args.start_line}) exceeds total log lines ({total})."
            )

        end = min(args.end_line, total)
        sliced = [
            f"L{line_no}: {_clip(lines[line_no - 1], 0, MAX_LOG_LINE_CHARS)}"
            for line_no in range(args.start_line, end + 1)
        ]
        shown = _take_lines(sliced, MAX_BODY_CHARS)
        if len(shown) < len(sliced):
            last = args.start_line + len(shown) - 1
            shown.append(
                f"[输出已达长度上限，只显示到 L{last}，继续请用 start_line={last + 1}]"
            )
        return "\n".join(shown)


class GetGitDiffArgs(BaseModel):
    # 所有参数都可选，必须禁止多余字段：否则残缺 JSON 会被静默当成“无参数调用”
    model_config = ConfigDict(extra="forbid")

    path: str | None = Field(
        default=None, description="只看某个文件的改动，填概览中列出的文件路径"
    )
    start_line: int | None = Field(
        default=None, ge=1, description="从 git.diff 的第几行开始读（从 1 开始，包含）"
    )
    end_line: int | None = Field(
        default=None, ge=1, description="读到 git.diff 的第几行（包含），省略则尽量多读"
    )


class _DiffFile(NamedTuple):
    path: str
    start: int  # 在 git.diff 中的 1-based 起止行号（均包含）
    end: int
    added: int
    removed: int


def _parse_diff_files(lines: list[str]) -> list[_DiffFile]:
    """按 `diff --git` 切出每个文件的行号范围。diff 正文行必以空格、+、-、\\ 开头，不会误切。"""
    starts = [i for i, line in enumerate(lines) if line.startswith("diff --git ")]
    files: list[_DiffFile] = []
    for start, stop in zip(starts, [*starts[1:], len(lines)]):
        path = lines[start].rsplit(" b/", 1)[-1]
        added = removed = 0
        in_hunk = False
        for line in lines[start + 1 : stop]:
            if line.startswith("@@"):
                in_hunk = True
            elif in_hunk:
                added += line.startswith("+")
                removed += line.startswith("-")
            elif line.startswith(("--- a/", "+++ b/")):
                # 删除文件时 +++ 为 /dev/null，保留 --- 的路径；其余情况以 +++ 为准
                path = line[6:].rstrip("\t")
        files.append(_DiffFile(path, start + 1, stop, added, removed))
    return files


def _find_diff_file(files: list[_DiffFile], path: str) -> _DiffFile:
    wanted = path.strip().removeprefix("./")
    matches = [f for f in files if f.path == wanted] or [
        f for f in files if f.path.endswith("/" + wanted)
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        options = ", ".join(f.path for f in matches[:10])
        raise ValueError(f"path '{path}' 匹配到多个文件，请写完整路径：{options}")
    raise ValueError(f"git.diff 中没有文件 '{path}'。不带参数调用可查看改动文件列表。")


class GetGitDiffTool(BaseTool):
    name = "get_git_diff"
    description = (
        "读取本次提交的改动（git.diff），用于交叉比对代码变更与 CI 报错。"
        "不带参数时，小 diff 返回全文，大 diff 返回改动文件列表；"
        "再用 path 或 start_line / end_line 分段读取，输出会提示如何继续。"
    )
    args_schema = GetGitDiffArgs

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    async def execute(self, args: GetGitDiffArgs) -> str:
        diff_path = self._fixture_dir / "git.diff"
        if not diff_path.exists():
            raise FileNotFoundError(f"git.diff not found in {self._fixture_dir}")
        text = diff_path.read_text(encoding="utf-8")
        # 不用 splitlines()：它会在 \x0c、\u2028 等代码里可能出现的字符处误断行
        lines = text.removesuffix("\n").split("\n")
        files = _parse_diff_files(lines)

        if not args.path and args.start_line is None and args.end_line is None:
            if len(text) <= DEFAULT_MAX_OUTPUT_CHARS:
                return text
            if files:
                return self._overview(files, len(lines))

        target = _find_diff_file(files, args.path) if args.path else None
        low, high = (target.start, target.end) if target else (1, len(lines))
        start = max(args.start_line or low, low)
        end = min(args.end_line or high, high)
        if start > end:
            raise ValueError(f"行号范围无效：可读范围是 git.diff 第 {low}-{high} 行。")

        body = _take_lines(lines[start - 1 : end], MAX_BODY_CHARS)
        last = start + len(body) - 1
        header = f"[git.diff 第 {start}-{last} 行，共 {len(lines)} 行]"
        if last < end:
            until = f", end_line={end}" if end < len(lines) else ""
            header += f"\n[未读完，继续请用 start_line={last + 1}{until}]"
        return header + "\n" + "\n".join(body)

    @staticmethod
    def _overview(files: list[_DiffFile], total: int) -> str:
        rows = [f"第 {f.start}-{f.end} 行 +{f.added} -{f.removed} {f.path}" for f in files]
        shown = _take_lines(rows, MAX_BODY_CHARS)
        header = (
            f"[git.diff 过大，仅列出改动文件：{len(files)} 个文件，共 {total} 行。"
            "请用 path 读取相关文件，或用 start_line / end_line 按行读取]"
        )
        if len(shown) < len(files):
            header += (
                f"\n[另有 {len(files) - len(shown)} 个文件未列出，"
                f"从 start_line={files[len(shown)].start} 开始]"
            )
        return header + "\n" + "\n".join(shown)


def build_diagnosis_tools(fixture_dir: Path) -> list[BaseTool]:
    """构建一套面向指定 CI 失败样本目录的只读诊断工具集。"""
    return [
        ReadTestReportTool(fixture_dir),
        SearchLogTool(fixture_dir),
        ReadLogSliceTool(fixture_dir),
        GetGitDiffTool(fixture_dir),
    ]
