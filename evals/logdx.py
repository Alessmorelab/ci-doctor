"""用公开基准 LogDx-CI 评测 ci-doctor（35 个真实 GitHub Actions 失败日志，只有日志、没有 diff）。

数据与官方打分器固定在 logdx_manifest.json 记录的提交，首次运行时下载到 .benchmarks/（不入库）。
打分直接调用官方 evaluate_diagnosis.py，因此可以和官方公布的 real-agent-v1 逐样本对比。

    uv run python evals/logdx.py              # 5 个冒烟样本
    uv run python evals/logdx.py --all        # 全部 35 个
    uv run python evals/logdx.py --prepare    # 只下载并校验数据，不调用模型

数据来源：Bowen Qin, LogDx-CI (https://github.com/eyuansu62/LogDx)，数据 CC-BY-4.0，代码 Apache-2.0。
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

from pydantic import BaseModel, Field, ValidationError

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT / "src", _ROOT / "evals"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from cli import _load_dotenv
from core.events import (
    AgentEndEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.github_adapter import strip_ansi
from diagnosis.tools import ReadLogSliceTool, SearchLogTool
from diagnosis.workflow import read_tail_lines_with_numbers
from llm.provider import DASHSCOPE_BASE_URL, LLMProvider, OpenAICompatibleProvider
from llm.types import Message, StreamDone, TextDelta, TokenUsage, UsageUpdate
from runner import observed_log_lines

DATA_DIR = _ROOT / ".benchmarks" / "logdx"
MANIFEST = json.loads((_ROOT / "evals" / "logdx_manifest.json").read_text(encoding="utf-8"))

# 事先按日志大小和失败类型挑选（28 KB 到 12.8 MB），与模型表现无关
SMOKE_CASES = (
    "lint-react-001",
    "pytest-pandas-001",
    "moby-buildx-bake-v2-001",
    "hibernate-orm-dbversion-test-batch6-v2-001",
    "argocd-race-conditions-batch5-v2-001",
)
# 官方允许传给模型的字段。failure_category 和 notes 会泄露答案，绝不能加入
SAFE_METADATA = ("case_id", "repo", "source", "workflow_name", "job_name", "framework")
WORKFLOW_TAIL_LINES = 200  # 与官方 tail-200 基线一致

AGENT_PROMPT = """You are diagnosing a failed CI job. The full log is in ci.log, which you can only
read through two tools: search_log (regex search with line numbers) and read_log_slice
(read a line range). There is no git diff, test report or repository access.

Locate the failure with search_log, read the surrounding lines with read_log_slice, and
trace it back to the upstream root cause. The last error in the log is often only a
downstream symptom. In the rules below, "context" means what the tools returned to you.
Never include the "L123: " line-number prefix in a quote.

You have at most {max_turns} turns. Always answer before they run out.

"""


class Evidence(BaseModel):
    quote: str = ""
    reason: str = ""


class Diagnosis(BaseModel):
    """官方 diagnosis schema 中由模型填写的部分。"""

    summary: str = ""
    root_cause_category: str = "unknown"
    root_cause: str = ""
    confidence: float = Field(default=0.0, ge=0, le=1)
    relevant_files: list[str] = []
    relevant_tests: list[str] = []
    evidence: list[Evidence] = []
    suggested_fix: str = ""


class RunOutput(BaseModel):
    text: str
    stop_reason: str
    usage: TokenUsage
    turns: int = 1
    tool_calls: int = 0
    hit_turn_limit: bool = False
    seen_lines: set[int] = set()


class LogdxRow(BaseModel):
    case_id: str
    mode: str
    score: float  # 官方主指标 diagnosis_score_v1_1
    baseline: float | None  # 官方 real-agent-v1（raw 日志 + 工具）在同一样本上的得分
    category_match: float | None
    critical_recall: float | None  # 答案提到了多少关键信号
    critical_seen: float | None  # 模型读到过多少关键信号所在的日志行
    valid_quotes: float | None
    confident_error: bool
    forbidden_claims: list[str]
    turns: int
    tool_calls: int
    duration_ms: int
    total_tokens: int
    status: str
    hit_turn_limit: bool = False  # 在停用工具的最后一轮作答


# ---------- 数据准备 ----------


def _git_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _ensure_file(relative: str, data_dir: Path) -> None:
    expected = MANIFEST["files"][relative]
    target = data_dir / relative
    if target.exists() and _git_sha1(target.read_bytes()) == expected["git_sha1"]:
        return
    url = (
        f"https://raw.githubusercontent.com/{MANIFEST['repo']}/"
        f"{MANIFEST['commit']}/{relative}"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(expected["size"] + 1)
    if _git_sha1(data) != expected["git_sha1"]:
        raise RuntimeError(f"文件校验失败：{relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    partial.replace(target)


def case_directories() -> dict[str, str]:
    """case_id -> 数据集内的相对目录。"""
    return {
        path.split("/")[-2]: path.rsplit("/", 1)[0]
        for path in MANIFEST["files"]
        if path.endswith("/ground_truth.json")
    }


def prepare(case_ids: list[str], data_dir: Path = DATA_DIR) -> None:
    """下载并校验所需文件，再把 raw.log 转成工具读取的 ci.log。"""
    directories = case_directories()
    wanted = {directories[case_id] for case_id in case_ids}
    files = [
        path
        for path in MANIFEST["files"]
        if not path.startswith("cases/") or path.rsplit("/", 1)[0] in wanted
    ]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda path: _ensure_file(path, data_dir), files))
    for directory in wanted:
        raw = (data_dir / directory / "raw.log").read_bytes()
        (data_dir / directory / "ci.log").write_text(
            normalize_log(raw.decode("utf-8", errors="replace")), encoding="utf-8"
        )


def normalize_log(raw: str) -> str:
    """去掉颜色码，同时保证行号与 ground truth（按 \\n 计数）完全一致。"""
    # 部分日志里的 ESC 已被转写成 "^[" 两个字符
    text = re.sub(r"\^\[\[[0-9;]*[A-Za-z]", "", strip_ansi(raw))
    # splitlines() 还会在这些字符处断行，会让行号错位
    return re.sub(r"[\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]", " ", text.replace("\r\n", "\n"))


def load_scorer(data_dir: Path = DATA_DIR) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "logdx_evaluate_diagnosis", data_dir / "tools" / "evaluate_diagnosis.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_baseline(data_dir: Path = DATA_DIR) -> dict[str, float]:
    scores: dict[str, float] = {}
    for path in MANIFEST["files"]:
        if not path.endswith("eval_diagnosis_real-agent-v1.json"):
            continue
        for method in json.loads((data_dir / path).read_text(encoding="utf-8"))["methods"]:
            if method.get("method", method.get("context_method")) == "raw":
                scores |= {c["case_id"]: c["diagnosis_score_v1_1"] for c in method["cases"]}
    return scores


# ---------- 运行 ----------


def build_task(case_dir: Path) -> str:
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    metadata = {key: case[key] for key in SAFE_METADATA if key in case}
    total = len((case_dir / "ci.log").read_text(encoding="utf-8").splitlines())
    return (
        f"Case metadata:\n{json.dumps(metadata, indent=2)}\n\n"
        f"ci.log has {total} lines. Diagnose the root cause and reply with the JSON only."
    )


async def run_agent(
    case_dir: Path,
    provider: LLMProvider,
    prompts_dir: Path,
    *,
    max_turns: int,
    event_log_path: Path | None = None,
) -> RunOutput:
    # 输出格式、分类说明和规则沿用官方提示词，只替换其中与它自带工具有关的部分
    official = (prompts_dir / "agent_v1.md").read_text(encoding="utf-8")
    rules = official[official.index("## Rules") : official.index("## Input")]
    loop = AgentLoop(
        provider=provider,
        executor=ToolExecutor([SearchLogTool(case_dir), ReadLogSliceTool(case_dir)]),
        system_prompt=AGENT_PROMPT.format(max_turns=max_turns) + rules,
    )
    texts: dict[int, list[str]] = {}
    seen: set[int] = set()
    tool_calls = 0
    end: AgentEndEvent | None = None
    async for event in loop.run(
        build_task(case_dir),
        run_id=f"logdx-{case_dir.name}",
        max_turns=max_turns,
        event_log_path=event_log_path,
        session=SessionManager(path=None),
    ):
        if isinstance(event, MessageUpdateEvent):
            texts.setdefault(event.turn_index, []).append(event.delta)
        elif isinstance(event, ToolExecutionStartEvent):
            tool_calls += 1
        elif isinstance(event, ToolExecutionEndEvent) and not event.is_error:
            seen |= observed_log_lines(event.output)
        elif isinstance(event, AgentEndEvent):
            end = event
    assert end is not None
    return RunOutput(
        text="".join(texts.get(end.total_turns, [])),
        stop_reason=end.stop_reason,
        usage=end.total_usage,
        turns=end.total_turns,
        tool_calls=tool_calls,
        hit_turn_limit=end.hit_turn_limit,
        seen_lines=seen,
    )


async def run_workflow(
    case_dir: Path, provider: LLMProvider, prompts_dir: Path
) -> RunOutput:
    """固定工作流对照组：只看日志末尾，单次调用。"""
    tail = read_tail_lines_with_numbers(case_dir / "ci.log", WORKFLOW_TAIL_LINES)
    system = (prompts_dir / "debugger_v1.md").read_text(encoding="utf-8")
    parts: list[str] = []
    usage = TokenUsage()
    finish_reason = "incomplete"
    async for chunk in provider.stream(
        messages=[
            Message(role="system", content=system),
            Message(role="user", content=f"{build_task(case_dir)}\n\nContext:\n{tail}"),
        ],
        tools=[],
    ):
        if isinstance(chunk, TextDelta):
            parts.append(chunk.delta)
        elif isinstance(chunk, UsageUpdate):
            usage = chunk.usage
        elif isinstance(chunk, StreamDone):
            finish_reason = chunk.finish_reason
    return RunOutput(
        text="".join(parts),
        stop_reason="completed" if finish_reason == "stop" else finish_reason,
        usage=usage,
        seen_lines=observed_log_lines(tail),
    )


# ---------- 打分 ----------


def parse_diagnosis(text: str) -> Diagnosis:
    """取出答案里的 JSON，容忍代码块和前后说明文字。格式不合法时抛 ValueError。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    try:
        diagnosis = Diagnosis.model_validate_json(text[start : end + 1])
    except ValidationError as exc:
        raise ValueError("invalid diagnosis JSON") from exc
    for item in diagnosis.evidence:
        item.quote = re.sub(r"^L\d+: ", "", item.quote, flags=re.MULTILINE)
    return diagnosis


def critical_seen_rate(ground_truth: dict, seen_lines: set[int]) -> float | None:
    critical = [
        s for s in ground_truth["required_signals"]
        if s.get("importance") == "critical" and s.get("evidence_lines")
    ]
    if not critical:
        return None
    hits = sum(
        any(seen_lines.intersection(range(lo, hi + 1)) for lo, hi in s["evidence_lines"])
        for s in critical
    )
    return hits / len(critical)


def score_output(
    scorer: ModuleType,
    case_dir: Path,
    mode: str,
    output: RunOutput,
    duration_ms: int,
    baseline: float | None,
) -> tuple[LogdxRow, Diagnosis]:
    """没有正常结束或 JSON 不合法的运行按官方规则记 0 分，不从分母中剔除。"""
    status = output.stop_reason
    diagnosis = Diagnosis()
    if status == "completed":
        try:
            diagnosis = parse_diagnosis(output.text)
        except ValueError:
            status = "invalid_json"
    ground_truth = json.loads((case_dir / "ground_truth.json").read_text(encoding="utf-8"))
    result = scorer.score_case(
        diagnosis={
            "case_id": case_dir.name,
            **diagnosis.model_dump(),
            "metadata": {"provider_error": None if status == "completed" else status},
        },
        ground_truth=ground_truth,
        context_text=(case_dir / "ci.log").read_text(encoding="utf-8"),
    )
    row = LogdxRow(
        case_id=case_dir.name,
        mode=mode,
        score=result["diagnosis_score_v1_1"] if status == "completed" else 0.0,
        baseline=baseline,
        category_match=result["category_match_score_v1_1"],
        critical_recall=result["critical_signal_mention_recall"],
        critical_seen=critical_seen_rate(ground_truth, output.seen_lines),
        valid_quotes=result["valid_evidence_quote_rate"],
        confident_error=result["confident_error_v1_1"],
        forbidden_claims=result["forbidden_claim_violations"],
        turns=output.turns,
        tool_calls=output.tool_calls,
        duration_ms=duration_ms,
        total_tokens=output.usage.total_tokens,
        status=status,
        hit_turn_limit=output.hit_turn_limit,
    )
    return row, diagnosis


def _mean(values: list[float | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(known) / len(known):.3f}" if known else "—"


def render_report(rows: list[LogdxRow], model: str) -> str:
    def cell(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    lines = [
        f"# LogDx-CI {MANIFEST['tag']}（`{model}`）",
        "",
        "官方基线：real-agent-v1（Claude Sonnet 4.6，raw 日志 + 工具，最多 5 轮），取同一批样本的公布得分。",
        "",
        "| 模式 | 样本数 | 平均得分 | 官方基线 | 读到关键行 | 提到关键信号 | 自信但错误 | 未正常完成 | 平均 Token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in dict.fromkeys(r.mode for r in rows):
        group = [r for r in rows if r.mode == mode]
        lines.append(
            f"| {mode} | {len(group)} | {_mean([r.score for r in group])} "
            f"| {_mean([r.baseline for r in group])} | {_mean([r.critical_seen for r in group])} "
            f"| {_mean([r.critical_recall for r in group])} "
            f"| {sum(r.confident_error for r in group)} "
            f"| {sum(r.status != 'completed' for r in group)} "
            f"| {sum(r.total_tokens for r in group) // len(group):,} |"
        )
    lines += [
        "",
        "| 样本 | 模式 | 得分 | 官方基线 | 分类 | 读到关键行 | 提到关键信号 | 引文属实 | 轮数 | 工具 | 耗时 (ms) | Tokens | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.case_id}` | {r.mode} | {r.score:.2f} | {cell(r.baseline)} "
            f"| {cell(r.category_match)} | {cell(r.critical_seen)} | {cell(r.critical_recall)} "
            f"| {cell(r.valid_quotes)} | {r.turns} | {r.tool_calls} | {r.duration_ms:,} "
            f"| {r.total_tokens:,} | {r.status}{'（末轮作答）' if r.hit_turn_limit else ''} |"
        )
    return "\n".join(lines) + "\n"


async def run_benchmark(
    case_ids: list[str],
    modes: list[str],
    provider: LLMProvider,
    model: str,
    out_dir: Path,
    *,
    max_turns: int,
    concurrency: int,
    data_dir: Path = DATA_DIR,
) -> list[LogdxRow]:
    scorer, baselines = load_scorer(data_dir), load_baseline(data_dir)
    directories = case_directories()
    gate = asyncio.Semaphore(concurrency)
    out_dir.mkdir(parents=True, exist_ok=True)

    async def run_one(case_id: str, mode: str) -> LogdxRow:
        case_dir = data_dir / directories[case_id]
        async with gate:
            started = time.perf_counter()
            try:
                if mode == "agent":
                    output = await run_agent(
                        case_dir, provider, data_dir / "prompts", max_turns=max_turns,
                        event_log_path=out_dir / f"{case_id}_agent_events.jsonl",
                    )
                else:
                    output = await run_workflow(case_dir, provider, data_dir / "prompts")
            except Exception as exc:
                # 单个样本的接口错误记 0 分并注明类型，不中断整轮；异常正文可能含敏感信息，不落盘
                output = RunOutput(
                    text="", stop_reason=f"error:{type(exc).__name__}", usage=TokenUsage(), turns=0
                )
            duration_ms = int((time.perf_counter() - started) * 1000)
        row, diagnosis = score_output(
            scorer, case_dir, mode, output, duration_ms, baselines.get(case_id)
        )
        (out_dir / f"{case_id}_{mode}.json").write_text(
            json.dumps(
                {
                    "row": row.model_dump(),
                    "diagnosis": diagnosis.model_dump(),
                    "raw_output": output.text,
                    "seen_lines": sorted(output.seen_lines),
                },
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"  {case_id} [{mode}] {row.score:.2f} {row.status}", flush=True)
        return row

    rows = await asyncio.gather(*(run_one(c, m) for c in case_ids for m in modes))
    (out_dir / "report.md").write_text(render_report(rows, model), encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps([r.model_dump() for r in rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="用 LogDx-CI 公开基准评测 ci-doctor")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="跑全部 35 个样本（默认只跑 5 个）")
    selection.add_argument("--cases", nargs="+", choices=sorted(case_directories()), metavar="ID")
    parser.add_argument("--prepare", action="store_true", help="只下载并校验数据，不调用模型")
    parser.add_argument("--modes", nargs="+", choices=["agent", "workflow"], default=["agent", "workflow"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    case_ids = list(case_directories()) if args.all else args.cases or list(SMOKE_CASES)
    prepare(case_ids)
    print(f"数据就绪：{len(case_ids)} 个样本，位于 {DATA_DIR}")
    if args.prepare:
        return

    _load_dotenv(_ROOT / ".env")
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        raise SystemExit("未找到 API Key，请在 .env 配置 DASHSCOPE_API_KEY 或 LLM_API_KEY。")
    model = args.model or os.getenv("LLM_MODEL") or "qwen-plus"
    provider = OpenAICompatibleProvider(
        api_key=api_key, model=model, base_url=os.getenv("LLM_BASE_URL") or DASHSCOPE_BASE_URL
    )
    out_dir = _ROOT / "runs" / f"logdx-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    rows = asyncio.run(
        run_benchmark(
            case_ids, args.modes, provider, model, out_dir,
            max_turns=args.max_turns, concurrency=args.concurrency,
        )
    )
    print("\n" + render_report(rows, model))
    print(f"报告与原始输出：{out_dir}")


if __name__ == "__main__":
    main()
