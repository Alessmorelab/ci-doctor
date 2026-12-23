import argparse
import asyncio
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

# 允许直接运行 `uv run python evals/runner.py`
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cli import DIAGNOSIS_SYSTEM_PROMPT, _load_dotenv
from core.events import (
    AgentEndEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from diagnosis.workflow import read_tail_lines_with_numbers, run_fixed_workflow
from llm.provider import DASHSCOPE_BASE_URL, LLMProvider, OpenAICompatibleProvider
from llm.types import TokenUsage


class EvalRow(BaseModel):
    fixture: str
    mode: str  # "workflow" | "agent"
    evidence_hits: int
    evidence_total: int
    matched_evidence: list[str]
    missing_evidence: list[str]
    turns: int
    tool_calls: int
    duration_ms: int
    total_tokens: int
    stop_reason: str
    root_cause_ok: bool | None = None  # None 表示样本未配置 root_cause_concepts
    unseen_citations: list[int] = []  # 答案引用了、但模型从未读到过的 ci.log 行号

    @property
    def hit_rate(self) -> float:
        if self.evidence_total == 0:
            return 1.0
        return self.evidence_hits / self.evidence_total


# 行号引用：可选的“文件名 + 分隔符”，可选的标记（L / 第 / line），起始行，可选的结束行。
# 是否算作 ci.log 引用由 extract_log_citations 判断，这里只负责切词。
_LINE_CITATION = re.compile(
    r"""
    (?:(?P<file>[A-Za-z0-9_./-]*\.[A-Za-z][A-Za-z0-9_]*)[ (（的]*(?P<colon>[:：\#][ ]*)?
      |(?<![A-Za-z0-9_]))
    (?P<mark>L|第[ ]*|lines?[ ]+)?
    (?P<lo>\d+)
    (?:[-–—~～至到](?:ci\.log[:：])?L?(?P<hi1>\d+)
      |[ ]*[-–—~～至到][ ]*(?:ci\.log[:：])?L(?P<hi2>\d+)
      |[ ]*[-–—~～至到][ ]*(?P<hi3>\d+)(?=[ ]*行))?
    (?![A-Za-z0-9_])
    """,
    re.VERBOSE | re.IGNORECASE,
)
# 紧跟在上一处引用后的并列行号，例如 `ci.log:L165、L166` 或 `ci.log:18, 22`
_NEXT_CITATION = re.compile(
    r"""[ ]*[,，、/][ ]*
    (?:L(?P<lo>\d+)(?:[ ]*[-–—~～至到][ ]*L?(?P<hi>\d+))?(?![A-Za-z0-9_])
      |(?P<lo2>\d+)(?=[ ]*(?:[,，、/)）\]】;；。|\n]|\.(?!\d)|$)))""",
    re.VERBOSE | re.IGNORECASE,
)
_MAX_CITED_RANGE = 20


def _expand_range(lo: str, hi: str | None) -> set[int]:
    first, last = int(lo), int(hi or lo)
    if last < first:
        return {first}
    # 引用整份日志不算定位到证据
    return set(range(first, last + 1)) if last - first <= _MAX_CITED_RANGE else set()


def extract_log_citations(text: str) -> tuple[set[int], set[int]]:
    """提取答案引用的 ci.log 行号，返回 (明确写了 ci.log 的, 只写了 L18 / 第 18 行 的)。

    `auth.py:41` 这类指向其他文件的行号，以及“步骤 1-3”、日期等普通数字都不算。
    """
    text = re.sub(r"[`*]", "", text)
    explicit: set[int] = set()
    bare: set[int] = set()
    pos = 0
    while m := _LINE_CITATION.search(text, pos):
        pos = m.end()
        mark = (m["mark"] or "").strip()
        if not mark and not m["colon"]:
            continue
        if mark == "第" and not re.match(r"\s*行", text[pos:]):
            continue
        if m["file"] is None:
            target = bare
        elif m["file"].lower().rsplit("/", 1)[-1] == "ci.log":
            target = explicit
        else:
            target = set()  # 其他文件的行号：消费掉，但不计入
        target |= _expand_range(m["lo"], m["hi1"] or m["hi2"] or m["hi3"])
        while n := _NEXT_CITATION.match(text, pos):
            pos = n.end()
            target |= _expand_range(n["lo"] or n["lo2"], n["hi"])
    return explicit, bare


def observed_log_lines(material: str) -> set[int]:
    """从实际给模型看过的材料中取出 ci.log 行号（工具和固定工作流都用 `L12: ...` 格式）。"""
    return {int(n) for n in re.findall(r"^L(\d+): ", material, re.MULTILINE)}


def score_evidence(
    output_text: str,
    required_evidence: list[str],
    observed_lines: set[int] | None = None,
) -> tuple[list[str], list[str]]:
    """按 ground_truth.json 的必查证据清单核算命中率，返回 (命中, 缺失)。

    支持 `ci.log:18`、`ci.log:L18`、`L18`、`第 18 行` 以及 `L17–L18` 等范围写法。
    传入 observed_lines 时，模型从未读到过的行即使被引用也不算命中。
    """
    explicit, bare = extract_log_citations(output_text)
    cited = explicit | bare
    if observed_lines is not None:
        cited &= observed_lines

    matched: list[str] = []
    missing: list[str] = []
    for item in required_evidence:
        filename, _, line = item.rpartition(":")
        if filename == "ci.log" and line.isdigit():
            hit = int(line) in cited
        else:
            hit = item.lower() in output_text.lower()
        (matched if hit else missing).append(item)
    return matched, missing


def score_root_cause(output_text: str, concepts: list[list[str]]) -> bool | None:
    """根因是否正确：结论部分必须覆盖每一组概念，组内任一同义说法即可。

    这是可复现、零成本的关键词判定，不理解语义；样本未配置 root_cause_concepts 时返回 None。
    """
    if not concepts:
        return None
    # 只看“根本原因”一节，避免证据或修复建议里顺带出现的词把错误结论判对
    text = output_text.lower()
    if start := re.search(r"根本原因|根因", text):
        text = text[start.start() :]
    text = re.split(r"关键证据|修复建议", text, maxsplit=1)[0]
    return all(any(term.lower() in text for term in group) for group in concepts)


async def evaluate_fixture(
    fixture_dir: Path,
    workflow_provider: LLMProvider,
    agent_provider: LLMProvider,
    *,
    tail_lines: int = 80,
    max_turns: int = 10,
    compact_threshold: int | None = None,
    artifacts_dir: Path | None = None,
) -> list[EvalRow]:
    """在同一个样本上并排跑 FixedWorkflow 与 AgentLoop 并打分。"""
    gt_path = fixture_dir / "ground_truth.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    required: list[str] = gt.get("required_evidence", [])
    concepts: list[list[str]] = gt.get("root_cause_concepts", [])

    # 1. 跑固定工作流基线
    wf_res = await run_fixed_workflow(
        fixture_dir, workflow_provider, tail_lines=tail_lines
    )
    wf_seen = observed_log_lines(
        read_tail_lines_with_numbers(fixture_dir / "ci.log", tail_lines=tail_lines)
    )
    wf_matched, wf_missing = score_evidence(wf_res.output_text, required, wf_seen)
    wf_row = EvalRow(
        fixture=fixture_dir.name,
        mode="workflow",
        evidence_hits=len(wf_matched),
        evidence_total=len(required),
        matched_evidence=wf_matched,
        missing_evidence=wf_missing,
        turns=wf_res.turns,
        tool_calls=wf_res.tool_calls,
        duration_ms=wf_res.duration_ms,
        total_tokens=wf_res.usage.total_tokens,
        stop_reason=(
            "completed" if wf_res.finish_reason == "stop" else wf_res.finish_reason
        ),
        root_cause_ok=score_root_cause(wf_res.output_text, concepts),
        unseen_citations=sorted(extract_log_citations(wf_res.output_text)[0] - wf_seen),
    )

    # 2. 跑自主 AgentLoop
    t0 = time.perf_counter()
    executor = ToolExecutor(build_diagnosis_tools(fixture_dir))
    loop = AgentLoop(
        provider=agent_provider,
        executor=executor,
        system_prompt=DIAGNOSIS_SYSTEM_PROMPT,
    )

    event_log_path = (
        artifacts_dir / f"{fixture_dir.name}_agent_events.jsonl"
        if artifacts_dir is not None
        else None
    )
    session_path = (
        artifacts_dir / f"{fixture_dir.name}_agent_session.jsonl"
        if artifacts_dir is not None
        else None
    )
    session = SessionManager(path=session_path)

    turn_texts: dict[int, list[str]] = {}
    tool_calls_count = 0
    ag_seen: set[int] = set()
    end_event: AgentEndEvent | None = None

    async for ev in loop.run(
        "请诊断这次 CI 构建失败的根本原因，给出带行号的证据和修复建议。",
        run_id=f"eval-{fixture_dir.name}",
        max_turns=max_turns,
        event_log_path=event_log_path,
        session=session,
        compaction_threshold_tokens=compact_threshold,
    ):
        if isinstance(ev, MessageUpdateEvent):
            turn_texts.setdefault(ev.turn_index, []).append(ev.delta)
        elif isinstance(ev, ToolExecutionStartEvent):
            tool_calls_count += 1
        elif isinstance(ev, ToolExecutionEndEvent):
            if ev.name in ("search_log", "read_log_slice") and not ev.is_error:
                ag_seen |= observed_log_lines(ev.output)
        elif isinstance(ev, AgentEndEvent):
            end_event = ev

    agent_duration_ms = int((time.perf_counter() - t0) * 1000)
    # 只用最终轮文本打分，中间轮的思考过程不算结论
    final_turn_idx = max(turn_texts.keys()) if turn_texts else 0
    agent_output = "".join(turn_texts.get(final_turn_idx, []))
    ag_matched, ag_missing = score_evidence(agent_output, required, ag_seen)

    ag_row = EvalRow(
        fixture=fixture_dir.name,
        mode="agent",
        evidence_hits=len(ag_matched),
        evidence_total=len(required),
        matched_evidence=ag_matched,
        missing_evidence=ag_missing,
        turns=end_event.total_turns if end_event else 0,
        tool_calls=tool_calls_count,
        duration_ms=agent_duration_ms,
        total_tokens=end_event.total_usage.total_tokens if end_event else 0,
        stop_reason=end_event.stop_reason if end_event else "unknown",
        root_cause_ok=score_root_cause(agent_output, concepts),
        unseen_citations=sorted(extract_log_citations(agent_output)[0] - ag_seen),
    )

    # 保存两种模式的原始答案，打分规则变化后可以离线重新核算
    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        for mode, output in (("workflow", wf_res.output_text), ("agent", agent_output)):
            path = artifacts_dir / f"{fixture_dir.name}_{mode}_output.md"
            path.write_text(output, encoding="utf-8")

    return [wf_row, ag_row]


def _root_cause_label(row: EvalRow) -> str:
    return {True: "✓", False: "✗", None: "—"}[row.root_cause_ok]


def _unseen_label(row: EvalRow) -> str:
    return ", ".join(f"L{n}" for n in row.unseen_citations) or "—"


def render_markdown_report(rows: list[EvalRow], model_name: str) -> str:
    """生成可直接贴进 README 的 Markdown 对照评测表。"""
    lines = [
        f"# ci-doctor Eval Report (`{model_name}`)",
        "",
        "| 样本 | 模式 | 证据命中 | 命中率 | 轮数 | 工具调用 | 耗时 (ms) | Total Tokens | 缺失证据 | 根因 | 引用了未读过的行 | 结束状态 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|:---:|---|---|",
    ]
    for r in rows:
        missing_str = ", ".join(r.missing_evidence) if r.missing_evidence else "—"
        lines.append(
            f"| `{r.fixture}` | **{r.mode}** | {r.evidence_hits}/{r.evidence_total} "
            f"| {r.hit_rate * 100:.0f}% | {r.turns} | {r.tool_calls} "
            f"| {r.duration_ms} | {r.total_tokens} | {missing_str} "
            f"| {_root_cause_label(r)} | {_unseen_label(r)} | {r.stop_reason} |"
        )
    return "\n".join(lines) + "\n"


def discover_fixtures(fixtures_root: Path) -> list[Path]:
    return sorted(
        p for p in fixtures_root.iterdir()
        if p.is_dir() and (p / "ground_truth.json").exists()
    )


async def run_all_evals(
    fixtures_root: Path,
    model: str | None,
    tail_lines: int,
    compact_threshold: int | None,
) -> None:
    console = Console()
    _load_dotenv(_ROOT / ".env")

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        console.print(
            "[bold red]未找到 API Key。[/bold red]请先在 .env 配置 DASHSCOPE_API_KEY 或 LLM_API_KEY。"
        )
        raise SystemExit(1)

    base_url = os.getenv("LLM_BASE_URL", DASHSCOPE_BASE_URL)
    chosen_model = model or os.getenv("LLM_MODEL", "qwen-plus")

    fixtures = discover_fixtures(fixtures_root)
    if not fixtures:
        console.print(f"[red]在 {fixtures_root} 未找到带 ground_truth.json 的样本目录。[/red]")
        raise SystemExit(1)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    artifacts_dir = _ROOT / "runs" / f"eval-{stamp}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[EvalRow] = []
    for fdir in fixtures:
        console.print(f"[cyan]▶ Evaluating[/cyan] [bold]{fdir.name}[/bold] (workflow vs agent)...")
        wf_provider = OpenAICompatibleProvider(api_key=api_key, model=chosen_model, base_url=base_url)
        ag_provider = OpenAICompatibleProvider(api_key=api_key, model=chosen_model, base_url=base_url)
        rows = await evaluate_fixture(
            fdir,
            wf_provider,
            ag_provider,
            tail_lines=tail_lines,
            compact_threshold=compact_threshold,
            artifacts_dir=artifacts_dir,
        )
        all_rows.extend(rows)

    table = Table(title=f"ci-doctor Eval: Fixed Workflow vs Agent ({chosen_model})")
    table.add_column("Fixture", style="bold")
    table.add_column("Mode")
    table.add_column("Evidence", justify="right")
    table.add_column("Hit Rate", justify="right")
    table.add_column("Turns", justify="right")
    table.add_column("Tools", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Missing")
    table.add_column("Root Cause", justify="center")
    table.add_column("Unseen Cites")
    table.add_column("Stop")

    for r in all_rows:
        mode_style = "green" if r.mode == "agent" else "yellow"
        table.add_row(
            r.fixture,
            f"[{mode_style}]{r.mode}[/{mode_style}]",
            f"{r.evidence_hits}/{r.evidence_total}",
            f"{r.hit_rate * 100:.0f}%",
            str(r.turns),
            str(r.tool_calls),
            str(r.duration_ms),
            str(r.total_tokens),
            ", ".join(r.missing_evidence) or "—",
            _root_cause_label(r),
            _unseen_label(r),
            r.stop_reason,
        )

    console.print(table)

    report_md = render_markdown_report(all_rows, chosen_model)
    report_path = artifacts_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    (artifacts_dir / "results.json").write_text(
        json.dumps([row.model_dump() for row in all_rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    console.print(f"[dim]Report, raw outputs & agent traces saved to: {artifacts_dir}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="ci-doctor 批量对照评测（Workflow vs Agent）")
    parser.add_argument("--fixtures-dir", type=Path, default=_ROOT / "fixtures")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tail-lines", type=int, default=80, help="固定工作流截取日志末尾行数")
    parser.add_argument("--compact-threshold", type=int, default=None, help="Agent 自动压缩阈值")
    args = parser.parse_args()

    asyncio.run(
        run_all_evals(args.fixtures_dir, args.model, args.tail_lines, args.compact_threshold)
    )


if __name__ == "__main__":
    main()
