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
from core.events import AgentEndEvent, MessageUpdateEvent, ToolExecutionStartEvent
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from diagnosis.workflow import run_fixed_workflow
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

    @property
    def hit_rate(self) -> float:
        if self.evidence_total == 0:
            return 1.0
        return self.evidence_hits / self.evidence_total


def score_evidence(
    output_text: str, required_evidence: list[str]
) -> tuple[list[str], list[str]]:
    """按 ground_truth.json 的必查证据清单核算命中率。

    对 `ci.log:18` 这类行号证据做合理容错匹配：
    允许模型写成 `ci.log:18`、`ci.log:L18`、`L18`、`第 18 行` 或行范围 `L17–L18` / `165-167`。
    """
    matched: list[str] = []
    missing: list[str] = []
    lower_text = output_text.lower()

    for item in required_evidence:
        if ":" in item:
            filename, line_str = item.rsplit(":", 1)
            if line_str.isdigit():
                line_num = int(line_str)
                direct_patterns = [
                    rf"{re.escape(filename.lower())}\s*[:：]\s*l?{line_num}\b",
                    rf"\bl{line_num}\b",
                    rf"第\s*{line_num}\s*行",
                ]
                hit = any(re.search(p, lower_text) for p in direct_patterns)
                # 兼容范围引用，例如 L165-L167、L165–167、165~167
                if not hit:
                    for m in re.finditer(
                        r"l?(\d+)\s*[-–~—]\s*l?(\d+)", lower_text
                    ):
                        lo, hi = int(m.group(1)), int(m.group(2))
                        if lo <= line_num <= hi and hi - lo <= 20:
                            hit = True
                            break
                if hit:
                    matched.append(item)
                else:
                    missing.append(item)
                continue

        if item.lower() in lower_text:
            matched.append(item)
        else:
            missing.append(item)

    return matched, missing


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

    # 1. 跑固定工作流基线
    wf_res = await run_fixed_workflow(
        fixture_dir, workflow_provider, tail_lines=tail_lines
    )
    wf_matched, wf_missing = score_evidence(wf_res.output_text, required)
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
        stop_reason="completed",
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
        elif isinstance(ev, AgentEndEvent):
            end_event = ev

    agent_duration_ms = int((time.perf_counter() - t0) * 1000)
    # 合并最终轮文本（或全部助手文本）用于证据匹配
    final_turn_idx = max(turn_texts.keys()) if turn_texts else 0
    agent_output = "".join(turn_texts.get(final_turn_idx, []))
    ag_matched, ag_missing = score_evidence(agent_output, required)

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
    )

    return [wf_row, ag_row]


def render_markdown_report(rows: list[EvalRow], model_name: str) -> str:
    """生成可直接贴进 README 的 Markdown 对照评测表。"""
    lines = [
        f"# ci-doctor Eval Report (`{model_name}`)",
        "",
        "| 样本 | 模式 | 证据命中 | 命中率 | 轮数 | 工具调用 | 耗时 (ms) | Total Tokens | 缺失证据 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        missing_str = ", ".join(r.missing_evidence) if r.missing_evidence else "—"
        lines.append(
            f"| `{r.fixture}` | **{r.mode}** | {r.evidence_hits}/{r.evidence_total} "
            f"| {r.hit_rate * 100:.0f}% | {r.turns} | {r.tool_calls} "
            f"| {r.duration_ms} | {r.total_tokens} | {missing_str} |"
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
        )

    console.print(table)

    report_md = render_markdown_report(all_rows, chosen_model)
    report_path = artifacts_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    console.print(f"[dim]Markdown report & agent traces saved to: {artifacts_dir}[/dim]")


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
