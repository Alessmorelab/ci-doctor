import argparse
import asyncio
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# 允许直接运行 `uv run python src/diagnosis/orchestrator.py`
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cli import DIAGNOSIS_SYSTEM_PROMPT, _load_dotenv
from core.events import AgentEndEvent, MessageUpdateEvent, ToolExecutionStartEvent
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.provider import DASHSCOPE_BASE_URL, LLMProvider, OpenAICompatibleProvider
from llm.types import Message, TextDelta, TokenUsage, UsageUpdate

SYNTHESIS_SYSTEM_PROMPT = """你是 CI 诊断总控汇总专家。
你收到的输入是多个彼此独立的只读 Subagent 分别针对不同失败 CI Job 产出的精炼诊断结论。
请整合出一份清晰的提交级总报告：
1. 必须按原始 Job 名称分节汇报，严禁把 A Job 的日志行号或根因张冠李戴到 B Job；
2. 给出整体修复优先级排序；
3. 简明扼要，不重复啰嗦。"""


class JobDiagnosisResult(BaseModel):
    """单个只读 Subagent 的隔离诊断输出。"""

    job_name: str
    summary: str
    turns: int
    tool_calls: int
    total_tokens: int
    duration_ms: int
    stop_reason: str


class MultiJobOrchestrationResult(BaseModel):
    """多 Job 编排运行的汇总结果（支持串行 vs 并行对照）。"""

    mode: str  # "serial" | "parallel"
    wall_clock_ms: int
    jobs: list[JobDiagnosisResult]
    synthesized_report: str
    synthesis_tokens: int = 0


async def diagnose_single_job(
    job_dir: Path,
    provider: LLMProvider,
    *,
    max_turns: int = 10,
    compact_threshold: int | None = None,
) -> JobDiagnosisResult:
    """派发一个上下文完全隔离的只读 Subagent 诊断单个 CI Job。

    架构边界：
    - 独立 SessionManager（脏日志与中间检索过程全部锁死在子上下文内，不污染主控）；
    - 独立 job_dir 作用域的只读工具集（防止跨 Job 误读）。
    """
    t0 = time.perf_counter()
    executor = ToolExecutor(build_diagnosis_tools(job_dir))
    session = SessionManager(path=None, fixture=str(job_dir))
    loop = AgentLoop(
        provider=provider,
        executor=executor,
        system_prompt=DIAGNOSIS_SYSTEM_PROMPT,
    )

    turn_texts: dict[int, list[str]] = {}
    tool_calls_count = 0
    end_event: AgentEndEvent | None = None

    async for ev in loop.run(
        f"请诊断 CI Job `{job_dir.name}` 的失败根因，给出精确的文件与行号证据及修复建议。",
        run_id=f"sub-{job_dir.name}",
        max_turns=max_turns,
        session=session,
        compaction_threshold_tokens=compact_threshold,
    ):
        if isinstance(ev, MessageUpdateEvent):
            turn_texts.setdefault(ev.turn_index, []).append(ev.delta)
        elif isinstance(ev, ToolExecutionStartEvent):
            tool_calls_count += 1
        elif isinstance(ev, AgentEndEvent):
            end_event = ev

    final_turn = max(turn_texts.keys()) if turn_texts else 0
    summary = "".join(turn_texts.get(final_turn, [])).strip()
    duration_ms = int((time.perf_counter() - t0) * 1000)

    return JobDiagnosisResult(
        job_name=job_dir.name,
        summary=summary,
        turns=end_event.total_turns if end_event else 0,
        tool_calls=tool_calls_count,
        total_tokens=end_event.total_usage.total_tokens if end_event else 0,
        duration_ms=duration_ms,
        stop_reason=end_event.stop_reason if end_event else "unknown",
    )


async def synthesize_multi_job_report(
    results: list[JobDiagnosisResult],
    provider: LLMProvider,
) -> tuple[str, int]:
    """主控汇总层：只接收各 Subagent 的精炼结论（不碰原始大日志），按 Job 归属输出总报告。"""
    blocks = [
        f"=== Job: {r.job_name} (stop_reason={r.stop_reason}, turns={r.turns}, tools={r.tool_calls}) ===\n"
        f"{r.summary}"
        for r in results
    ]
    messages = [
        Message(role="system", content=SYNTHESIS_SYSTEM_PROMPT),
        Message(
            role="user",
            content="以下是本次提交同时失败的多个独立 CI Job 的子诊断结果，请汇总：\n\n"
            + "\n\n".join(blocks),
        ),
    ]

    parts: list[str] = []
    usage = TokenUsage()
    async for chunk in provider.stream(messages=messages, tools=[]):
        if isinstance(chunk, TextDelta):
            parts.append(chunk.delta)
        elif isinstance(chunk, UsageUpdate):
            usage = chunk.usage

    return "".join(parts).strip(), usage.total_tokens


async def run_multi_job_orchestration(
    job_dirs: list[Path],
    provider_factory: Callable[[str], LLMProvider],
    *,
    parallel: bool = True,
    max_turns: int = 10,
    compact_threshold: int | None = None,
) -> MultiJobOrchestrationResult:
    """只在“多独立 CI Job 扇出”边界引入编排，支持串行 vs 并行对照测耗时。"""
    t0 = time.perf_counter()

    if parallel:
        # 真正彼此独立的失败 Job，用 asyncio.gather 并发扇出，各 Subagent 上下文完全隔离
        job_results = list(
            await asyncio.gather(
                *(
                    diagnose_single_job(
                        jdir,
                        provider_factory(jdir.name),
                        max_turns=max_turns,
                        compact_threshold=compact_threshold,
                    )
                    for jdir in job_dirs
                )
            )
        )
    else:
        job_results = []
        for jdir in job_dirs:
            res = await diagnose_single_job(
                jdir,
                provider_factory(jdir.name),
                max_turns=max_turns,
                compact_threshold=compact_threshold,
            )
            job_results.append(res)

    synthesized, synth_tokens = await synthesize_multi_job_report(
        job_results, provider_factory("__synthesizer__")
    )
    wall_clock_ms = int((time.perf_counter() - t0) * 1000)

    return MultiJobOrchestrationResult(
        mode="parallel" if parallel else "serial",
        wall_clock_ms=wall_clock_ms,
        jobs=job_results,
        synthesized_report=synthesized,
        synthesis_tokens=synth_tokens,
    )


async def _run_cli(fixtures_root: Path, mode: str, model: str | None) -> None:
    console = Console()
    _load_dotenv(Path.cwd() / ".env")

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        console.print("[bold red]未找到 API Key，请先配置 .env。[/bold red]")
        raise SystemExit(1)

    base_url = os.getenv("LLM_BASE_URL", DASHSCOPE_BASE_URL)
    chosen_model = model or os.getenv("LLM_MODEL", "qwen-plus")

    job_dirs = sorted(
        p for p in fixtures_root.iterdir() if p.is_dir() and (p / "test_report.json").exists()
    )
    if not job_dirs:
        console.print(f"[red]未在 {fixtures_root} 找到可用 Job 样本目录。[/red]")
        raise SystemExit(1)

    def make_provider(_label: str) -> LLMProvider:
        return OpenAICompatibleProvider(
            api_key=api_key, model=chosen_model, base_url=base_url
        )

    runs: list[MultiJobOrchestrationResult] = []
    if mode in ("serial", "compare"):
        console.print(f"[yellow]▶ Running SERIAL orchestration ({len(job_dirs)} jobs)...[/yellow]")
        runs.append(await run_multi_job_orchestration(job_dirs, make_provider, parallel=False))
    if mode in ("parallel", "compare"):
        console.print(f"[green]▶ Running PARALLEL Subagent fan-out ({len(job_dirs)} jobs)...[/green]")
        runs.append(await run_multi_job_orchestration(job_dirs, make_provider, parallel=True))

    table = Table(title=f"Multi-Job Orchestration Benchmark ({chosen_model})")
    table.add_column("Mode", style="bold")
    table.add_column("Jobs", justify="right")
    table.add_column("Wall Clock (ms)", justify="right")
    table.add_column("Sum of Job Tokens", justify="right")
    table.add_column("Synthesis Tokens", justify="right")

    for r in runs:
        table.add_row(
            r.mode,
            str(len(r.jobs)),
            str(r.wall_clock_ms),
            str(sum(j.total_tokens for j in r.jobs)),
            str(r.synthesis_tokens),
        )
    console.print(table)

    final_run = runs[-1]
    console.print(
        Panel(
            final_run.synthesized_report,
            title=f"Synthesized Multi-Job Report ({final_run.mode})",
            border_style="cyan",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ci-doctor 多独立 CI Job 并行 Subagent 编排实验")
    parser.add_argument("--fixtures-dir", type=Path, default=Path("fixtures"))
    parser.add_argument(
        "--mode",
        choices=["parallel", "serial", "compare"],
        default="parallel",
        help="parallel（并行扇出）/ serial（串行）/ compare（串行 vs 并行实测对比）",
    )
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()
    asyncio.run(_run_cli(args.fixtures_dir, args.mode, args.model))


if __name__ == "__main__":
    main()
