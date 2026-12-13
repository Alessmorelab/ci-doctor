import argparse
import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel

# 允许直接运行 `uv run python src/cli.py`，无需手动设置 PYTHONPATH
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from core.events import (
    AgentEndEvent,
    AgentStartEvent,
    CompactionEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnStartEvent,
)
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.provider import DASHSCOPE_BASE_URL, OpenAICompatibleProvider

DIAGNOSIS_SYSTEM_PROMPT = """你是一名资深后端与 CI 故障诊断工程师。
你只能通过提供的只读工具（read_test_report / search_log / read_log_slice / get_git_diff）自主取证，严禁臆测未读过的内容。

工作原则：
1. 先读测试报告（read_test_report）明确失败用例和错误信息；
2. 用 search_log 定位关键报错或环境配置行号，再用 read_log_slice 按需精读上下文；
3. 结合 get_git_diff 交叉比对本次改动，锁定真正根因；
4. 最终输出必须清晰包含三部分：
   - **根本原因**（精确到文件与改动逻辑）
   - **关键证据**（引用具体文件名与行号，如 ci.log:L2、ci.log:L18）
   - **修复建议与验证方法**
"""


def _load_dotenv(env_path: Path) -> None:
    """极简 .env 加载器（不额外引入第三方库，且不覆盖已有终端环境变量）。"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


DEFAULT_FIXTURE = Path("fixtures/case_01_timezone_bug")


def resolve_resume_fixture(
    session: SessionManager, requested_fixture: Path | None
) -> Path:
    """校验并解析 --resume 时的样本目录，防止无意间把 case_02 的会话恢复到默认 case_01 上导致串样本。"""
    recorded = Path(session.fixture) if session.fixture else None
    if requested_fixture is None:
        if recorded is not None:
            return recorded
        raise ValueError(
            "该旧版 session.jsonl 未记录绑定样本，恢复时请显式传入 --fixture <path>。"
        )
    if recorded is not None and requested_fixture.resolve() != recorded.resolve():
        raise ValueError(
            f"样本冲突：会话原绑定 {recorded}，但命令行传入了 {requested_fixture}，已阻止串样本恢复。"
        )
    return requested_fixture


async def run_cli(
    fixture_dir: Path | None,
    task: str,
    max_turns: int,
    model: str | None,
    resume_session: Path | None = None,
    compact_threshold: int | None = None,
) -> None:
    console = Console()
    _load_dotenv(Path.cwd() / ".env")

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key:
        console.print(
            "[bold red]未找到 API Key。[/bold red]请在根目录 .env 或终端设置 "
            "[cyan]DASHSCOPE_API_KEY[/cyan]（阿里云百炼）或 [cyan]LLM_API_KEY[/cyan]。"
        )
        raise SystemExit(1)

    base_url = os.getenv("LLM_BASE_URL", DASHSCOPE_BASE_URL)
    chosen_model = model or os.getenv("LLM_MODEL", "qwen-plus")

    run_id = f"run-{uuid4().hex[:8]}"
    run_dir = Path.cwd() / "runs" / run_id
    event_log_path = run_dir / "events.jsonl"

    if resume_session is not None:
        if not resume_session.exists():
            console.print(f"[bold red]会话文件不存在：[/bold red]{resume_session}")
            raise SystemExit(1)
        session = SessionManager.load(resume_session)
        try:
            resolved_fixture = resolve_resume_fixture(session, fixture_dir)
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise SystemExit(1)
        session_path = resume_session
    else:
        resolved_fixture = fixture_dir or DEFAULT_FIXTURE
        session_path = run_dir / "session.jsonl"
        session = SessionManager(path=session_path, fixture=str(resolved_fixture))

    if not resolved_fixture.exists():
        console.print(f"[bold red]样本目录不存在：[/bold red]{resolved_fixture}")
        raise SystemExit(1)

    provider = OpenAICompatibleProvider(
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
    )
    executor = ToolExecutor(build_diagnosis_tools(resolved_fixture))
    loop = AgentLoop(
        provider=provider,
        executor=executor,
        system_prompt=DIAGNOSIS_SYSTEM_PROMPT,
    )

    streaming_text = False
    async for event in loop.run(
        task,
        run_id=run_id,
        max_turns=max_turns,
        event_log_path=event_log_path,
        session=session,
        compaction_threshold_tokens=compact_threshold,
    ):
        if isinstance(event, AgentStartEvent):
            resume_line = (
                f"\n[bold]Resumed:[/bold] {resume_session} (leaf={session.leaf_id})"
                if resume_session is not None
                else ""
            )
            console.print(
                Panel.fit(
                    f"[bold]Run ID:[/bold] {event.run_id}\n"
                    f"[bold]Model:[/bold] {chosen_model}\n"
                    f"[bold]Fixture:[/bold] {resolved_fixture}\n"
                    f"[bold]Task:[/bold] {event.task}{resume_line}",
                    title="ci-doctor",
                    border_style="cyan",
                )
            )
        elif isinstance(event, TurnStartEvent):
            if streaming_text:
                console.print()
                streaming_text = False
            console.rule(f"[bold blue]Turn {event.turn_index}[/bold blue]")
        elif isinstance(event, CompactionEvent):
            if streaming_text:
                console.print()
                streaming_text = False
            console.print(
                f"  [bold magenta]⚡ Compaction[/bold magenta] "
                f"{event.before_tokens} → {event.after_tokens} est. tokens "
                f"[dim](first_kept={event.first_kept_id})[/dim]"
            )
        elif isinstance(event, MessageUpdateEvent):
            console.print(event.delta, end="", highlight=False)
            streaming_text = True
        elif isinstance(event, ToolExecutionStartEvent):
            if streaming_text:
                console.print()
                streaming_text = False
            console.print(
                f"  [yellow]▶ Tool[/yellow] [bold]{event.name}[/bold]({event.arguments})"
            )
        elif isinstance(event, ToolExecutionEndEvent):
            status = "[red]ERROR[/red]" if event.is_error else "[green]OK[/green]"
            preview = event.output.splitlines()[0] if event.output else ""
            if len(preview) > 100:
                preview = preview[:100] + "..."
            console.print(
                f"  [dim]└─[/dim] {status} [dim]({event.duration_ms}ms)[/dim] {preview}"
            )
        elif isinstance(event, AgentEndEvent):
            if streaming_text:
                console.print()
            console.rule("[bold green]Finished[/bold green]")
            console.print(
                f"[bold]Stop reason:[/bold] {event.stop_reason} | "
                f"[bold]Turns:[/bold] {event.total_turns} | "
                f"[bold]Tokens:[/bold] in={event.total_usage.input_tokens}, "
                f"out={event.total_usage.output_tokens}, "
                f"total={event.total_usage.total_tokens}"
            )
            console.print(f"[dim]Events saved to:  {event_log_path}[/dim]")
            console.print(f"[dim]Session saved to: {session_path}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="ci-doctor: CI 失败诊断 Agent CLI")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="CI 失败样本目录路径（新建会话默认 fixtures/case_01_timezone_bug；--resume 时自动沿用原样本）",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="请诊断这次 CI 构建失败的根本原因，给出带行号的证据和修复建议。",
        help="发给 Agent 的诊断指令",
    )
    parser.add_argument("--max-turns", type=int, default=10, help="最大推理轮数")
    parser.add_argument("--model", type=str, default=None, help="覆盖 .env 中的 LLM_MODEL")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="从已保存的 session.jsonl 恢复会话并继续追问",
    )
    parser.add_argument(
        "--compact-threshold",
        type=int,
        default=None,
        help="触发上下文自动压缩的估算 Token 阈值（例如 2000）",
    )
    args = parser.parse_args()

    asyncio.run(
        run_cli(
            args.fixture,
            args.task,
            args.max_turns,
            args.model,
            resume_session=args.resume,
            compact_threshold=args.compact_threshold,
        )
    )


if __name__ == "__main__":
    main()
