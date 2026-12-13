import asyncio
from pathlib import Path

from core.events import (
    AGENT_EVENT_ADAPTER,
    AgentEndEvent,
    AgentEvent,
    ToolExecutionEndEvent,
)
from core.loop import AgentLoop
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.types import TokenUsage, ToolCall

CASE_01_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "case_01_timezone_bug"
SYSTEM_PROMPT = "你是 CI 失败诊断专家。请通过只读工具取证后给出根因与证据行号。"


async def _collect(loop: AgentLoop, task: str, **kwargs) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    async for ev in loop.run(task, **kwargs):
        events.append(ev)
    return events


async def test_loop_multi_turn_diagnosis_and_jsonl_log(tmp_path: Path):
    """测：3 轮真实工具取证闭环，证明第 2 轮收到了第 1 轮工具结果，且 events.jsonl 完整可还原"""
    provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                text_chunks=["先查测试报告。"],
                tool_calls=[ToolCall(id="c1", name="read_test_report", arguments={})],
                usage=TokenUsage(input_tokens=100, output_tokens=20),
            ),
            ScriptedTurn(
                text_chunks=["交叉查日志和 git diff。"],
                tool_calls=[
                    ToolCall(id="c2", name="search_log", arguments={"pattern": "TZ=|WARNING"}),
                    ToolCall(id="c3", name="get_git_diff", arguments={}),
                ],
                usage=TokenUsage(input_tokens=220, output_tokens=30),
            ),
            ScriptedTurn(
                text_chunks=["根因：invoice.py 误用了无时区 datetime.now()，", "在 TZ=Asia/Shanghai 下偏移了 8 小时。"],
                usage=TokenUsage(input_tokens=350, output_tokens=50),
            ),
        ]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)
    log_path = tmp_path / "events.jsonl"

    events = await _collect(loop, "请诊断本次 CI 失败原因", event_log_path=log_path)

    # 1. 验证正常结束与统计汇总
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.stop_reason == "completed"
    assert end.total_turns == 3
    assert end.total_usage.input_tokens == 670
    assert end.total_usage.output_tokens == 100

    # 2. 关键断言：第 2 轮发给模型的消息里，确实带上了第 1 轮工具执行的真实结果
    turn2_messages = provider.recorded_requests[1]
    tool_msgs = [m for m in turn2_messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "c1"
    assert "test_invoice_created_at_utc" in tool_msgs[0].content

    # 3. 验证落盘的 events.jsonl 每一行都能被 AGENT_EVENT_ADAPTER 精确还原
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(events)
    restored = [AGENT_EVENT_ADAPTER.validate_json(line) for line in lines]
    assert restored[-1].type == "agent_end"


async def test_loop_self_correction_on_tool_error():
    """测：工具报错后不会崩溃，而是把 is_error=True 回喂给模型，第 2 轮自愈修正"""
    provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="read_log_slice",
                        arguments={"start_line": 999, "end_line": 1005},
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="read_log_slice",
                        arguments={"start_line": 17, "end_line": 22},
                    )
                ]
            ),
            ScriptedTurn(text_chunks=["已通过第 18 行和第 22 行确认报错。"]),
        ]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)

    events = await _collect(loop, "查报错日志")

    # 第 1 轮工具报错，第 2 轮成功
    exec_ends = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert exec_ends[0].is_error is True
    assert "exceeds total log lines" in exec_ends[0].output
    assert exec_ends[1].is_error is False
    assert "AssertionError" in exec_ends[1].output

    # 第 2 轮收到的 tool 消息里明确标了 is_error=True
    turn2_tool_msg = [m for m in provider.recorded_requests[1] if m.role == "tool"][0]
    assert turn2_tool_msg.is_error is True

    assert isinstance(events[-1], AgentEndEvent)
    assert events[-1].stop_reason == "completed"


async def test_loop_stops_gracefully_at_max_turns():
    """测：模型一直调工具不收敛时，到达 max_turns 优雅停止防死循环"""
    infinite_turns = [
        ScriptedTurn(tool_calls=[ToolCall(id=f"c{i}", name="read_test_report", arguments={})])
        for i in range(5)
    ]
    provider = MockLLMProvider(infinite_turns)
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)

    events = await _collect(loop, "无限循环测试", max_turns=2)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.stop_reason == "max_turns"
    assert end.total_turns == 2
    assert len(provider.recorded_requests) == 2


async def test_loop_aborts_when_cancel_event_set():
    """测：cancel_event 触发时立即优雅中止，返回 stop_reason='aborted'"""
    cancel = asyncio.Event()
    cancel.set()

    provider = MockLLMProvider(turns=[ScriptedTurn(text_chunks=["不会输出"])])
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)

    events = await _collect(loop, "被取消的任务", cancel_event=cancel)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.stop_reason == "aborted"
    assert len(provider.recorded_requests) == 0


async def test_loop_steering_skips_remaining_tools_and_preserves_pairing():
    """测：对标 Pi Steering —— 第 1 个工具执行完检测到用户插话，跳过第 2 个工具并保持 tool_call/result 配对合法"""
    steering: asyncio.Queue[str] = asyncio.Queue()
    provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="c1", name="read_test_report", arguments={}),
                    ToolCall(id="c2", name="get_git_diff", arguments={}),
                ]
            ),
            ScriptedTurn(text_chunks=["收到改向指令，改为直接总结。"]),
        ]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(provider, executor, SYSTEM_PROMPT)

    events: list[AgentEvent] = []
    async for ev in loop.run("排查失败", steering_queue=steering):
        events.append(ev)
        # 在第 1 个工具开始执行时模拟用户中途插话
        if ev.type == "tool_execution_start" and ev.tool_call_id == "c1":
            steering.put_nowait("不用看 git diff 了，直接按测试报告给结论")

    # 第 2 轮模型收到的消息必须同时包含 c1(成功)、c2(被跳过)、以及用户的插话
    turn2_msgs = provider.recorded_requests[1]
    tool_msgs = [m for m in turn2_msgs if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert tool_msgs[0].is_error is False
    assert tool_msgs[1].is_error is True
    assert "Skipped" in tool_msgs[1].content

    user_msgs = [m for m in turn2_msgs if m.role == "user"]
    assert user_msgs[-1].content == "不用看 git diff 了，直接按测试报告给结论"
    assert isinstance(events[-1], AgentEndEvent)
    assert events[-1].stop_reason == "completed"
