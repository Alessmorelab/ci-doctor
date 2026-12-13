from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import resolve_resume_fixture
from core.compaction import maybe_compact
from core.events import AgentEndEvent, ToolExecutionEndEvent
from core.loop import AgentLoop
from core.session import SessionManager
from core.tools import ToolExecutor
from diagnosis.tools import build_diagnosis_tools
from llm.mock import MockLLMProvider, ScriptedTurn
from llm.provider import OpenAICompatibleProvider
from llm.types import Message, StreamDone, ToolCall, ToolCallEnd

ROOT = Path(__file__).resolve().parent.parent
CASE_01_DIR = ROOT / "fixtures" / "case_01_timezone_bug"
CASE_02_DIR = ROOT / "fixtures" / "case_02_noisy_log_oom"
SYSTEM_PROMPT = "你是 CI 失败诊断专家。"


async def test_wal_persists_tool_result_before_yielding_end_event(tmp_path: Path):
    """回归测试 1（WAL 预写原则）：

    双工具轮次中，调用方在收到第 2 个 ToolExecutionEndEvent 后立刻关闭异步生成器；
    重载 session.jsonl 后继续追问，assistant(c1, c2) 与 tool(c1), tool(c2) 的 ID 必须完全一一对应！
    """
    session_path = tmp_path / "session.jsonl"
    session = SessionManager(path=session_path, fixture=str(CASE_01_DIR))

    provider1 = MockLLMProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="c1", name="read_test_report", arguments={}),
                    ToolCall(id="c2", name="get_git_diff", arguments={}),
                ]
            ),
            ScriptedTurn(text_chunks=["不会执行到这一轮"]),
        ]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop1 = AgentLoop(provider1, executor, SYSTEM_PROMPT)

    gen = loop1.run("排查失败", session=session)
    seen_end_ids: list[str] = []
    async for ev in gen:
        if isinstance(ev, ToolExecutionEndEvent):
            seen_end_ids.append(ev.tool_call_id)
            if ev.tool_call_id == "c2":
                # 收到 c2 的结束事件后立刻关闭迭代器，模拟调用方中断/崩溃
                await gen.aclose()
                break

    assert seen_end_ids == ["c1", "c2"]

    # 重载会话并追问，检查发给模型的请求里 assistant.tool_calls 与 tool.tool_call_id 完全匹配
    reloaded = SessionManager.load(session_path)
    provider2 = MockLLMProvider(turns=[ScriptedTurn(text_chunks=["已恢复上下文并继续分析。"])])
    loop2 = AgentLoop(provider2, executor, SYSTEM_PROMPT)
    _ = [ev async for ev in loop2.run("继续给结论", session=reloaded)]

    sent = provider2.recorded_requests[0]
    requested_ids = [
        tc.id for m in sent if m.role == "assistant" for tc in m.tool_calls
    ]
    responded_ids = [m.tool_call_id for m in sent if m.role == "tool"]
    assert requested_ids == ["c1", "c2"]
    assert responded_ids == ["c1", "c2"]


async def test_compaction_does_not_commit_truncated_or_cancelled_summary(tmp_path: Path):
    """回归测试 2（Compaction 原子性）：摘要流因 length 截断或 cancelled 中止时，绝不落盘半截摘要"""
    session_path = tmp_path / "session.jsonl"
    session = SessionManager(path=session_path)
    session.append_message(Message(role="user", content="OOM 排查 " * 120))
    session.append_message(Message(role="assistant", content="L386 OOM killer " * 120))
    session.append_message(Message(role="user", content="继续分析"))

    # 1. 模拟摘要流因 length 被截断（只吐了半句话）
    truncated_provider = MockLLMProvider(
        turns=[ScriptedTurn(text_chunks=["半截摘要：OOM..."], finish_reason="length")]
    )
    comp = await maybe_compact(
        session,
        truncated_provider,
        system_prompt=SYSTEM_PROMPT,
        max_context_tokens=50,
        keep_recent_tokens=10,
    )
    assert comp is None
    assert session.total_entries == 3  # 未写入任何 CompactionEntry

    # 2. 模拟摘要流被取消
    cancelled_provider = MockLLMProvider(
        turns=[ScriptedTurn(text_chunks=["取消前片段"], finish_reason="cancelled")]
    )
    comp2 = await maybe_compact(
        session,
        cancelled_provider,
        system_prompt=SYSTEM_PROMPT,
        max_context_tokens=50,
        keep_recent_tokens=10,
    )
    assert comp2 is None
    assert session.total_entries == 3


async def test_length_truncation_stops_with_max_output_tokens_and_skips_partial_tools():
    """回归测试 3（length 截断保护）：模型触及输出上限时，不标 completed、不执行半截工具"""
    # 3A: 验证 OpenAICompatibleProvider 在 finish_reason="length" 时绝不发射半截 ToolCallEnd
    class _FakeStream:
        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="正在调用工具...",
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_trunc",
                                    function=SimpleNamespace(
                                        name="read_log_slice", arguments='{"start_li'
                                    ),
                                )
                            ],
                        ),
                        finish_reason="length",
                    )
                ],
                usage=None,
            )

        async def close(self):
            pass

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: _async_return(_FakeStream()))
        )
    )
    provider = OpenAICompatibleProvider(api_key="k", client=fake_client)
    stream_events = [ev async for ev in provider.stream([Message(role="user", content="hi")], [])]
    assert not any(isinstance(e, ToolCallEnd) for e in stream_events)
    assert isinstance(stream_events[-1], StreamDone)
    assert stream_events[-1].finish_reason == "length"

    # 3B: 验证 AgentLoop 收到 length 时以 stop_reason="max_output_tokens" 退出且未执行任何工具
    mock_provider = MockLLMProvider(
        turns=[
            ScriptedTurn(
                text_chunks=["分析到一半被截断..."],
                tool_calls=[ToolCall(id="c1", name="read_test_report", arguments={})],
                finish_reason="length",
            )
        ]
    )
    executor = ToolExecutor(build_diagnosis_tools(CASE_01_DIR))
    loop = AgentLoop(mock_provider, executor, SYSTEM_PROMPT)
    events = [ev async for ev in loop.run("排查")]

    assert not any(isinstance(e, ToolExecutionEndEvent) for e in events)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.stop_reason == "max_output_tokens"


def test_resume_fixture_affinity_prevents_cross_case_mixing(tmp_path: Path):
    """回归测试 4（恢复防串样本）：省略 --fixture 时自动沿用原样本；传入不同样本时明确拒绝"""
    session_path = tmp_path / "session.jsonl"
    mgr = SessionManager(path=session_path, fixture=str(CASE_02_DIR))
    mgr.append_message(Message(role="user", content="查 OOM"))

    reloaded = SessionManager.load(session_path)
    # 省略 --fixture：自动恢复原绑定的 case_02，而不是落回默认 case_01
    assert resolve_resume_fixture(reloaded, None) == CASE_02_DIR
    # 传入相同样本：允许通过
    assert resolve_resume_fixture(reloaded, CASE_02_DIR) == CASE_02_DIR
    # 误传 case_01：拒绝串样本
    with pytest.raises(ValueError, match="样本冲突"):
        resolve_resume_fixture(reloaded, CASE_01_DIR)


async def _async_return(val):
    return val
