from core.events import (
    AGENT_EVENT_ADAPTER,
    AgentEndEvent,
    ToolExecutionEndEvent,
)
from llm.types import Message, TokenUsage, ToolCall

def test_tool_execution_end_event_roundtrip():
    """测：事件转成 JSON 字符串后，再反序列化回来，能自动识别回原来的类且字段不丢"""
    # 1. Arrange（准备一个事件）
    event = ToolExecutionEndEvent(
        run_id="run-001",
        turn_index=1,
        tool_call_id="call_1",
        name="search_log",
        output="line 22: WARNING Naive datetime",
        is_error=False,
        duration_ms=12,
    )

    # 2. Act（模拟写入 events.jsonl，再读回来解析）
    raw_json = event.model_dump_json()
    restored = AGENT_EVENT_ADAPTER.validate_json(raw_json)

    # 3. Assert（检查有没有精准还原）
    assert isinstance(restored, ToolExecutionEndEvent)
    assert restored.output == "line 22: WARNING Naive datetime"
    assert restored.is_error is False
    assert restored.duration_ms == 12


def test_agent_end_event_and_usage():
    """顺手把刚补进 Union 的 AgentEndEvent 和 TokenUsage 也测了"""
    usage = TokenUsage(input_tokens=100, output_tokens=50)
    assert usage.total_tokens == 150

    end_event = AgentEndEvent(
        run_id="run-001",
        stop_reason="completed",
        total_turns=2,
        total_usage=usage,
    )
    restored = AGENT_EVENT_ADAPTER.validate_json(end_event.model_dump_json())
    assert isinstance(restored, AgentEndEvent)
    assert restored.total_usage.total_tokens == 150


def test_assistant_message_with_tool_call():
    """测：带 tool_calls 的 Message 能正常构造"""
    msg = Message(
        role="assistant",
        tool_calls=[ToolCall(id="call_1", name="read_test_report", arguments={})],
    )
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].name == "read_test_report"
