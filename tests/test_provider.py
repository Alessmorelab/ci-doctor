import asyncio
from types import SimpleNamespace

import pytest

from llm.provider import OpenAICompatibleProvider, to_openai_messages, to_openai_tools
from llm.types import (
    Message,
    StreamDone,
    TextDelta,
    ToolCall,
    ToolCallEnd,
    ToolSchema,
    UsageUpdate,
)


class _FakeAsyncStream:
    """模拟 OpenAI SDK 返回的异步 SSE 流。"""

    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks
        self.closed = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for c in self._chunks:
            yield c

    async def close(self) -> None:
        self.closed = True


class _FakeOpenAIClient:
    def __init__(self, stream: _FakeAsyncStream) -> None:
        self._stream = stream
        self.last_kwargs: dict | None = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs):
        self.last_kwargs = kwargs
        return self._stream


def _make_chunk(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    choices = []
    if content is not None or tool_calls is not None or finish_reason is not None:
        delta = SimpleNamespace(content=content, tool_calls=tool_calls)
        choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    return SimpleNamespace(choices=choices, usage=usage)


def test_openai_serialization_preserves_tool_pairing():
    """测：内部 Message / ToolSchema 正确转换为 OpenAI / 阿里云百炼兼容请求体"""
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="check ci"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="search_log", arguments={"pattern": "TZ="})],
        ),
        Message(role="tool", tool_call_id="c1", name="search_log", content="L2: TZ=Asia/Shanghai"),
    ]
    serialized = to_openai_messages(msgs)
    assert serialized[2]["tool_calls"][0]["function"]["name"] == "search_log"
    assert '"TZ="' in serialized[2]["tool_calls"][0]["function"]["arguments"]
    assert serialized[3]["tool_call_id"] == "c1"

    tools = to_openai_tools(
        [ToolSchema(name="search_log", description="search", parameters={"type": "object"})]
    )
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "search_log"


async def test_provider_reassembles_fragmented_streaming_tool_calls():
    """测：核心能力 —— 把打碎在多个 SSE chunk 里的 tool_calls 精确拼装成完整 ToolCallEnd"""
    chunks = [
        _make_chunk(content="我先搜一下"),
        _make_chunk(content="日志。"),
        # tool_call index=0 分 3 片到达
        _make_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_0",
                    function=SimpleNamespace(name="search_log", arguments='{"pat'),
                )
            ]
        ),
        _make_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id=None,
                    function=SimpleNamespace(name=None, arguments='tern": "WARNING"'),
                )
            ]
        ),
        _make_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id=None,
                    function=SimpleNamespace(name=None, arguments="}"),
                )
            ]
        ),
        # tool_call index=1 空参数（例如 read_test_report）
        _make_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=1,
                    id="call_1",
                    function=SimpleNamespace(name="read_test_report", arguments=""),
                )
            ],
            finish_reason="tool_calls",
        ),
        # 流末尾的 usage chunk（choices 为空）
        _make_chunk(usage=SimpleNamespace(prompt_tokens=180, completion_tokens=45)),
    ]
    fake_stream = _FakeAsyncStream(chunks)
    fake_client = _FakeOpenAIClient(fake_stream)
    provider = OpenAICompatibleProvider(api_key="test-key", model="qwen-plus", client=fake_client)

    events = [
        ev
        async for ev in provider.stream(
            messages=[Message(role="user", content="诊断")],
            tools=[],
        )
    ]

    # tools=[] 时不传 tools 参数，避免阿里云百炼等兼容接口报 400
    assert "tools" not in fake_client.last_kwargs
    assert fake_stream.closed is True

    text = "".join(ev.delta for ev in events if isinstance(ev, TextDelta))
    assert text == "我先搜一下日志。"

    tool_ends = [ev for ev in events if isinstance(ev, ToolCallEnd)]
    assert len(tool_ends) == 2
    assert tool_ends[0].tool_call == ToolCall(
        id="call_0", name="search_log", arguments={"pattern": "WARNING"}
    )
    assert tool_ends[1].tool_call == ToolCall(
        id="call_1", name="read_test_report", arguments={}
    )

    usage_events = [ev for ev in events if isinstance(ev, UsageUpdate)]
    assert len(usage_events) == 1
    assert usage_events[0].usage.total_tokens == 225

    assert isinstance(events[-1], StreamDone)
    assert events[-1].finish_reason == "tool_calls"


async def test_provider_handles_malformed_json_without_crashing():
    """测：模型流式吐出残缺 JSON 时不崩溃，包装成错误字典交由 ToolExecutor 触发自愈"""
    chunks = [
        _make_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_bad",
                    function=SimpleNamespace(name="read_log_slice", arguments='{"start_line": 10'),
                )
            ],
            finish_reason="tool_calls",
        )
    ]
    fake_client = _FakeOpenAIClient(_FakeAsyncStream(chunks))
    provider = OpenAICompatibleProvider(api_key="test-key", client=fake_client)

    events = [ev async for ev in provider.stream([Message(role="user", content="hi")], [])]
    tool_ends = [ev for ev in events if isinstance(ev, ToolCallEnd)]
    assert len(tool_ends) == 1
    assert "__invalid_json__" in tool_ends[0].tool_call.arguments


async def test_provider_respects_cancel_event_mid_stream():
    """测：流中途触发 cancel_event，立刻停止消费并关闭底层流"""
    chunks = [_make_chunk(content="第一段"), _make_chunk(content="不应该输出")]
    fake_stream = _FakeAsyncStream(chunks)
    fake_client = _FakeOpenAIClient(fake_stream)
    provider = OpenAICompatibleProvider(api_key="test-key", client=fake_client)

    cancel = asyncio.Event()
    events = []
    async for ev in provider.stream([Message(role="user", content="hi")], [], cancel_event=cancel):
        events.append(ev)
        if isinstance(ev, TextDelta):
            cancel.set()

    assert fake_stream.closed is True
    assert isinstance(events[-1], StreamDone)
    assert events[-1].finish_reason == "cancelled"
    assert [ev.delta for ev in events if isinstance(ev, TextDelta)] == ["第一段"]


@pytest.mark.parametrize(
    ("raw_reason", "expected"),
    [
        ("content_filter", "content_filter"),
        (None, "incomplete"),
        ("insufficient_system_resource", "incomplete"),
    ],
)
async def test_provider_never_reports_partial_output_as_stop(raw_reason, expected):
    """回归：被审核截断、缺失或未知的结束原因不能归为 stop，也不发射可能残缺的工具调用"""
    call = SimpleNamespace(
        index=0,
        id="call_0",
        function=SimpleNamespace(name="get_git_diff", arguments="{}"),
    )
    chunks = [
        _make_chunk(content="半截诊断", tool_calls=[call]),
        _make_chunk(content="", finish_reason=raw_reason),
    ]
    provider = OpenAICompatibleProvider(
        api_key="test-key", client=_FakeOpenAIClient(_FakeAsyncStream(chunks))
    )
    events = [ev async for ev in provider.stream([Message(role="user", content="hi")], [])]
    assert not any(isinstance(ev, ToolCallEnd) for ev in events)
    assert events[-1] == StreamDone(finish_reason=expected)
