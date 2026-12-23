import asyncio
from collections.abc import AsyncIterator

from pydantic import BaseModel, Field

from llm.types import (
    FinishReason,
    LLMStreamEvent,
    Message,
    StreamDone,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolSchema,
    UsageUpdate,
)


class ScriptedTurn(BaseModel):
    """描述假模型在某一轮要输出的内容，用于 100% 确定性测试。"""

    text_chunks: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(
        default_factory=lambda: TokenUsage(input_tokens=100, output_tokens=40)
    )
    finish_reason: FinishReason | None = None
    delay_sec: float = 0.0


class MockLLMProvider:
    """脚本化假模型：按预定剧本逐轮吐流式事件，并记录每次收到的 messages 快照。"""

    def __init__(self, turns: list[ScriptedTurn]) -> None:
        self._turns = list(turns)
        self._call_index = 0
        # 记录每一轮实际发给模型的完整消息列表（深拷贝快照），供单测断言上下文回填是否正确
        self.recorded_requests: list[list[Message]] = []
        self.recorded_tools: list[list[str]] = []  # 每一轮可用的工具名

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        self.recorded_requests.append([m.model_copy(deep=True) for m in messages])
        self.recorded_tools.append([t.name for t in tools])

        if self._call_index >= len(self._turns):
            raise RuntimeError(
                f"MockLLMProvider ran out of scripted turns (called {self._call_index + 1} times)."
            )

        turn = self._turns[self._call_index]
        self._call_index += 1

        if turn.delay_sec > 0:
            await asyncio.sleep(turn.delay_sec)

        for chunk in turn.text_chunks:
            if cancel_event and cancel_event.is_set():
                yield StreamDone(finish_reason="cancelled")
                return
            yield TextDelta(delta=chunk)

        if turn.finish_reason in ("length", "content_filter", "incomplete"):
            yield UsageUpdate(usage=turn.usage)
            yield StreamDone(finish_reason=turn.finish_reason)
            return

        if turn.finish_reason == "cancelled":
            yield StreamDone(finish_reason="cancelled")
            return

        for tc in turn.tool_calls:
            if cancel_event and cancel_event.is_set():
                yield StreamDone(finish_reason="cancelled")
                return
            yield ToolCallEnd(tool_call=tc)

        yield UsageUpdate(usage=turn.usage)
        finish_reason = turn.finish_reason or ("tool_calls" if turn.tool_calls else "stop")
        yield StreamDone(finish_reason=finish_reason)
