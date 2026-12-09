import asyncio
from mailbox import Message
from typing import Protocol


# 屏蔽厂商SDK差异
class LLMProvider(Protocol):
    def stream(
            self,
            messages: list[Message],
            tools: list[ToolSchema],
            cancel_event: asyncio.Event | None = None,
            )-> AsyncIterator [LLMStreamEvent]:...