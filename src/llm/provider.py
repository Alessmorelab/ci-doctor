import asyncio
from llm.types import Message,ToolSchema,LLMStreamEvent
from typing import Protocol
from collections.abc import AsyncIterator

# 屏蔽厂商SDK差异
class LLMProvider(Protocol):
    def stream(
            self,
            messages: list[Message],
            tools: list[ToolSchema],
            cancel_event: asyncio.Event | None = None,
            )-> AsyncIterator [LLMStreamEvent]:...