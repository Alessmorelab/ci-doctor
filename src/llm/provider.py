import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Protocol

from openai import AsyncOpenAI

from llm.types import (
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

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


# 屏蔽厂商 SDK 差异（对标 pi-ai）
class LLMProvider(Protocol):
    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamEvent]: ...


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """把内部厂商无关的 Message 转换成 OpenAI 兼容协议格式（兼容阿里云百炼/DeepSeek/OpenAI）。"""
    payload: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role in ("system", "user"):
            payload.append({"role": msg.role, "content": msg.content})
        elif msg.role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            payload.append(item)
        elif msg.role == "tool":
            tool_item: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or "",
                "content": msg.content,
            }
            if msg.name:
                tool_item["name"] = msg.name
            payload.append(tool_item)
    return payload


def to_openai_tools(tools: list[ToolSchema]) -> list[dict[str, Any]]:
    """把内部 ToolSchema 列表转换成 OpenAI function calling 工具声明。"""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _parse_tool_arguments(raw_args: str) -> dict[str, Any]:
    """解析模型流式拼出来的 JSON 参数。

    架构防御：如果模型吐出残缺/非法 JSON，不直接崩溃，而是包装成非法字典，
    交由下游 ToolExecutor 的 Pydantic 校验统一转成 is_error=True 回喂给模型自愈。
    """
    text = raw_args.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"__invalid_json__": text, "__parse_error__": str(exc)}
    if isinstance(parsed, dict):
        return parsed
    return {"__non_object_json__": parsed}


class OpenAICompatibleProvider:
    """基于 OpenAI 兼容协议的流式适配器（默认对接阿里云百炼 DashScope，也支持 DeepSeek/OpenAI 等）。

    核心难点（对标 pi-ai）：
    大模型在 SSE 流式返回 tool_calls 时，单个工具调用的 id / name / arguments JSON 字符串
    会被打碎到多个 chunk 中按 index 逐步下发。这里按 index 建缓冲区增量拼接，等流结束再
    统一解析成完整的 ToolCallEnd 事件往上抛。
    """

    def __init__(
        self,
        api_key: str,
        model: str = "qwen-plus",
        base_url: str = DASHSCOPE_BASE_URL,
        *,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._client = client or AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        if cancel_event and cancel_event.is_set():
            yield StreamDone(finish_reason="cancelled")
            return

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": to_openai_messages(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            # 注意：阿里云百炼等接口在 tools=[] 时可能报错，仅在非空时传入
            kwargs["tools"] = to_openai_tools(tools)

        response_stream = await self._client.chat.completions.create(**kwargs)

        # 按 tool_call 的 index 维护增量拼装缓冲区：index -> {"id", "name", "arguments"}
        tool_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None

        try:
            async for chunk in response_stream:
                if cancel_event and cancel_event.is_set():
                    close_fn = getattr(response_stream, "close", None)
                    if close_fn is not None:
                        await close_fn()
                    yield StreamDone(finish_reason="cancelled")
                    return

                # 1. 捕获流末尾携带的真实 Token 用量
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    yield UsageUpdate(
                        usage=TokenUsage(
                            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                        )
                    )

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue

                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason

                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                # 2. 流式文本片段：立刻向下游发射，降低首字延迟
                content_piece = getattr(delta, "content", None)
                if content_piece:
                    yield TextDelta(delta=content_piece)

                # 3. 流式工具调用片段：按 index 增量累积，等流结束再一次性校验拼装
                delta_tool_calls = getattr(delta, "tool_calls", None) or []
                for tc_delta in delta_tool_calls:
                    idx = getattr(tc_delta, "index", 0)
                    buf = tool_buffers.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    tc_id = getattr(tc_delta, "id", None)
                    if tc_id:
                        buf["id"] = tc_id
                    fn = getattr(tc_delta, "function", None)
                    if fn is not None:
                        fn_name = getattr(fn, "name", None)
                        if fn_name:
                            buf["name"] += fn_name
                        fn_args = getattr(fn, "arguments", None)
                        if fn_args:
                            buf["arguments"] += fn_args
        finally:
            close_fn = getattr(response_stream, "close", None)
            if close_fn is not None:
                await close_fn()

        # 若模型因达到输出上限（finish_reason == "length"）被截断：
        # 绝不发射残缺的 ToolCallEnd，直接向上报告 length，由 Loop 安全收敛而非误执行半截工具调用
        if finish_reason == "length":
            yield StreamDone(finish_reason="length")
            return

        # 只有明确的正常结束才算完整回答。被审核截断、缺失或未知的结束原因都不能归为 stop，
        # 否则半截诊断会被当成最终结论（甚至发布到 PR）；此时的工具调用同样不可信，不发射。
        if finish_reason not in ("stop", "tool_calls", "function_call"):
            yield StreamDone(
                finish_reason="content_filter"
                if finish_reason == "content_filter"
                else "incomplete"
            )
            return

        # 流结束：按 index 顺序发射完整的 ToolCallEnd
        for idx in sorted(tool_buffers.keys()):
            buf = tool_buffers[idx]
            tc = ToolCall(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"],
                arguments=_parse_tool_arguments(buf["arguments"]),
            )
            yield ToolCallEnd(tool_call=tc)

        normalized_reason = (
            "tool_calls"
            if tool_buffers or finish_reason != "stop"
            else "stop"
        )
        yield StreamDone(finish_reason=normalized_reason)
