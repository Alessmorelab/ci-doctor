import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

from core.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageUpdateEvent,
    ToolCallEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from core.tools import ToolExecutor, ToolResult
from llm.provider import LLMProvider
from llm.types import (
    Message,
    StreamDone,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    UsageUpdate,
)


class AgentLoop:
    """通用异步 Agent 运行时内核（对标 Pi: packages/agent/src/agent-loop.ts）。

    设计红线：
    1. 与具体业务（CI 诊断）完全解耦，只依赖 LLMProvider 和 ToolExecutor。
    2. 永远不直接 print，所有过程通过 AsyncIterator[AgentEvent] 向外发射。
    3. 无论中断（cancel_event）还是运行中插话改向（steering_queue），都严格维护
       assistant(tool_calls) 与 tool(tool_result) 的一一配对，避免污染消息历史。
    """

    def __init__(
        self,
        provider: LLMProvider,
        executor: ToolExecutor,
        system_prompt: str,
    ) -> None:
        self._provider = provider
        self._executor = executor
        self._system_prompt = system_prompt

    async def run(
        self,
        user_input: str,
        *,
        run_id: str | None = None,
        max_turns: int = 12,
        cancel_event: asyncio.Event | None = None,
        steering_queue: asyncio.Queue[str] | None = None,
        event_log_path: Path | None = None,
    ) -> AsyncIterator[AgentEvent]:
        rid = run_id or f"run-{uuid4().hex[:8]}"
        messages: list[Message] = [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=user_input),
        ]
        total_usage = TokenUsage()
        completed_turns = 0

        log_file = None
        if event_log_path is not None:
            event_log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = event_log_path.open("w", encoding="utf-8")

        def _record(event: AgentEvent) -> AgentEvent:
            if log_file is not None:
                log_file.write(event.model_dump_json() + "\n")
                log_file.flush()
            return event

        try:
            yield _record(AgentStartEvent(run_id=rid, task=user_input))

            for turn_index in range(1, max_turns + 1):
                if cancel_event and cancel_event.is_set():
                    yield _record(
                        AgentEndEvent(
                            run_id=rid,
                            stop_reason="aborted",
                            total_turns=completed_turns,
                            total_usage=total_usage,
                        )
                    )
                    return

                yield _record(TurnStartEvent(run_id=rid, turn_index=turn_index))

                # --- 阶段 1：调用 LLM 流式推理（对标 Pi: streamAssistantResponse）---
                text_parts: list[str] = []
                tool_calls: list[ToolCall] = []
                turn_usage = TokenUsage()
                cancelled = False

                async for chunk in self._provider.stream(
                    messages=messages,
                    tools=self._executor.schemas,
                    cancel_event=cancel_event,
                ):
                    if isinstance(chunk, TextDelta):
                        text_parts.append(chunk.delta)
                        yield _record(
                            MessageUpdateEvent(
                                run_id=rid,
                                turn_index=turn_index,
                                delta=chunk.delta,
                            )
                        )
                    elif isinstance(chunk, ToolCallEnd):
                        tool_calls.append(chunk.tool_call)
                        yield _record(
                            ToolCallEvent(
                                run_id=rid,
                                turn_index=turn_index,
                                tool_call_id=chunk.tool_call.id,
                                name=chunk.tool_call.name,
                                arguments=chunk.tool_call.arguments,
                            )
                        )
                    elif isinstance(chunk, UsageUpdate):
                        turn_usage = chunk.usage
                    elif isinstance(chunk, StreamDone) and chunk.finish_reason == "cancelled":
                        cancelled = True

                total_usage = TokenUsage(
                    input_tokens=total_usage.input_tokens + turn_usage.input_tokens,
                    output_tokens=total_usage.output_tokens + turn_usage.output_tokens,
                )
                completed_turns = turn_index

                if cancelled or (cancel_event and cancel_event.is_set()):
                    yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))
                    yield _record(
                        AgentEndEvent(
                            run_id=rid,
                            stop_reason="aborted",
                            total_turns=completed_turns,
                            total_usage=total_usage,
                        )
                    )
                    return

                # 写入本轮 Assistant 消息（必须保留 tool_calls，否则后续 tool_result 无主）
                assistant_msg = Message(
                    role="assistant",
                    content="".join(text_parts),
                    tool_calls=tool_calls,
                )
                messages.append(assistant_msg)

                # --- 阶段 2：判断本轮是否收敛（无工具调用）---
                if not tool_calls:
                    # 如果此刻恰好有用户插话排队，注入后继续下一轮；否则整次 Run 结束
                    steered = _drain_steering(steering_queue)
                    yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))
                    if steered:
                        for text in steered:
                            messages.append(Message(role="user", content=text))
                        continue

                    yield _record(
                        AgentEndEvent(
                            run_id=rid,
                            stop_reason="completed",
                            total_turns=completed_turns,
                            total_usage=total_usage,
                        )
                    )
                    return

                # --- 阶段 3：依次执行工具并回填观察结果（对标 Pi: executeToolCalls）---
                steered_messages: list[str] = []
                for idx, call in enumerate(tool_calls):
                    if cancel_event and cancel_event.is_set():
                        # 即使被取消，也要给尚未执行的 tool_call 补齐 skipped 结果，保持历史合法
                        for remaining in tool_calls[idx:]:
                            messages.append(_skipped_tool_message(remaining, "Aborted by user."))
                        yield _record(
                            TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage)
                        )
                        yield _record(
                            AgentEndEvent(
                                run_id=rid,
                                stop_reason="aborted",
                                total_turns=completed_turns,
                                total_usage=total_usage,
                            )
                        )
                        return

                    yield _record(
                        ToolExecutionStartEvent(
                            run_id=rid,
                            turn_index=turn_index,
                            tool_call_id=call.id,
                            name=call.name,
                            arguments=call.arguments,
                        )
                    )

                    result: ToolResult = await self._executor.execute(call)

                    yield _record(
                        ToolExecutionEndEvent(
                            run_id=rid,
                            turn_index=turn_index,
                            tool_call_id=result.tool_call_id,
                            name=result.name,
                            output=result.content,
                            is_error=result.is_error,
                            duration_ms=result.duration_ms,
                        )
                    )

                    messages.append(
                        Message(
                            role="tool",
                            content=result.content,
                            tool_call_id=result.tool_call_id,
                            name=result.name,
                            is_error=result.is_error,
                        )
                    )

                    # 对标 Pi 的 Steering 机制：每执行完一个工具检查用户是否中途插话改向
                    steered_messages = _drain_steering(steering_queue)
                    if steered_messages:
                        # 跳过本轮剩余未执行工具，但必须补齐 skipped tool_result 维持 API 配对合法
                        for remaining in tool_calls[idx + 1 :]:
                            skipped = _skipped_tool_message(
                                remaining, "Skipped due to queued user steering message."
                            )
                            yield _record(
                                ToolExecutionEndEvent(
                                    run_id=rid,
                                    turn_index=turn_index,
                                    tool_call_id=remaining.id,
                                    name=remaining.name,
                                    output=skipped.content,
                                    is_error=True,
                                    duration_ms=0,
                                )
                            )
                            messages.append(skipped)
                        break

                for text in steered_messages:
                    messages.append(Message(role="user", content=text))

                yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))

            # 超出 max_turns 仍未收敛：安全退出，防止死循环烧干 Token
            yield _record(
                AgentEndEvent(
                    run_id=rid,
                    stop_reason="max_turns",
                    total_turns=completed_turns,
                    total_usage=total_usage,
                )
            )
        finally:
            if log_file is not None:
                log_file.close()


def _drain_steering(queue: asyncio.Queue[str] | None) -> list[str]:
    if queue is None:
        return []
    drained: list[str] = []
    while not queue.empty():
        drained.append(queue.get_nowait())
    return drained


def _skipped_tool_message(call: ToolCall, reason: str) -> Message:
    return Message(
        role="tool",
        content=reason,
        tool_call_id=call.id,
        name=call.name,
        is_error=True,
    )
