import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

from core.compaction import maybe_compact
from core.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    CompactionEvent,
    MessageUpdateEvent,
    ToolCallEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from core.session import SessionManager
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

FINAL_TURN_PROMPT = """已到最后一轮，工具已停用，不要再请求调用工具。
请仅根据以上已经取得的证据，立即给出最终答案，并严格沿用之前要求的输出格式和语言。
证据不足以确认的部分，请在答案中明确说明，不要编造。"""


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
        session: SessionManager | None = None,
        compaction_threshold_tokens: int | None = None,
        keep_recent_tokens: int = 800,
    ) -> AsyncIterator[AgentEvent]:
        rid = run_id or f"run-{uuid4().hex[:8]}"
        active_session = session if session is not None else SessionManager(path=None)
        if user_input:
            active_session.append_message(Message(role="user", content=user_input))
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

                # --- 阶段 0：检查上下文预算，必要时执行安全 Compaction（对标 Pi）---
                if compaction_threshold_tokens is not None:
                    comp_entry = await maybe_compact(
                        active_session,
                        self._provider,
                        system_prompt=self._system_prompt,
                        max_context_tokens=compaction_threshold_tokens,
                        keep_recent_tokens=keep_recent_tokens,
                        cancel_event=cancel_event,
                    )
                    if comp_entry is not None:
                        yield _record(
                            CompactionEvent(
                                run_id=rid,
                                before_tokens=comp_entry.before_tokens,
                                after_tokens=comp_entry.after_tokens,
                                first_kept_id=comp_entry.first_kept_id,
                            )
                        )

                # --- 阶段 1：从会话树当前 leaf_id 组装视图，调用 LLM 流式推理 ---
                messages = active_session.build_context(self._system_prompt)
                # 最后一轮停用工具并要求作答，否则已取得的证据会随 max_turns 一起作废。
                # 提示只加进本次请求，不写入会话，避免恢复会话后误导后续追问。
                is_final_turn = turn_index == max_turns and turn_index > 1
                if is_final_turn:
                    messages.append(Message(role="user", content=FINAL_TURN_PROMPT))
                text_parts: list[str] = []
                tool_calls: list[ToolCall] = []
                turn_usage = TokenUsage()
                cancelled = False
                partial_stop_reason: str | None = None

                async for chunk in self._provider.stream(
                    messages=messages,
                    tools=[] if is_final_turn else self._executor.schemas,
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
                    elif isinstance(chunk, StreamDone):
                        if chunk.finish_reason == "cancelled":
                            cancelled = True
                        elif chunk.finish_reason == "length":
                            partial_stop_reason = "max_output_tokens"
                        elif chunk.finish_reason in ("content_filter", "incomplete"):
                            partial_stop_reason = chunk.finish_reason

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

                # 输出不完整（触及 max_tokens、被内容审核截断或流提前结束）：
                # 不误当作 completed，也不执行半截 tool_calls
                if partial_stop_reason is not None:
                    if text_parts:
                        active_session.append_message(
                            Message(role="assistant", content="".join(text_parts))
                        )
                    yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))
                    yield _record(
                        AgentEndEvent(
                            run_id=rid,
                            stop_reason=partial_stop_reason,
                            total_turns=completed_turns,
                            total_usage=total_usage,
                        )
                    )
                    return

                # 工具已停用却仍请求调用：没有得到答案，按 max_turns 结束。
                # 不保存这些 tool_calls，否则历史里会留下没有结果的调用。
                if is_final_turn and tool_calls:
                    if text_parts:
                        active_session.append_message(
                            Message(role="assistant", content="".join(text_parts))
                        )
                    yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))
                    break

                # 写入本轮 Assistant 消息（必须保留 tool_calls，否则后续 tool_result 无主）
                assistant_msg = Message(
                    role="assistant",
                    content="".join(text_parts),
                    tool_calls=tool_calls,
                )
                active_session.append_message(assistant_msg)

                # --- 阶段 2：判断本轮是否收敛（无工具调用）---
                if not tool_calls:
                    # 如果此刻恰好有用户插话排队，注入后继续下一轮；否则整次 Run 结束
                    steered = _drain_steering(steering_queue)
                    yield _record(TurnEndEvent(run_id=rid, turn_index=turn_index, usage=turn_usage))
                    if steered:
                        for text in steered:
                            active_session.append_message(Message(role="user", content=text))
                        continue

                    yield _record(
                        AgentEndEvent(
                            run_id=rid,
                            stop_reason="completed",
                            total_turns=completed_turns,
                            total_usage=total_usage,
                            hit_turn_limit=is_final_turn,
                        )
                    )
                    return

                # --- 阶段 3：依次执行工具并回填观察结果（对标 Pi: executeToolCalls）---
                steered_messages: list[str] = []
                for idx, call in enumerate(tool_calls):
                    if cancel_event and cancel_event.is_set():
                        # 即使被取消，也要给尚未执行的 tool_call 补齐 skipped 结果，保持历史合法
                        for remaining in tool_calls[idx:]:
                            active_session.append_message(
                                _skipped_tool_message(remaining, "Aborted by user.")
                            )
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

                    # WAL 预写原则：先把 tool 结果落盘到 session.jsonl，再向外 yield 结束事件；
                    # 防止调用方收到 ToolExecutionEndEvent 后立刻关闭迭代器导致 session 缺失该 tool_result
                    active_session.append_message(
                        Message(
                            role="tool",
                            content=result.content,
                            tool_call_id=result.tool_call_id,
                            name=result.name,
                            is_error=result.is_error,
                        )
                    )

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

                    # 对标 Pi 的 Steering 机制：每执行完一个工具检查用户是否中途插话改向
                    steered_messages = _drain_steering(steering_queue)
                    if steered_messages:
                        # 跳过本轮剩余未执行工具，同样先落盘 skipped tool_result 再 yield 事件
                        for remaining in tool_calls[idx + 1 :]:
                            skipped = _skipped_tool_message(
                                remaining, "Skipped due to queued user steering message."
                            )
                            active_session.append_message(skipped)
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
                        break

                for text in steered_messages:
                    active_session.append_message(Message(role="user", content=text))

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
