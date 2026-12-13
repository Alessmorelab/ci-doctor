import asyncio
import json

from core.session import CompactionEntry, MessageEntry, SessionManager
from llm.provider import LLMProvider
from llm.types import Message, StreamDone, TextDelta

COMPACTION_SYSTEM_PROMPT = """你负责为 CI 故障诊断 Agent 压缩早期对话历史，节省上下文窗口。
请输出一份精炼、结构化的摘要，必须保留：
1. 已确认的失败测试用例、报错类型与核心堆栈摘要；
2. 已经查到的关键证据（必须保留精确文件名和行号，例如 ci.log:L2、src/billing/invoice.py）；
3. 已经排除的错误方向（避免后续重复查同一段日志）；
4. 当前尚未验证的假设和下一步计划。
丢弃冗长的原始日志全文和重复寒暄，控制在 300 字以内。"""


def estimate_message_tokens(msg: Message) -> int:
    """零依赖 Token 粗估（中英文混合场景按约 3 字符 ≈ 1 token 保守估算）。"""
    chars = len(msg.content)
    for tc in msg.tool_calls:
        chars += len(tc.name) + len(json.dumps(tc.arguments, ensure_ascii=False))
    return max(1, chars // 3 + 4)


def estimate_context_tokens(messages: list[Message]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def find_safe_cut_index(
    entries: list[MessageEntry],
    keep_recent_tokens: int,
) -> int | None:
    """选择安全压缩切分点（返回 first_kept 在 entries 里的下标）。

    核心红线（对标 Pi Compaction）：
    绝对不能把一对 assistant(tool_calls) 和 tool(tool_result) 从中间切开！
    如果切分点落在 role="tool" 上，必须继续往前挪，直到落在非 tool 节点上，
    确保保留段不会出现“无主 tool_result”，被压缩段也不会出现“缺少回执的 tool_call”。
    """
    if len(entries) < 2:
        return None

    # 1. 从末尾往前累计，尽量保留最近 keep_recent_tokens 的原始消息
    kept_tokens = 0
    cut_idx = len(entries) - 1
    for idx in range(len(entries) - 1, -1, -1):
        kept_tokens += estimate_message_tokens(entries[idx].message)
        cut_idx = idx
        if kept_tokens >= keep_recent_tokens:
            break

    # 2. 安全边界修正：绝不让保留段以 role="tool" 开头
    while cut_idx > 0 and entries[cut_idx].message.role == "tool":
        cut_idx -= 1

    # 如果一路退到了 0，说明整段都在同一组 tool 交互里或消息太少，暂不压缩
    if cut_idx == 0:
        return None

    return cut_idx


def _format_entries_for_summary(
    prior_summary: str | None,
    entries: list[MessageEntry],
) -> str:
    parts: list[str] = []
    if prior_summary:
        parts.append(f"[已有前序摘要]\n{prior_summary}")

    for entry in entries:
        msg = entry.message
        if msg.role == "assistant" and msg.tool_calls:
            calls = ", ".join(f"{tc.name}({tc.arguments})" for tc in msg.tool_calls)
            parts.append(f"ASSISTANT: {msg.content} [tool_calls: {calls}]".strip())
        elif msg.role == "tool":
            tag = "ERROR" if msg.is_error else "OK"
            parts.append(f"TOOL({msg.name or msg.tool_call_id}, {tag}): {msg.content}")
        else:
            parts.append(f"{msg.role.upper()}: {msg.content}")

    return "\n\n".join(parts)


async def maybe_compact(
    session: SessionManager,
    provider: LLMProvider,
    *,
    system_prompt: str,
    max_context_tokens: int,
    keep_recent_tokens: int = 800,
    cancel_event: asyncio.Event | None = None,
) -> CompactionEntry | None:
    """检查当前上下文是否超预算；若超限则调用模型压缩早期消息并追加 CompactionEntry。"""
    current_context = session.build_context(system_prompt)
    before_tokens = estimate_context_tokens(current_context)
    if before_tokens <= max_context_tokens:
        return None

    prior_comp, active_entries = session.get_active_window()
    cut_idx = find_safe_cut_index(active_entries, keep_recent_tokens)
    if cut_idx is None:
        return None

    to_summarize = active_entries[:cut_idx]
    first_kept = active_entries[cut_idx]
    transcript = _format_entries_for_summary(
        prior_comp.summary if prior_comp else None,
        to_summarize,
    )

    summary_messages = [
        Message(role="system", content=COMPACTION_SYSTEM_PROMPT),
        Message(
            role="user",
            content=f"请将以下早期排障记录浓缩为结构化摘要：\n\n{transcript}",
        ),
    ]

    summary_parts: list[str] = []
    stream_finish_reason: str | None = None
    async for chunk in provider.stream(
        messages=summary_messages,
        tools=[],
        cancel_event=cancel_event,
    ):
        if isinstance(chunk, TextDelta):
            summary_parts.append(chunk.delta)
        elif isinstance(chunk, StreamDone):
            stream_finish_reason = chunk.finish_reason

    # 原子性提交红线：只有摘要流完整正常结束（finish_reason == "stop"）且未被取消时才落盘，
    # 严禁把半截/截断摘要写成 CompactionEntry 覆盖早期关键证据
    if (
        stream_finish_reason != "stop"
        or (cancel_event and cancel_event.is_set())
    ):
        return None

    summary = "".join(summary_parts).strip()
    if not summary:
        return None

    # 计算压缩后的新上下文估算 Token
    projected_messages = [
        Message(role="system", content=system_prompt),
        Message(
            role="user",
            content=f"[Conversation summary of earlier turns]\n{summary}",
        ),
        *[e.message for e in active_entries[cut_idx:]],
    ]
    after_tokens = estimate_context_tokens(projected_messages)

    return session.append_compaction(
        summary=summary,
        first_kept_id=first_kept.id,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
    )
