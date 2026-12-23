from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field, TypeAdapter
from llm.types import TokenUsage


def _utc_now() -> datetime:
    # 故意用 timezone.utc，绝不犯 case_01 里的低级错误 :)
    return datetime.now(timezone.utc)


class BaseAgentEvent(BaseModel):
    run_id: str
    timestamp: datetime = Field(default_factory=_utc_now)


class AgentStartEvent(BaseAgentEvent):
    type: Literal["agent_start"] = "agent_start"
    task: str


class TurnStartEvent(BaseAgentEvent):
    type: Literal["turn_start"] = "turn_start"
    turn_index: int

class MessageUpdateEvent(BaseAgentEvent):
    type: Literal["message_update"] = "message_update"
    turn_index: int
    delta: str

class ToolCallEvent(BaseAgentEvent):
    type: Literal["tool_call"] = "tool_call"
    turn_index: int
    tool_call_id: str
    name: str
    arguments: dict[str, Any]

class ToolExecutionStartEvent(BaseAgentEvent):
    type: Literal["tool_execution_start"] = "tool_execution_start"
    turn_index: int
    tool_call_id: str
    name: str
    arguments: dict[str, Any]

class ToolExecutionEndEvent(BaseAgentEvent):
    type: Literal["tool_execution_end"] = "tool_execution_end"
    turn_index: int
    tool_call_id: str
    name: str
    output: str
    is_error: bool
    duration_ms: int

class CompactionEvent(BaseAgentEvent):
    type: Literal["compaction_event"] = "compaction_event"
    before_tokens: int
    after_tokens: int
    first_kept_id: str

class TurnEndEvent(BaseAgentEvent):
    type: Literal["turn_end"] = "turn_end"
    turn_index: int
    usage: TokenUsage

class AgentEndEvent(BaseAgentEvent):
    type: Literal["agent_end"] = "agent_end"
    stop_reason: Literal[
        "completed",
        "max_turns",
        "aborted",
        "max_output_tokens",
        "content_filter",
        "incomplete",
    ]
    total_turns: int
    total_usage: TokenUsage
    # 答案是在轮数用尽、工具已停用的最后一轮给出的，取证可能不充分
    hit_turn_limit: bool = False


AgentEvent = Annotated[
    AgentStartEvent | TurnStartEvent | MessageUpdateEvent
    | ToolCallEvent | ToolExecutionStartEvent | ToolExecutionEndEvent
    | CompactionEvent | TurnEndEvent | AgentEndEvent,
     Field(discriminator="type"),
 ]

AGENT_EVENT_ADAPTER = TypeAdapter(AgentEvent)