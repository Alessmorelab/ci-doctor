from typing import Annotated,Any,Literal
from pydantic import BaseModel,Field

class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str,Any] = Field(default_factory=dict)

class ToolSchema(BaseModel):
    name: str
    description: str
    parameters: dict[str,Any] #JSON Schema（后面直接从Pydantic生成）

class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

class Message(BaseModel):
    role: Literal["system","user","assistant","tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None #tool名称
    is_error: bool = False #仅 role = "tool"时有意义： 错误即观测

# LLM流式输出事件 Provider向上吐给Agentloop的统一格式
class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str

class ToolCallEnd(BaseModel):
    type: Literal["tool_call_end"] = "tool_call_end"
    tool_call: ToolCall

class UsageUpdate(BaseModel):
    type: Literal["usage_update"] = "usage_update"
    usage: TokenUsage

# content_filter：输出被厂商内容审核中途截断；
# incomplete：流结束却没有给出可识别的结束原因（连接提前断开、厂商资源不足等）
FinishReason = Literal[
    "stop", "tool_calls", "length", "cancelled", "content_filter", "incomplete"
]

class StreamDone(BaseModel):
    type: Literal["stream_done"] = "stream_done"
    finish_reason: FinishReason = "stop"

LLMStreamEvent = Annotated[
    TextDelta | ToolCallEnd | UsageUpdate | StreamDone,
    Field(discriminator="type"),
]