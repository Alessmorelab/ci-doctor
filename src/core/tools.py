import asyncio
import time
from abc import ABC,abstractmethod
from pydantic import BaseModel,ValidationError
from typing import Any
from llm.types import ToolSchema,ToolCall


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    content: str
    is_error: bool=False
    duration_ms: int=0

class BaseTool(ABC):
    name: str
    description: str
    args_schema: type[BaseModel]
    timeout_sec: float = 10.0

    def to_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.args_schema.model_json_schema(),
        )

    @abstractmethod
    async def execute(self, args: Any) -> str: ...


DEFAULT_MAX_OUTPUT_CHARS = 4000


def truncate_output(text: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    # 按比例截取头部和尾部，避免 max_chars 较小时出现负数
    head_chars = int(max_chars * 0.5)
    tail_chars = int(max_chars * 0.375)

    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""

    # 计算被忽略的字符数
    omitted_chars = len(text) - head_chars - tail_chars

    # 拼接中间的提示语（加上换行符，让大模型能清楚看出来这是截断）
    omitted_msg = f"\n\n... 已省略 {omitted_chars} 字符，请缩小查询范围 ...\n\n"

    # 返回最终的拼接结果
    return head + omitted_msg + tail


class ToolExecutor:
    def __init__(self, tools: list[BaseTool], max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> None:
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self._max_output_chars = max_output_chars

    @property
    def schemas(self) -> list[ToolSchema]:
        return [t.to_schema() for t in self._tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        start = time.perf_counter()

        # 内部辅助函数，用于统一计算耗时并返回错误结果（避免重复写时间计算代码）
        def _error_result(msg: str) -> ToolResult:
            duration = int((time.perf_counter() - start) * 1000)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=msg,
                is_error=True,
                duration_ms=duration,
            )

        # 找工具
        tool = self._tools.get(call.name)
        if not tool:
            return _error_result(f"Unknown tool: {call.name}")

        try:
            # 利用 Pydantic 的模型校验，把大模型生成的字典参数 (call.arguments) 变成强类型对象
            parsed_args = tool.args_schema.model_validate(call.arguments)
        except ValidationError as e:
            # 捕获 Pydantic 校验错误，将详细的错误信息原样返回给大模型
            return _error_result(f"Invalid arguments for tool '{call.name}':\n{e}")

        # 执行工具（带超时控制和全面的异常捕获）
        try:
            # 使用 asyncio.wait_for 设置超时，防止某个工具卡死拖垮整个 Agent
            raw_output = await asyncio.wait_for(
                tool.execute(parsed_args),
                timeout=tool.timeout_sec,
            )
        except asyncio.TimeoutError:
            return _error_result(f"Tool execution timed out after {tool.timeout_sec} seconds.")
        except Exception as e:
            # 兜底捕获：无论工具内部发生什么花式报错（KeyError, NetworkError等），绝不抛给外层
            return _error_result(f"Tool execution failed: {type(e).__name__} - {str(e)}")

        # 正常输出截断并返回
        # 确保转成字符串（因为大模型只能接收文本），然后经过截断器
        output_str = str(raw_output)
        truncated = truncate_output(output_str, self._max_output_chars)

        duration = int((time.perf_counter() - start) * 1000)
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=truncated,
            is_error=False,
            duration_ms=duration,
        )