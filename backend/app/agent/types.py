"""
Agent 基础数据类型
==================

对应 smolagents 中分散在 `models.py`（ChatMessage / 角色 / 工具调用）、
`monitoring.py`（TokenUsage / Timing）与 `agents.py`（ActionOutput / ToolOutput）
里的那些小 dataclass。

本项目把它们集中到一个文件，原因很简单：这些类型是「引擎内部的语言」，
被 memory / agents / models / runtime 同时引用，集中放最好读。

与 smolagents 的差异：
  - 去掉多模态相关字段（image / audio），本项目是纯文本科研问答；
  - `ChatMessage` 额外提供 `to_text()`，方便把「块状 content」压平成字符串。
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.agent.utils import get_dict_from_nested_dataclasses, make_json_serializable


# ==============================================================
#  角色 / 消息
# ==============================================================

class MessageRole(str, Enum):
    """
    消息角色。

    TOOL_CALL / TOOL_RESPONSE 不是 OpenAI 的角色，而是 Agent 记忆里的「伪角色」：
    smolagents 会在渲染成真正请求时把它们降维成 assistant / user 的纯文本。
    这么做的目的是：无论底层模型是否支持 `tool` 角色，记忆都能原样喂给任何模型。
    """
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL_CALL = "tool-call"
    TOOL_RESPONSE = "tool-response"

    @classmethod
    def roles(cls) -> list[str]:
        return [r.value for r in cls]


@dataclass
class ChatMessageToolCallFunction:
    arguments: Any
    name: str
    description: str | None = None


@dataclass
class ChatMessageToolCall:
    function: ChatMessageToolCallFunction
    id: str
    type: str = "function"

    def __str__(self) -> str:
        return f"Call: {self.id}: Calling {self.function.name} with arguments: {self.function.arguments}"

    def dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": make_json_serializable(self.function.arguments),
            },
        }


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def dict(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass
class ChatMessage:
    """一条模型消息：可能是纯文本，也可能带 tool_calls。"""
    role: MessageRole
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[ChatMessageToolCall] | None = None
    raw: Any | None = None          # 原始 API 返回，调试用
    token_usage: TokenUsage | None = None

    def to_text(self) -> str:
        """把 content 压平成纯文本（块状 content 只取 text 块）。"""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = []
        for block in self.content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)

    def render_as_markdown(self) -> str:
        """在日志里展示用（照抄 smolagents）。"""
        rendered = self.to_text()
        if self.tool_calls:
            rendered += "\n".join(
                f"调用工具 {tc.function.name}({tc.function.arguments})" for tc in self.tool_calls
            )
        return rendered

    def dict(self) -> dict:
        return get_dict_from_nested_dataclasses(self, ignore_key="raw")

    @classmethod
    def from_dict(cls, data: dict, raw: Any | None = None, token_usage: TokenUsage | None = None) -> "ChatMessage":
        tool_calls = None
        if data.get("tool_calls"):
            tool_calls = [
                ChatMessageToolCall(
                    function=ChatMessageToolCallFunction(
                        name=tc["function"]["name"], arguments=tc["function"]["arguments"]
                    ),
                    id=tc["id"],
                    type=tc.get("type", "function"),
                )
                for tc in data["tool_calls"]
            ]
        return cls(
            role=MessageRole(data["role"]),
            content=data.get("content"),
            tool_calls=tool_calls,
            raw=raw,
            token_usage=token_usage,
        )


# ==============================================================
#  计时 / 单步产物
# ==============================================================

@dataclass
class Timing:
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    @property
    def duration_ms(self) -> int:
        end = self.end_time if self.end_time is not None else time.time()
        return int((end - self.start_time) * 1000)

    def dict(self) -> dict:
        return {"start_time": self.start_time, "end_time": self.end_time, "duration_ms": self.duration_ms}


@dataclass
class ToolCall:
    """一次工具调用（memory 与事件流都用它）。"""
    name: str
    arguments: Any
    id: str


@dataclass
class ActionOutput:
    """一步的最终产物；`is_final_answer=True` 表示任务结束。"""
    output: Any
    is_final_answer: bool


@dataclass
class ToolOutput:
    """一次工具执行的结果。"""
    id: str
    output: Any
    is_final_answer: bool
    observation: str
    tool_call: ToolCall


@dataclass
class ModelOutput:
    """
    模型本轮的原始输出文本。

    它不是 smolagents 里的类型，是本项目新增的**流式事件**：
    `MultiStepAgent._step_stream()` 产出它，runtime 把它映射成 SSE 的 `[THINK]`。
    有了它，前端才能在「工具还没跑完」时就把思考过程显示出来，
    而不用等 ActionStep（那要等到这一步全部结束）。
    """
    text: str
    step_number: int | None = None


@dataclass
class SubAgentEvent:
    """
    子 Agent 事件（managed agents 专用）。

    父 Agent 把「另一条 MultiStepAgent 的运行」当作一次工具调用。
    为了不让子 Agent 的执行过程变成黑盒，`ManagedAgentTool` 会把子 Agent
    产出的原始事件（ModelOutput / ToolOutput / PlanningStep …）包一层再交出去，
    runtime 据此渲染成「[THINK] [literature_scout] …」这种带归属的 SSE 事件。

    为什么包一层而不是直接透传：
      - 父层要知道「这条事件是谁说的」，否则嵌套展示会混在一起；
      - 以后要不要给子 Agent 单独开 SSE 前缀，只改 runtime 一处。
    """
    agent: str
    event: Any
