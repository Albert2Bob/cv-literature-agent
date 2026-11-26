"""
模型层（Model）
==============

对应 `smolagents/models.py` 的 `Model` 抽象 + `OpenAIServerModel`，
只保留「OpenAI 兼容端点 + 文本消息」这一条路径。

### 为什么不用项目里现成的 `app.llm.llm`（ChatOpenAI）

1. 新引擎的记忆是 `ChatMessage`（带 `tool-call` / `tool-response` 伪角色），
   如果走 LangChain，就要先把它们转成 LangChain 的 message 对象，多一层损耗；
2. `ChatOpenAI` 把 tool_calls 归一化成了自己的 `AIMessageChunk`，再拆回 OpenAI
   原生结构属于二次转换，容易丢 id；
3. Agent 对格式稳定性要求高，需要独立的 `temperature`（默认 0.2），
   而共享的 `llm` 固定 0.7（Chain 场景更合适）。

`openai` SDK 本来就在 `requirements.txt` 里（langchain-openai 的依赖），
所以直连不增加任何依赖。

### 角色降维（关键设计）

记忆里有 `tool-call` / `tool-response` 两种伪角色，发请求前统一转换：

    tool-call      → assistant（"Calling tools: [...]"）
    tool-response  → user     （"Observation: ..."）

这样无论模型是否支持原生 `tool` 角色，同一份记忆都能直接喂进去；
而原生 function calling 返回的 `tool_calls` 只用于**解析动作**，不参与历史回放。
"""
import uuid
from abc import ABC, abstractmethod
from typing import Any

from app.agent.errors import AgentGenerationError
from app.agent.tools import Tool
from app.agent.types import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    TokenUsage,
)
from app.agent.utils import (
    parse_json_if_needed,
    parse_tool_call_blobs,
    remove_content_after_stop_sequences,
)

# 伪角色 → 真实角色（与 smolagents 的 tool_role_conversions 一致）
TOOL_ROLE_CONVERSIONS = {
    MessageRole.TOOL_CALL: MessageRole.ASSISTANT,
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}


def get_clean_message_list(
    message_list: list[ChatMessage | dict],
    role_conversions: dict[MessageRole, MessageRole] | None = None,
) -> list[dict[str, Any]]:
    """
    把 Agent 记忆渲染成 OpenAI chat messages。

    两件事：
      1. 角色降维（tool-call → assistant，tool-response → user）；
      2. 合并相邻同角色消息（OpenAI 不要求，但能省 token、也让模型不太容易被
         「连续两条 user」搞混）。空文本消息直接丢掉。

    与 smolagents 的差异：本项目没有多模态内容，content 一律压平成字符串。
    """
    role_conversions = role_conversions or TOOL_ROLE_CONVERSIONS
    output: list[dict[str, Any]] = []

    for message in message_list:
        if isinstance(message, dict):
            message = ChatMessage.from_dict(message)

        role = role_conversions.get(message.role, message.role)
        text = message.to_text().strip()
        if not text:
            continue

        if output and output[-1]["role"] == role.value:
            output[-1]["content"] += "\n" + text
        else:
            output.append({"role": role.value, "content": text})

    return output


def get_tool_calls_from_text(
    text: str, tool_name_key: str = "name", tool_arguments_key: str = "arguments"
) -> list[ChatMessageToolCall]:
    """
    从纯文本里解析工具调用（模型没走原生 function calling 时的兜底）。

    支持四种形态（见 `utils.parse_tool_call_blobs`）：标准 JSON、带 function 包装的
    JSON、调用数组、Python repr（单引号）。返回的 arguments 已经被解析成 dict/值。

    这层容错在 DeepSeek 上很关键：它有时会模仿历史里的工具调用记录来「调用工具」，
    产生 `[{'name': 'calc', 'arguments': {'expr': '1+1'}}]` 这种非标准文本。
    """
    calls = parse_tool_call_blobs(text)
    result: list[ChatMessageToolCall] = []
    for call in calls:
        name = call.get(tool_name_key) or call.get("name")
        arguments = call.get(tool_arguments_key, call.get("arguments"))
        if isinstance(arguments, str):
            arguments = parse_json_if_needed(arguments)
        result.append(
            ChatMessageToolCall(
                id=str(uuid.uuid4()),
                type="function",
                function=ChatMessageToolCallFunction(name=str(name), arguments=arguments),
            )
        )
    return result


def get_tool_call_from_text(
    text: str, tool_name_key: str = "name", tool_arguments_key: str = "arguments"
) -> ChatMessageToolCall:
    """单调用版本（保留给旧调用点）。"""
    return get_tool_calls_from_text(text, tool_name_key, tool_arguments_key)[0]


def supports_stop_parameter(model_id: str) -> bool:
    """部分推理模型（o3/o4/gpt-5/grok）不支持 `stop` 参数（照抄 smolagents）。"""
    import re

    model_name = model_id.split("/")[-1]
    if model_name == "o3-mini":
        return True
    openai_pattern = r"(o3(?:$|[-.].*)|o4(?:$|[-.].*)|gpt-5.*)"
    grok_pattern = r"([A-Za-z][A-Za-z0-9_-]*\.)?grok-[A-Za-z0-9][A-Za-z0-9_.-]*"
    pattern = rf"^({openai_pattern}|{grok_pattern})$"
    return not re.match(pattern, model_name)


# ==============================================================
#  抽象基类
# ==============================================================

class Model(ABC):
    """
    所有模型实现的共同接口。子类只需要实现 `generate()`。
    """

    def __init__(
        self,
        model_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_name_key: str = "name",
        tool_arguments_key: str = "arguments",
        **kwargs,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tool_name_key = tool_name_key
        self.tool_arguments_key = tool_arguments_key
        self.kwargs = kwargs

    @property
    def supports_stop_parameter(self) -> bool:
        return supports_stop_parameter(self.model_id or "")

    def _prepare_completion_kwargs(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        tool_choice: str | dict | None = "auto",
        custom_role_conversions: dict[MessageRole, MessageRole] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """把 Agent 侧的参数整理成 openai SDK 需要的 kwargs。"""
        completion_kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": get_clean_message_list(messages, role_conversions=custom_role_conversions),
        }

        if self.temperature is not None:
            completion_kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            completion_kwargs["max_tokens"] = self.max_tokens

        if stop_sequences is not None and self.supports_stop_parameter:
            completion_kwargs["stop"] = stop_sequences

        if tools_to_call_from:
            completion_kwargs["tools"] = [tool.to_openai_schema() for tool in tools_to_call_from]
            if tool_choice is not None:
                completion_kwargs["tool_choice"] = tool_choice

        # 调用方临时参数优先级最高
        completion_kwargs.update(kwargs)
        return completion_kwargs

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        """给定 messages，返回模型的一条消息。"""
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> ChatMessage:
        return self.generate(*args, **kwargs)

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        """
        原生 tool_calls 为空时，尝试从文本里解析一次工具调用。

        找不到就抛 AssertionError —— 由 ToolCallingAgent 决定是「当成最终回答」
        还是「报格式错误重试」。
        """
        message.role = MessageRole.ASSISTANT
        if not message.tool_calls:
            content = message.to_text()
            if not content:
                raise AssertionError("模型既没有返回内容，也没有返回工具调用")
            message.tool_calls = get_tool_calls_from_text(
                content, self.tool_name_key, self.tool_arguments_key
            )
        for tool_call in message.tool_calls:
            tool_call.function.arguments = parse_json_if_needed(tool_call.function.arguments)
        return message


# ==============================================================
#  OpenAI 兼容实现（DeepSeek）
# ==============================================================

class OpenAIServerModel(Model):
    """
    连接任何 OpenAI 兼容端点（本项目用 DeepSeek）。

    参数：
        model_id:   模型名，如 deepseek-chat
        api_base:   兼容端点，如 https://api.deepseek.com/v1
        api_key:    API Key
        temperature: 采样温度（Agent 建议 0.2 左右）
        max_tokens: 单次生成上限
        timeout:    单次请求超时（秒）
        tool_choice: "auto" / "required" / "none"，默认 auto
    """

    def __init__(
        self,
        model_id: str,
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        tool_choice: str | dict | None = "auto",
        client: Any | None = None,
        **kwargs,
    ):
        super().__init__(
            model_id=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        self.api_base = api_base
        self.api_key = api_key
        self.timeout = timeout
        self.tool_choice = tool_choice
        self._client = client   # 允许注入（单测里用假 client，不碰网络）

    @property
    def client(self):
        """惰性创建 openai 客户端：import 本模块时不要求有 API Key。"""
        if self._client is None:
            try:
                import openai
            except ModuleNotFoundError as exc:  # pragma: no cover - requirements 已固定
                raise ModuleNotFoundError("缺少 openai 依赖：pip install 'openai>=1.104.2,<3'") from exc
            self._client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=2,
            )
        return self._client

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            tools_to_call_from=tools_to_call_from,
            tool_choice=self.tool_choice,
            **kwargs,
        )

        try:
            response = self.client.chat.completions.create(**completion_kwargs)
        except Exception as exc:  # noqa: BLE001 - 统一包成 AgentGenerationError（致命）
            raise AgentGenerationError(f"模型调用失败: {type(exc).__name__}: {exc}") from exc

        choice = response.choices[0]
        content = choice.message.content
        if stop_sequences and not self.supports_stop_parameter:
            content = remove_content_after_stop_sequences(content, stop_sequences)

        usage = getattr(response, "usage", None)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=choice.message.tool_calls,
            raw=response,
            token_usage=TokenUsage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ) if usage else None,
        )

    def __repr__(self) -> str:
        return f"<OpenAIServerModel model_id={self.model_id} base={self.api_base}>"


# ==============================================================
#  单测/离线演示用的假模型
# ==============================================================

class ScriptedModel(Model):
    """
    按脚本返回预设输出的假模型。

    用途：离线验证 MultiStepAgent 的循环、记忆渲染、代码解析与执行，
    不消耗 API 额度、不依赖网络。`responses` 可以是字符串（转成 ChatMessage），
    也可以是 ChatMessage；用完后循环使用最后一条。
    """

    def __init__(self, responses: list[Any], **kwargs):
        super().__init__(model_id="scripted", **kwargs)
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        self.calls.append(get_clean_message_list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        item = self.responses[index]
        if isinstance(item, ChatMessage):
            return item
        return ChatMessage(role=MessageRole.ASSISTANT, content=str(item), token_usage=TokenUsage(10, 10))
