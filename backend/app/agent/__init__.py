"""
手写 Agent 引擎（MultiStepAgent）
================================

这是本项目**第二条 Agent 引擎**，设计思路借鉴 HuggingFace 的 smolagents：
不依赖 LangChain 的 AgentExecutor，自己实现「多步循环 + 记忆 + 工具协议 +
动作语言」，以便：

  1. 每一步都可读、可调试、可回放（不再是一个黑盒 executor）；
  2. 支持两种动作语言：原生 tool_calls 与 Python 代码；
  3. 与 LangChain 引擎共用同一批工具，方便做工具调用性能对比。

### 模块地图

    types.py     基础数据类型：ChatMessage / ToolCall / ActionOutput / Timing …
    memory.py    记忆与步骤模型：TaskStep / ActionStep / PlanningStep / AgentMemory
    tools.py     统一工具协议：Tool / @tool / ToolCollection / validate_tool_arguments
    managed.py   子 Agent 委派：ManagedAgentTool / DelegationBudget / DelegationLimits
    models.py    模型层：Model 抽象 + OpenAIServerModel（DeepSeek 兼容）
    executor.py  受限 Python 执行器（CodeAgent 的动作引擎）
    prompts.py   提示词模板（中文科研版，结构沿用 smolagents）
    agents.py    MultiStepAgent（多步循环）+ ToolCallingAgent + CodeAgent
    bridge.py    LangChain 工具 ↔ 本项目 Tool 的双向投影 + 工具装配
    runtime.py   引擎目录 + 工厂 + SSE 事件流

### 一分钟看懂继承关系

    MultiStepAgent（抽象：只管「多步怎么转」）
        ├── ToolCallingAgent（每步：调模型 → 拿 tool_calls → 执行工具）
        └── CodeAgent        （每步：调模型 → 抽代码 → 执行器跑 → 读 observation）
"""
from app.agent.agents import CodeAgent, MultiStepAgent, ToolCallingAgent
from app.agent.errors import (
    AgentError,
    AgentExecutionError,
    AgentGenerationError,
    AgentMaxStepsError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
)
from app.agent.memory import (
    ActionStep,
    AgentMemory,
    FinalAnswerStep,
    PlanningStep,
    SystemPromptStep,
    TaskStep,
)
from app.agent.managed import DelegationBudget, DelegationLimits, ManagedAgentTool
from app.agent.models import Model, OpenAIServerModel, ScriptedModel
from app.agent.runtime import (
    ENGINE_CATALOG,
    ENGINE_KEYS,
    build_engine,
    build_model,
    engine_chat_type,
    get_engine_meta,
    stream_engine,
)
from app.agent.tools import FinalAnswerTool, Tool, ToolCollection, tool, validate_tool_arguments
from app.agent.types import (
    ActionOutput,
    ChatMessage,
    ModelOutput,
    SubAgentEvent,
    Timing,
    TokenUsage,
    ToolCall,
    ToolOutput,
)

__all__ = [
    # 引擎
    "MultiStepAgent", "ToolCallingAgent", "CodeAgent",
    "ENGINE_CATALOG", "ENGINE_KEYS", "build_engine", "build_model",
    "engine_chat_type", "get_engine_meta", "stream_engine",
    # 记忆 / 类型
    "ActionStep", "AgentMemory", "FinalAnswerStep", "PlanningStep",
    "SystemPromptStep", "TaskStep",
    "ActionOutput", "ChatMessage", "ModelOutput", "SubAgentEvent",
    "Timing", "TokenUsage", "ToolCall", "ToolOutput",
    # 工具 / 模型
    "Tool", "ToolCollection", "FinalAnswerTool", "tool", "validate_tool_arguments",
    "Model", "OpenAIServerModel", "ScriptedModel",
    # 子 Agent 委派
    "ManagedAgentTool", "DelegationBudget", "DelegationLimits",
    # 异常
    "AgentError", "AgentExecutionError", "AgentGenerationError", "AgentMaxStepsError",
    "AgentParsingError", "AgentToolCallError", "AgentToolExecutionError",
]
