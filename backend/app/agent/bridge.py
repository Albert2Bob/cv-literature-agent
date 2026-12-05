"""
LangChain 工具桥
===============

需求里明确要求：**toolcallingagent 的代码要对标 LangChain 的 tools**，
方便后面拿同一批工具、同一个问题对比两种引擎的工具调用表现。

要做到「公平对比」，关键不是把工具重写一遍，而是：

    工具只定义一次（LangChain `@tool` / StructuredTool）
        ├── 旧引擎直接使用
        └── 新引擎通过 `from_langchain_tool()` 投影成 `Tool`

这样两个引擎面对的是**同一份函数体、同一份描述、同一份参数 schema**，
差异只剩「引擎怎么让模型发起调用」。这正是性能对比需要的自变量控制。

反向投影 `to_langchain_tool()` 也提供了：将来若想把新引擎里用 `@tool`
定义的工具（smolagents 风格）接到旧引擎上，不用重写。
"""
import json
from typing import Any

from app.agent.tools import Tool
from app.agent.utils import is_valid_name
from app.config import Config
from app.logging_conf import get_logger, shorten

log = get_logger("agent.bridge")

# 与 LangChain 工具描述对齐的截断长度（硬上限，兜底用）
MAX_TOOL_RESULT_CHARS = 12000

# 按工具声明观测预算（写回 Agent 记忆时的字符上限）。
# 检索类工具返回的是「多条论文 + 摘要」，是上下文预算的主要消耗者；
# 计算/时间类工具天然很短，给个小上限即可（防止模型把整段文档当参数塞回来）。
# 未列出的工具用 Agent 默认上限（Config.AGENT_OBS_MAX_CHARS）。
TOOL_OBSERVATION_CHARS: dict[str, int] = {
    "search_arxiv": 6000,
    "search_semantic_scholar": 6000,
    "cv_rag_search": 6000,
    "read_skill": 6000,
    "gpu_status": 4000,
    "calc": 2000,
    "get_time": 500,
    "list_skills": 2000,
}

# 明确声明「只读、无共享可变状态、可与同轮其它工具并行」的工具。
# 新增工具默认不并行：确认安全后再把名字加到这里（或给项目内的 Tool 设 parallel_safe=True）。
#
# 注意：两个 MCP 检索工具是**只读**的，但当前 MCP 适配层是「每次调用新建事件循环」
# （mcp_tools.py:260），并行会放大跨 loop 共享 session 的隐患。等常驻事件循环
# 落地后，这里的并行才是完全无风险的。
PARALLEL_SAFE_TOOL_NAMES = {
    "get_time",
    "calc",
    "gpu_status",
    "cv_rag_search",
    # 只读网络检索
    "search_arxiv",
    "search_semantic_scholar",
    "list_skills",
    "read_skill",
}


# ==============================================================
#  LangChain → 本项目 Tool
# ==============================================================

def _json_schema_inputs(schema: dict) -> dict[str, dict]:
    """把 JSON Schema 的 properties 转成 Tool.inputs。"""
    inputs: dict[str, dict] = {}
    for name, spec in (schema.get("properties") or {}).items():
        spec = spec or {}
        input_spec: dict[str, Any] = {
            "type": _normalize_json_type(spec.get("type")),
            "description": (spec.get("description") or spec.get("title") or name).strip(),
        }
        # LangChain 会把「有默认值」的参数放进默认值字段，这里当作可选
        if "default" in spec and spec["default"] is not None:
            input_spec["nullable"] = True
        inputs[name] = input_spec
    return inputs


def _normalize_json_type(json_type: Any) -> str:
    if isinstance(json_type, list):
        json_type = next((t for t in json_type if t != "null"), "string")
    mapping = {
        "string": "string",
        "integer": "integer",
        "number": "number",
        "boolean": "boolean",
        "array": "array",
        "object": "object",
        "null": "null",
    }
    return mapping.get(str(json_type), "any")


def _pydantic_inputs(args_schema: Any) -> dict[str, dict]:
    """pydantic 模型（LangChain 工具的另一种 args_schema 形态）→ inputs。"""
    fields: dict[str, Any] = {}
    if hasattr(args_schema, "model_fields"):        # pydantic v2
        fields = dict(args_schema.model_fields)
    elif hasattr(args_schema, "__fields__"):        # pydantic v1
        fields = dict(args_schema.__fields__)

    inputs: dict[str, dict] = {}
    for name, field in fields.items():
        annotation = getattr(field, "annotation", None)
        type_name = _annotation_type(annotation)
        description = getattr(field, "description", None) or name
        inputs[name] = {"type": type_name, "description": str(description)}
        default = getattr(field, "default", None)
        if default is not None and str(default) not in ("PydanticUndefined", "Ellipsis"):
            inputs[name]["nullable"] = True
    return inputs


def _annotation_type(annotation: Any) -> str:
    name = getattr(annotation, "__name__", None) or str(annotation)
    mapping = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
               "list": "array", "dict": "object", "List": "array", "Dict": "object"}
    return mapping.get(name, "string")


def _extract_inputs(lc_tool: Any) -> dict[str, dict]:
    """从 LangChain 工具里提取参数定义（兼容 args dict / pydantic schema / 纯字符串三种）。"""
    args = getattr(lc_tool, "args", None)
    if isinstance(args, dict) and args:
        return _json_schema_inputs({"properties": args})

    args_schema = getattr(lc_tool, "args_schema", None)
    if isinstance(args_schema, dict) and args_schema.get("properties"):
        return _json_schema_inputs(args_schema)
    if args_schema is not None:
        inputs = _pydantic_inputs(args_schema)
        if inputs:
            return inputs

    # ReAct 风格的「单字符串输入」工具（例如 mcp_tools 包装后的工具）
    return {"input": {"type": "string", "description": "工具的字符串输入"}}


def _is_single_string_input(lc_tool: Any) -> bool:
    """
    是否为「单字符串输入」工具（例如 mcp_tools 包装出来的 MCP 工具）。

    这类工具的 args_schema 只有一个 `input` 字段，LangChain 的 StructuredTool
    只有在**位置传参**（invoke("文本")）时才会把它交给 func(input)；
    如果传 dict（invoke({"input": ...})），它会把 `input` 当关键字参数展开，
    而包装函数的形参名是 `action_input`，于是抛
    `TypeError: _call() got an unexpected keyword argument 'input'`。
    """
    args = getattr(lc_tool, "args", None)
    return isinstance(args, dict) and list(args.keys()) == ["input"]


def _call_langchain_tool(lc_tool: Any, arguments: dict[str, Any]) -> Any:
    """调用 LangChain 工具，并把返回值统一成字符串（超长截断）。"""
    if _is_single_string_input(lc_tool):
        # 单字符串工具只能位置传参（见 _is_single_string_input 的说明）。
        # 模型可能写成 {"input": ...}（按 schema）、{"query": ...}（按语义）
        # 或直接给一个字符串，这里统一收敛成一个字符串。
        if isinstance(arguments, dict):
            if "input" in arguments:
                value = arguments["input"]
            elif len(arguments) == 1:
                value = next(iter(arguments.values()))
            else:
                value = arguments
        else:
            value = arguments

        # 单字符串工具只吃字符串：dict / list 之类的结构化值序列化成 JSON 再传
        # （MCP 包装层正好会把 JSON 字符串解析回多参数字典）
        if value is None:
            payload = ""
        elif isinstance(value, str):
            payload = value
        else:
            payload = json.dumps(value, ensure_ascii=False)
        result = lc_tool.invoke(payload)
    else:
        result = lc_tool.invoke(arguments)

    text = result if isinstance(result, str) else str(result)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + f"\n…（结果过长已截断，原长 {len(text)} 字符）"
    return text


def from_langchain_tool(lc_tool: Any, parallel_safe: bool = False) -> Tool:
    """
    把一个 LangChain 工具投影成本项目的 Tool。

    函数体不重写，只是换一层「协议适配」：名称、描述、参数 schema 全部沿用，
    调用时转交给 `lc_tool.invoke(...)`。

    `parallel_safe=True` 表示该工具只读、无共享可变状态，允许与同轮其它工具并行。
    """
    name = getattr(lc_tool, "name", "")
    if not is_valid_name(name):
        raise ValueError(f"LangChain 工具名 {name!r} 不是合法标识符，无法投影给 CodeAgent")

    description = (getattr(lc_tool, "description", "") or "").strip() or name
    inputs = _extract_inputs(lc_tool)

    class LangChainToolWrapper(Tool):
        # 先占位，类创建后立即用真实值覆盖（Tool 的类级自检在定义时就跑了一次）
        name = "_pending_tool"
        description = "_pending_tool"
        output_type = "string"
        inputs: dict = {}
        parallel_safe = False

        # forward 是 **kwargs 形式，无法与 inputs 一一对应，跳过签名校验
        skip_forward_signature_validation = True

        def __init__(self):
            super().__init__()
            self.is_initialized = True
            self._lc_tool = lc_tool

        def forward(self, *args, **kwargs):
            # 模型有时对单参数工具直接给一个值（ToolCallingAgent 的 arguments 是字符串），
            # 此时把位置参数映射到唯一那个参数名上。
            if args:
                if len(args) == 1 and len(self.inputs) == 1 and not kwargs:
                    return _call_langchain_tool(self._lc_tool, {next(iter(self.inputs)): args[0]})
                raise TypeError(
                    f"工具 {self.name} 只接受关键字参数，收到 {len(args)} 个位置参数"
                )
            return _call_langchain_tool(self._lc_tool, kwargs)

    LangChainToolWrapper.name = name
    LangChainToolWrapper.description = description
    LangChainToolWrapper.inputs = inputs
    LangChainToolWrapper.parallel_safe = bool(parallel_safe)
    LangChainToolWrapper.max_observation_chars = TOOL_OBSERVATION_CHARS.get(name)
    LangChainToolWrapper.__name__ = f"LangChainTool_{name}"
    # 用真实 schema 再自检一次（参数形状、名字合法性）
    LangChainToolWrapper._validate_class_definition()

    log.debug("LangChain 工具已投影: %s 参数=%s 可并行=%s",
              name, list(inputs), "是" if parallel_safe else "否")
    return LangChainToolWrapper()


def from_langchain_tools(lc_tools: list[Any]) -> list[Tool]:
    """
    批量投影，单个工具出错不影响其它工具（降级运行）。

    `parallel_safe` 由 `PARALLEL_SAFE_TOOL_NAMES` 白名单决定：
    只有明确只读的工具允许与同一轮其它工具并行，其余一律串行。
    """
    projected: list[Tool] = []
    for lc_tool in lc_tools:
        try:
            name = getattr(lc_tool, "name", "")
            projected.append(from_langchain_tool(
                lc_tool, parallel_safe=name in PARALLEL_SAFE_TOOL_NAMES
            ))
        except Exception as exc:  # noqa: BLE001
            log.warning("工具 %s 投影失败，已跳过: %s",
                        getattr(lc_tool, "name", "?"), shorten(str(exc), 120))
    return projected


# ==============================================================
#  本项目 Tool → LangChain 工具（反向，便于将来做对照实验）
# ==============================================================

def to_langchain_tool(tool: Tool):
    """把本项目的 Tool 包成 LangChain StructuredTool。"""
    from langchain_core.tools import StructuredTool
    from pydantic import create_model

    fields: dict[str, Any] = {}
    for name, spec in tool.inputs.items():
        python_type = {
            "string": str, "integer": int, "number": float, "boolean": bool,
            "array": list, "object": dict,
        }.get(spec.get("type"), str)
        default = None if spec.get("nullable") else ...
        fields[name] = (python_type, default)

    args_model = create_model(f"{_camel(tool.name)}Args", **fields)

    def _run(**kwargs):
        return tool(**kwargs)

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=args_model,
        func=_run,
    )


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_")) or "Tool"


# ==============================================================
#  工具装配：与旧引擎共享同一份
# ==============================================================

def build_langchain_tools() -> list[Any]:
    """
    装配当前环境可用的全部 LangChain 工具（缺哪个就跳过哪个，不阻断整体）。

    顺序与 `routes/cv_agent.build_agent()` 保持一致：
        基础（get_time / calc / gpu_status）
        RAG（cv_rag_search）
        MCP（search_arxiv 等）
        技能（list_skills / read_skill）
    """
    tools: list[Any] = []

    from app.llm.agent import calc, get_time, gpu_status

    tools += [get_time, calc, gpu_status]

    # ---- RAG ----
    # RAG_ENABLED=0 时不 import app.llm.rag（会连带加载 torch），直接跳过。
    if Config.RAG_ENABLED:
        try:
            from app.llm.rag import RAG_TOOLS

            tools += list(RAG_TOOLS)
        except Exception as exc:  # noqa: BLE001
            log.warning("RAG 工具未启用（知识库不可用）: %s", shorten(str(exc), 160))

    # ---- MCP ----
    try:
        from app.llm.mcp_tools import get_mcp_tools

        mcp_tools = get_mcp_tools()
        if mcp_tools:
            tools += list(mcp_tools)
            log.debug("MCP 工具已加载: %s", [t.name for t in mcp_tools])
    except Exception as exc:  # noqa: BLE001
        log.warning("MCP 工具未启用（服务端未启动时正常）: %s", shorten(str(exc), 160))

    # ---- 技能 ----
    try:
        from app.llm.skill_middleware import SkillsMiddleware

        middleware = SkillsMiddleware(sources=[Config.SKILLS_DIR])
        tools += middleware.get_tools()
        log.debug("技能已加载: %s", middleware.list_skill_names())
    except Exception as exc:  # noqa: BLE001
        log.warning("技能中间件不可用: %s", shorten(str(exc), 160))

    log.debug("已装配 %d 个 LangChain 工具: %s", len(tools), [getattr(t, "name", "?") for t in tools])
    return tools


def build_agent_tools() -> list[Tool]:
    """装配新引擎使用的工具（同一批 LangChain 工具的投影）。"""
    return from_langchain_tools(build_langchain_tools())
