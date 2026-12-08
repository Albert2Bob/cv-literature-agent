"""
引擎运行时：目录、工厂、SSE 事件流
=================================

这一层是「新老引擎的统一入口」，职责有三：

  1. **目录（ENGINE_CATALOG）**：四条引擎的元数据，前端据此渲染引擎实验室
     与路由切换，不再把引擎信息硬编码在页面里；
  2. **工厂（build_engine）**：按 key 造出对应引擎对象；
  3. **事件流（stream_engine）**：把四种引擎各不相同的输出，统一翻译成同一套
     SSE 文本事件，让前端只认一套协议。

### 四条引擎

    chain         LangChain LCEL：prompt → llm → parser（无工具、最快）
    react         LangChain ReAct：文本 Thought/Action/Action Input + AgentExecutor
    tool_calling  MultiStepAgent 子类：原生 function calling（JSON 动作）
    code          MultiStepAgent 子类：Python 代码动作（CodeAgent）

### SSE 事件协议（新增，与老事件兼容）

    [META]   {...}          引擎元信息（名称 / 工具数 / 最大步数 / 子 Agent / 计划开关）
    [THINK]  文本            模型本轮的推理
    [THINK]  [子Agent] 文本  子 Agent 的推理（managed agents；PLAN/STEP/WARN 同理）
    [PLAN]   文本            计划（planning_interval > 0）
    [CODE]   代码            本步要执行的 Python 代码（仅 code 引擎）
    [STEP]   文本            工具调用 + 观察结果（多行）
    [WARN]   文本            可恢复错误（模型写错格式、工具报错），流继续
    [TOKEN]  文本            流式答案分片（仅 chain 引擎）
    [FINAL]  文本            最终答案
    [ERROR]  文本            致命错误（模型调用失败等）
    [DONE]                   由 sse_response 统一发送

老路由（/api/ai/paper_reader、/api/ai/cv_agent）仍然只发 [THINK]/[STEP]/[FINAL]，
不受这里的影响。
"""
import json
import time
from typing import Any, Iterator

from app.agent.agents import CodeAgent, MultiStepAgent, ToolCallingAgent
from app.agent.bridge import build_agent_tools
from app.agent.condense import HistoryCondenser
from app.agent.managed import DelegationLimits
from app.agent.memory import ActionStep, FinalAnswerStep, PlanningStep
from app.agent.models import OpenAIServerModel
from app.agent.prompts import RESEARCH_INSTRUCTIONS
from app.agent.types import ActionOutput, ModelOutput, SubAgentEvent, ToolCall, ToolOutput
from app.config import Config
from app.logging_conf import get_logger, shorten

log = get_logger("agent.runtime")


# ==============================================================
#  引擎目录（前端的唯一数据源）
# ==============================================================

ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "key": "chain",
        "name": "Chain 直连",
        "family": "langchain",
        "family_label": "LangChain 引擎",
        "chat_type": "doc",
        "route": "/engines/chain",
        "tagline": "一次模型调用，直接流式回答",
        "description": (
            "LangChain LCEL 组合：PromptTemplate → ChatOpenAI → StrOutputParser。"
            "没有工具、没有循环，适合讲解、翻译、概念梳理这类一步到位的任务。"
        ),
        "mechanism": "Prompt → LLM → 文本流",
        "badge": "最快",
        "strengths": ["首字延迟最低", "成本最省", "输出连续、适合长文"],
        "use_cases": ["术语解释", "段落翻译", "公式推导", "论文段落精读"],
        "tools_hint": "无工具",
    },
    {
        "key": "react",
        "name": "ReAct 文本动作",
        "family": "langchain",
        "family_label": "LangChain 引擎",
        "chat_type": "agent",
        "route": "/engines/react",
        "tagline": "Thought / Action / Observation 文本循环",
        "description": (
            "LangChain AgentExecutor + ReAct 模板：模型用纯文本写出 "
            "Thought/Action/Action Input，框架解析后执行工具，直到输出 Final Answer。"
        ),
        "mechanism": "Prompt → LLM(文本动作) → 解析 → 工具 → 观察 → 循环",
        "badge": "基线",
        "strengths": ["实现简单、可解释", "对模型能力要求低", "已有技能路由"],
        "use_cases": ["单工具问答", "知识库检索", "arXiv 检索"],
        "tools_hint": "全部工具（单字符串输入）",
    },
    {
        "key": "tool_calling",
        "name": "ToolCallingAgent",
        "family": "multistep",
        "family_label": "MultiStepAgent 引擎",
        "chat_type": "tool_calling",
        "route": "/engines/tool_calling",
        "tagline": "原生 function calling，结构化参数",
        "description": (
            "手写多步循环 + 模型原生工具调用：每步由模型返回结构化 tool_calls，"
            "引擎校验参数、执行工具、把结果写回结构化记忆。相比 ReAct，不再依赖文本格式。"
        ),
        "mechanism": "Memory → LLM(tool_calls) → 校验 → 工具 → 结构化记忆 → 循环",
        "badge": "推荐",
        "strengths": ["参数结构化，不用 JSON-in-string", "可并行/多工具调用", "可委派检索子 Agent"],
        "use_cases": ["多工具串联", "知识库 + 论文检索", "算力/参数计算"],
        "tools_hint": "主 Agent 工具（JSON Schema）+ 检索子 Agent",
    },
    {
        "key": "code",
        "name": "CodeAgent",
        "family": "multistep",
        "family_label": "MultiStepAgent 引擎",
        "chat_type": "code",
        "route": "/engines/code",
        "tagline": "把 Python 当作动作语言",
        "description": (
            "每一步让模型写一小段 Python：可以在里面循环调用工具、处理返回值、"
            "做中间计算、控制流程，最后用 final_answer() 提交结果。"
            "代码在受限执行器里运行（禁危险模块与 dunder 访问、带超时）。"
        ),
        "mechanism": "Memory → LLM(Thought+Code) → 受限执行器 → Observation → 循环",
        "badge": "最强编排",
        "strengths": ["一次代码编排多个工具", "中间计算不占对话轮次", "可委派检索子 Agent"],
        "use_cases": ["方法对比矩阵", "实验方案 + 显存估算", "批量检索后排序过滤", "数据整理"],
        "tools_hint": "主 Agent 工具（Python 函数）+ 检索子 Agent",
    },
]

ENGINE_KEYS = [item["key"] for item in ENGINE_CATALOG]
_CATALOG_BY_KEY = {item["key"]: item for item in ENGINE_CATALOG}


def get_engine_meta(key: str) -> dict[str, Any]:
    return _CATALOG_BY_KEY.get(key, {})


def engine_chat_type(key: str) -> str:
    """引擎 key → 会话 chat_type（数据库里 sessions.chat_type 的取值）。"""
    return _CATALOG_BY_KEY.get(key, {}).get("chat_type", key)


def engine_key_by_chat_type(chat_type: str) -> str:
    for item in ENGINE_CATALOG:
        if item["chat_type"] == chat_type:
            return item["key"]
    return ""


# ==============================================================
#  模型
# ==============================================================

def build_model() -> OpenAIServerModel:
    """构造新引擎专用模型（独立温度，避免与 Chain 共用 0.7）。"""
    return OpenAIServerModel(
        model_id=Config.DEEPSEEK_MODEL,
        api_base=Config.DEEPSEEK_API_BASE,
        api_key=Config.DEEPSEEK_API_KEY,
        temperature=Config.AGENT_TEMPERATURE,
        max_tokens=Config.AGENT_MAX_TOKENS,
        timeout=Config.AGENT_TIMEOUT,
    )


# ==============================================================
#  引擎工厂
# ==============================================================

# 交给子 Agent 的工具：外部检索是「噪声最大、返回最长、调用次数最多」的一类，
# 放在子 Agent 里做，父 Agent 的上下文只留一份结论报告。
_SCOUT_TOOL_NAMES = {"search_arxiv", "search_semantic_scholar"}

SCOUT_INSTRUCTIONS = """\
你是主 Agent 的文献检索子 Agent。只负责一件事：把检索做扎实，把结果整理清楚。

【职责】
- 用 search_arxiv / search_semantic_scholar 检索论文，必要时调整关键词与数量；
- 把「标题 / 作者 / 年份 / 会议或期刊 / 一句话要点 / 与任务的相关性」整理成清单；
- 只写检索结果里真实存在的信息，不凭记忆补全标题、作者或数字；
- 检索不到就如实说明「没有检索到」，并给出你试过的关键词。

【产出】
按主 Agent 给的 task 组织，尽量详细；不确定的地方明确标注「不确定」。"""


def _context_budget_kwargs() -> dict[str, Any]:
    """
    上下文预算的统一配置出口。

    单独抽出来是因为它要同时喂给**主 Agent 与检索子 Agent**：
    子 Agent 的检索返回往往比主 Agent 更长，如果不带同一套策略，
    子 Agent 自己会先撞窗口，父层只看到一句失败报告。
    """
    return {
        "observation_masking": Config.AGENT_OBS_MASKING,
        "keep_last_observations": Config.AGENT_OBS_KEEP_LAST,
        "observation_max_chars": Config.AGENT_OBS_MAX_CHARS,
        "context_window": Config.AGENT_CONTEXT_WINDOW,
    }


def _make_condenser(model) -> HistoryCondenser | None:
    """
    按配置造历史压缩器（P2）。

    默认返回 None：压缩要额外花一次模型调用，只有把 `AGENT_COMPACT` 打开、
    且实测「掩码后仍经常触顶」时才值得启用。
    """
    if not Config.AGENT_COMPACT:
        return None
    return HistoryCondenser(
        model=model,
        window_tokens=Config.AGENT_CONTEXT_WINDOW,
        trigger_ratio=Config.AGENT_COMPACT_TRIGGER,
        max_failures=Config.AGENT_COMPACT_MAX_FAILURES,
        keep_last_steps=Config.AGENT_OBS_KEEP_LAST,
    )


def _build_delegation(
    tools: list[Any],
) -> tuple[list[Any], list[Any], DelegationLimits]:
    """
    按配置切工具、造子 Agent。

    返回 (留给主 Agent 的工具, 子 Agent 列表, 委派预算)。关闭委派或检索工具不可用时，
    原样返回全部工具、空列表（主 Agent 行为与未启用时完全一致）。
    """
    limits = DelegationLimits(
        max_delegations=Config.AGENT_DELEGATION_MAX,
        max_child_steps=Config.AGENT_DELEGATION_STEPS,
        timeout_seconds=Config.AGENT_DELEGATION_TIMEOUT,
    )
    if not Config.AGENT_MANAGED_AGENTS:
        return tools, [], limits

    scout_tools = [tool for tool in tools if tool.name in _SCOUT_TOOL_NAMES]
    if not scout_tools:
        # MCP 没起来时检索工具不存在，此时委派没有意义
        log.info("委派已开启，但检索工具不可用（MCP 未启动），跳过子 Agent")
        return tools, [], limits

    parent_tools = [tool for tool in tools if tool.name not in _SCOUT_TOOL_NAMES]
    scout_model = build_model()
    scout = ToolCallingAgent(
        tools=scout_tools,
        model=scout_model,
        instructions=SCOUT_INSTRUCTIONS,
        max_steps=Config.AGENT_DELEGATION_STEPS,
        planning_interval=None,
        name="literature_scout",
        description=(
            "外部文献检索子 Agent：在 arXiv / Semantic Scholar 上检索论文，"
            "并把结果整理成「标题 / 作者 / 年份 / 要点 / 相关性」清单。"
            "当任务需要外部论文、最新进展或参考文献时调用它。"
        ),
        delegation_limits=limits,
        # 子 Agent 同样受上下文预算约束（检索返回是最大的观测来源）
        **_context_budget_kwargs(),
        condenser=_make_condenser(scout_model),
        # 子 Agent 同样是 ToolCallingAgent：检索多条关键词时可以并行
        parallel_tools=Config.AGENT_PARALLEL_TOOLS,
        parallel_max=Config.AGENT_PARALLEL_MAX,
    )
    return parent_tools, [scout], limits


def build_engine(engine_key: str, context: str = "", guest: bool = False) -> Any:
    """
    按 key 构造引擎。

    chain 返回 LCEL Runnable；react 返回 AgentExecutor；
    tool_calling / code 返回 MultiStepAgent 实例（可能带一个检索子 Agent）。
    """
    if engine_key not in _CATALOG_BY_KEY:
        raise ValueError(f"未知引擎: {engine_key!r}，可用引擎: {ENGINE_KEYS}")

    if engine_key == "chain":
        from app.llm.chain import DEFAULT_SYSTEM_PROMPT, make_chain

        return make_chain(DEFAULT_SYSTEM_PROMPT, context)

    if engine_key == "react":
        from app.routes.cv_agent import build_agent

        return build_agent(context, guest=True) if guest else build_agent(context)

    if guest:
        if engine_key == "code":
            raise ValueError("访客不能使用代码引擎")
        from app.llm.agent import get_time
        from app.agent.bridge import from_langchain_tools
        tools = from_langchain_tools([get_time])
    else:
        tools = build_agent_tools()
    if not tools:
        log.warning("工具装配为空，%s 将在无工具情况下运行", engine_key)
    if guest:
        parent_tools, managed_agents, delegation_limits = tools, [], DelegationLimits(max_delegations=0)
    else:
        parent_tools, managed_agents, delegation_limits = _build_delegation(tools)
    log.info("引擎 %s 工具装配完成（主 %d / 子 %s）: %s",
             engine_key, len(parent_tools),
             [agent.name for agent in managed_agents] or "无",
             [tool.name for tool in parent_tools])

    model = build_model()
    common = dict(
        tools=parent_tools,
        model=model,
        instructions=RESEARCH_INSTRUCTIONS,
        max_steps=Config.AGENT_MAX_STEPS,
        planning_interval=Config.AGENT_PLANNING_INTERVAL or None,
        managed_agents=managed_agents,
        delegation_limits=delegation_limits,
        # 上下文预算：主 Agent 与子 Agent 共享同一套策略
        **_context_budget_kwargs(),
        condenser=_make_condenser(model),
    )

    if engine_key == "tool_calling":
        # 工具并发只对「一轮多 tool_calls」的 tool_calling 引擎有意义
        return ToolCallingAgent(
            **common,
            parallel_tools=Config.AGENT_PARALLEL_TOOLS,
            parallel_max=Config.AGENT_PARALLEL_MAX,
        )

    # code：受配置开关控制是否允许执行器运行（关闭时把代码动作降级为不可执行）
    return CodeAgent(
        **common,
        additional_authorized_imports=Config.AGENT_CODE_IMPORTS,
        timeout_seconds=Config.AGENT_CODE_TIMEOUT,
    )


# ==============================================================
#  任务拼装
# ==============================================================

def compose_task(message: str, context: str = "") -> str:
    """
    把「本轮问题 + 多轮上下文」拼成 Agent 的任务文本。

    与老引擎的差别：老引擎把上下文塞进 system prompt；新引擎把它放在任务里，
    好处是 system prompt 只由工具与指令决定，语义更稳定（也更好对比）。
    """
    message = (message or "").strip()
    if not context:
        return message
    return (
        f"{message}\n\n"
        "---\n"
        "【对话历史（供理解上下文，不必逐条回应）】\n"
        f"{context}"
    )


# ==============================================================
#  SSE 事件翻译
# ==============================================================

_MAX_OBSERVATION_CHARS = 800


def _json_brief(value: Any, limit: int = 200) -> str:
    """把工具参数压成一行短文本。"""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _format_step(tool_output: ToolOutput) -> str:
    """把一次工具执行格式化成 [STEP] 的多行载荷（前端按前两行解析）。"""
    observation = (tool_output.observation or "").strip()
    if len(observation) > _MAX_OBSERVATION_CHARS:
        observation = observation[:_MAX_OBSERVATION_CHARS] + "\n…（已截断）"
    return (
        f"工具: {tool_output.tool_call.name}\n"
        f"输入: {_json_brief(tool_output.tool_call.arguments)}\n"
        f"结果: {observation}"
    )


def _meta_event(
    engine_key: str,
    tool_count: int,
    managed_agents: list[str] | None = None,
    planning: bool = False,
) -> str:
    meta = get_engine_meta(engine_key)
    family = meta.get("family", "")
    # 前端用它显示「最多 N 步」：react 的上限写死在 AgentExecutor（15），chain 没有循环
    if family == "multistep":
        max_steps = Config.AGENT_MAX_STEPS
    elif engine_key == "react":
        max_steps = 15
    else:
        max_steps = 0

    payload = {
        "engine": engine_key,
        "name": meta.get("name", engine_key),
        "family": family,
        "tools": tool_count,
        "max_steps": max_steps,
        "model": Config.DEEPSEEK_MODEL,
        # 委派与计划都是「引擎能力」，前端可以据此显示徽标
        "managed_agents": managed_agents or [],
        "planning": planning,
    }
    return "[META] " + json.dumps(payload, ensure_ascii=False)


def stream_engine(
    engine_key: str,
    message: str,
    context: str = "",
    session_id: str = "",
    guest: bool = False,
) -> Iterator[str]:
    """
    执行一次对话，产出 SSE 载荷（不带 `data:` 前缀，由 sse_response 包装）。

    所有引擎最终都会：
      1. 先发一条 [META]；
      2. 中间事件按引擎能力发出；
      3. 结束前把 assistant 回答落库并触发摘要。
    """
    if engine_key == "chain":
        yield from _stream_chain(message, context, session_id)
        return
    if engine_key == "react":
        yield from _stream_react(message, context, session_id, guest)
        return
    yield from _stream_multistep(engine_key, message, context, session_id, guest)


# ---------------------------- chain ----------------------------

def _stream_chain(message: str, context: str, session_id: str) -> Iterator[str]:
    from app.llm.chain import stream_chain

    chain = build_engine("chain", context)
    yield _meta_event("chain", 0)

    collected: list[str] = []
    # session_id 传空串：落库统一放在这里做，避免两处都写
    for chunk in stream_chain(chain, message, context, "", None):
        if chunk:
            collected.append(chunk)
            yield f"[TOKEN] {chunk}"

    answer = "".join(collected)
    _persist_assistant(session_id, answer, "chain")


# ---------------------------- react ----------------------------

def _stream_react(message: str, context: str, session_id: str, guest: bool = False) -> Iterator[str]:
    from app.llm.agent import stream_agent

    executor = build_engine("react", context, guest=True) if guest else build_engine("react", context)
    yield _meta_event("react", len(getattr(executor, "tools", []) or []))

    final_answer = ""
    for event in stream_agent(executor, message, "", None):
        if event.startswith("[FINAL]"):
            final_answer = event[len("[FINAL]"):].strip()
        yield event

    _persist_assistant(session_id, final_answer, "react")


# ------------------------ tool_calling / code ------------------------

def _render_child_event(agent_name: str, inner: Any) -> Iterator[str]:
    """
    把子 Agent 的内部事件渲染成带归属前缀的 SSE 事件。

    复用既有前缀（[THINK]/[PLAN]/[STEP]/[WARN]），只在正文前加 `[子 Agent 名]`，
    因此前端无需新增事件类型就能看到「谁在干活」：

        [THINK] [literature_scout] 我先按 3DGS 检索三篇论文……
        [STEP] [literature_scout] 工具: search_arxiv …
    """
    prefix = f"[{agent_name}] "
    if isinstance(inner, ModelOutput):
        text = inner.text.strip()
        if text:
            yield f"[THINK] {prefix}{text}"
    elif isinstance(inner, PlanningStep):
        yield f"[PLAN] {prefix}{inner.plan}"
    elif isinstance(inner, ToolOutput):
        yield "[STEP] " + prefix + _format_step(inner)
    elif isinstance(inner, ActionStep):
        if inner.error is not None:
            yield f"[WARN] {prefix}第 {inner.step_number} 步未成功：{str(inner.error)[:500]}"
    elif isinstance(inner, str):
        # ManagedAgentTool 在失败时会透传一段字符串原因
        yield f"[WARN] {prefix}{inner}"


def _stream_multistep(engine_key: str, message: str, context: str, session_id: str, guest: bool = False) -> Iterator[str]:
    agent: MultiStepAgent = build_engine(engine_key, context, guest=True) if guest else build_engine(engine_key, context)
    delegated = [managed.name for managed in agent.managed_agents.values()]
    yield _meta_event(
        engine_key,
        len(agent.tools),
        managed_agents=delegated,
        planning=agent.planning_interval is not None,
    )

    task = compose_task(message, context)
    final_answer = ""
    final_emitted = False
    started = time.perf_counter()

    log.info("引擎 %s 开始执行: session=%s 问题=%r 主工具=%d 子 Agent=%s 步数上限=%d",
             engine_key, session_id or "(无)", shorten(message, 50),
             len(agent.tools), delegated or "无", agent.max_steps)

    try:
        for output in agent.run(task):
            # 0) 子 Agent 的内部事件（透传 + 加归属前缀）
            if isinstance(output, SubAgentEvent):
                yield from _render_child_event(output.agent, output.event)
                continue

            # 1) 本步模型输出 → 思考
            if isinstance(output, ModelOutput):
                if output.text.strip():
                    yield f"[THINK] {output.text.strip()}"
                continue

            # 2) 计划
            if isinstance(output, PlanningStep):
                yield f"[PLAN] {output.plan}"
                continue

            # 3) 工具调用：Python 动作直接展示代码；普通工具调用等结果一起展示
            if isinstance(output, ToolCall):
                if output.name == "python_interpreter":
                    yield f"[CODE] {output.arguments}"
                continue

            # 4) 工具结果
            if isinstance(output, ToolOutput):
                yield "[STEP] " + _format_step(output)
                continue

            # 5) 一步结束（可能带可恢复错误）
            if isinstance(output, ActionStep):
                if output.error is not None:
                    yield f"[WARN] 第 {output.step_number} 步未成功：{str(output.error)[:500]}"
                continue

            # 6) 本步动作结果
            if isinstance(output, ActionOutput):
                if output.is_final_answer:
                    final_answer = _stringify(output.output)
                    final_emitted = True
                    yield f"[FINAL] {final_answer}"
                continue

            # 7) 收尾（步数用尽时这里兜底）
            if isinstance(output, FinalAnswerStep):
                if not final_emitted:
                    final_answer = _stringify(output.output)
                    final_emitted = True
                    yield f"[FINAL] {final_answer}"
                continue

    except Exception as exc:  # noqa: BLE001 - 转成 SSE 错误事件，同时保留日志
        log.error("引擎 %s 执行失败: %s: %s", engine_key, type(exc).__name__, exc, exc_info=True)
        yield f"[ERROR] {type(exc).__name__}: {exc}"
        return

    elapsed = time.perf_counter() - started
    # 上下文占用：峰值 prompt 是「会不会超窗」的直接指标，压缩次数是「P2 是否真的起作用」
    peak_prompt = max(
        (
            sum(len(m.to_text()) for m in step.model_input_messages)
            for step in agent.memory.steps
            if getattr(step, "model_input_messages", None)
        ),
        default=0,
    )
    log.success(
        "引擎 %s 执行完成: session=%s 步数=%d 输出=%d 字 耗时=%.1fs "
        "峰值prompt=%d字符(≈%d token, 占窗口%.0f%%) 压缩=%d次",
        engine_key, session_id or "(无)", len(agent.memory.steps),
        len(final_answer), elapsed, peak_prompt, peak_prompt // 2,
        (peak_prompt / 2) / max(Config.AGENT_CONTEXT_WINDOW, 1) * 100,
        agent.memory.compaction_count,
    )

    _persist_assistant(session_id, final_answer, engine_key)


# ==============================================================
#  落库
# ==============================================================

def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        return str(value)


def _persist_assistant(session_id: str, answer: str, engine_key: str):
    """保存 assistant 回答并触发摘要（失败只告警，绝不影响对话）。"""
    if not session_id or not answer:
        return
    try:
        from app.chat_history import save_message, update_summary

        save_message(session_id, "assistant", answer)
        update_summary(session_id)
        log.debug("assistant 消息已落库: session=%s 引擎=%s %d 字",
                  session_id, engine_key, len(answer))
    except Exception as exc:  # noqa: BLE001
        log.error("保存 assistant 消息失败: session=%s -> %s", session_id, exc, exc_info=True)


# ==============================================================
#  自检：直接运行本文件可以看引擎目录
# ==============================================================
if __name__ == "__main__":
    import sys

    sys.path.insert(0, Config.BACKEND_DIR)
    from app.utils.console import use_utf8_console

    use_utf8_console()
    for item in ENGINE_CATALOG:
        print(f"[{item['family']}] {item['key']:<12} {item['name']} —— {item['tagline']}")
