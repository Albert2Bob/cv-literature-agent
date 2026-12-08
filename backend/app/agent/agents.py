"""
MultiStepAgent 内核：多步循环 + 两种动作语言
==========================================

**本文件是整个新引擎的主干**，结构与 `smolagents/agents.py` 一一对应：

    MultiStepAgent（抽象）
        ├── run() / _run_stream()   ← 「多步运行」全在这里，只写一次
        ├── write_memory_to_messages()
        ├── provide_final_answer()
        └── _step_stream()          ← 抽象：每一步怎么调模型、怎么执行动作
                ├── ToolCallingAgent  （原生 function calling / JSON 动作）
                └── CodeAgent         （Python 代码动作 + 受限执行器）

一句话概括这个设计：**循环属于父类，动作语言属于子类**。
父类不知道「动作」长什么样，只知道子类会吐出
`ModelOutput` / `ToolCall` / `ToolOutput` / `ActionOutput` 这几种事件；
子类不知道「循环怎么转、什么时候停」，只管「这一步怎么产出动作」。

这正是需求里说的：MultiStepAgent 负责管理多步运行，每一步具体怎么调用模型、
执行动作由子类实现。

### 与 smolagents 的差异（都能在代码里一眼看到）

| 项 | smolagents | 本项目 | 原因 |
|---|---|---|---|
| 流式 | `generate_stream` token 级 | 每步一次非流式 `generate` | DeepSeek 上 token 级收益有限；步骤级事件已经够前端展示进度 |
| 多模态 | image/audio 全套 | 全部去掉 | 纯文本科研问答 |
| managed_agents | 子智能体，可多层嵌套 | 支持，但**深度固定为 1** | 多层委派的 token 与调试成本指数上升 |
| 委派预算 | 无（只有父层 `max_steps`） | 次数 / 子步数 / 墙钟三重预算 | 父层步数数不到子 Agent，必须显式兜底 |
| 计划模板 | 每个 agent 的 YAML 各一份 | 同样按动作语言分两套 | 计划里展示的工具形态要与实际动作语言一致 |
| CodeAgent 记忆 | model_output + tool_calls 双份代码 | tool_calls 不参与渲染 | 省 token，避免同一段代码在上下文里出现两次 |
| 文本兜底 | 解析失败即报错重试 | 工具调用解析失败时可把文本当最终答案 | DeepSeek 经常直接回答问题而不调 final_answer |
"""
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from typing import Any, Generator

from app.agent.errors import (
    AgentError,
    AgentExecutionError,
    AgentGenerationError,
    AgentMaxStepsError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
)
from app.agent.executor import (
    BASE_BUILTIN_MODULES,
    DEFAULT_TIMEOUT_SECONDS,
    LocalPythonExecutor,
    PythonExecutor,
)
from app.agent.managed import DelegationBudget, DelegationLimits, ManagedAgentTool
from app.agent.memory import (
    ActionStep,
    AgentMemory,
    CallbackRegistry,
    FinalAnswerStep,
    PlanningStep,
    SystemPromptStep,
    TaskStep,
)
from app.agent.models import Model
from app.agent.condense import HistoryCondenser
from app.agent.prompts import (
    CODE_AGENT_TEMPLATES,
    CODE_BLOCK_CLOSING,
    CODE_BLOCK_OPENING,
    TOOL_CALLING_TEMPLATES,
)
from app.agent.tools import (
    FinalAnswerTool,
    Tool,
    validate_tool_arguments,
)
from app.agent.types import (
    ActionOutput,
    ChatMessage,
    MessageRole,
    ModelOutput,
    Timing,
    ToolCall,
    ToolOutput,
)
from app.agent.utils import (
    fix_final_answer_code,
    is_valid_name,
    parse_code_blobs,
    parse_json_if_needed,
    populate_template,
    truncate_content,
)
from app.logging_conf import get_logger, shorten

log = get_logger("agent.core")

# 计划步骤的 end 标记：部分模型不会遵守 stop_sequence，落库前再兜底清一次
END_PLAN_TAG = "<end_plan>"

# 兼容两种模板键：system_prompt / planning / managed_agent / final_answer
EMPTY_TEMPLATES: dict[str, Any] = {
    "system_prompt": "",
    "planning": {
        "initial_plan": "",
        "update_plan_pre_messages": "",
        "update_plan_post_messages": "",
    },
    "managed_agent": {"task": "", "report": ""},
    "final_answer": {"pre_messages": "", "post_messages": ""},
}


# ==============================================================
#  MultiStepAgent：多步循环
# ==============================================================

class MultiStepAgent(ABC):
    """
    多步 Agent 基类（ReAct 循环的工程化实现）。

    参数：
        tools:              可用工具列表（会自动补上 final_answer）
        model:              模型（`Model` 实例）
        prompt_templates:   提示词模板字典，默认由子类提供
        instructions:       领域指令，渲染进 system prompt 的 custom_instructions
        max_steps:          最大步数（护栏，防死循环）
        step_callbacks:     每步结束后的回调（日志/落库/审计）
        planning_interval:  每隔几步插入一次计划（None 表示不做计划）
        managed_agents:     可以委派的子 Agent（深度固定为 1，见 `managed.py`）
        delegation_limits:  委派预算（次数 / 子步数 / 墙钟）；默认 2 次 / 3 步 / 90s
        provide_run_summary: 子 Agent 报告后是否附一段工作摘要（便于父层复核）
        name / description:  作为「子 Agent」被委派时必填（description 决定何时被调用）
        final_answer_checks: 提交答案前的校验函数列表
    """

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        prompt_templates: dict[str, Any] | None = None,
        instructions: str | None = None,
        max_steps: int = 8,
        step_callbacks: list | dict | None = None,
        planning_interval: int | None = None,
        managed_agents: list["MultiStepAgent"] | None = None,
        delegation_limits: DelegationLimits | None = None,
        provide_run_summary: bool = True,
        name: str | None = None,
        description: str | None = None,
        final_answer_checks: list | None = None,
        observation_masking: bool = False,
        keep_last_observations: int = 2,
        observation_max_chars: int | None = None,
        context_window: int = 64_000,
        condenser: "HistoryCondenser | None" = None,
    ):
        self.agent_name = self.__class__.__name__
        self.model = model
        self.prompt_templates = prompt_templates or EMPTY_TEMPLATES
        self.max_steps = max_steps
        self.step_number = 0
        # 0 与 None 都表示「不做计划」；避免 0 落到取模运算里（ZeroDivisionError）
        self.planning_interval = planning_interval or None
        if self.planning_interval is not None:
            planning_templates = (self.prompt_templates.get("planning") or {})
            if not planning_templates.get("initial_plan"):
                raise ValueError(
                    "开启 planning_interval 需要 prompt_templates['planning'] 的 initial_plan / "
                    "update_plan_* 模板；请用 build_prompt_templates() 生成模板"
                )
        self.state: dict[str, Any] = {}
        self.name = self._validate_name(name)
        self.description = description
        self.instructions = instructions
        self.final_answer_checks = final_answer_checks or []
        # ---- 上下文预算策略（默认全关，由 runtime 按配置注入）----
        # 观测掩码：只把「较早的」observation 正文换成占位符，不删除步骤、不改字段。
        # 默认 False 是为了让离线用例与直接构造的 Agent 保持旧行为。
        self.observation_masking = bool(observation_masking)
        self.keep_last_observations = max(0, int(keep_last_observations))
        # 单步 observation 的字符上限（P1）；None 表示沿用工具自身的上限/不做限制
        self.observation_max_chars = observation_max_chars
        self.context_window = int(context_window)
        # 历史压缩器（P2）：None = 不压缩，行为与旧版一致
        self.condenser = condenser
        self.task: str | None = None
        self.delegation_limits = delegation_limits or DelegationLimits()
        self.provide_run_summary = provide_run_summary
        # 每次 run() 会重建；这里是给「构造完就想看预算」的场景一个初始值
        self._delegation_budget = DelegationBudget(self.delegation_limits)

        self._setup_tools(tools)
        # 子 Agent 必须在 tools 之后装配：名字唯一性要同时看工具名、子 Agent 名与自身 name
        self._setup_managed_agents(managed_agents)

        # system prompt 依赖 tools / managed_agents / instructions，必须放在装配之后
        self.memory = AgentMemory(self.system_prompt)

        self.step_callbacks = CallbackRegistry()
        self._setup_step_callbacks(step_callbacks)

    # ---------------- 初始化 ----------------

    @staticmethod
    def _validate_name(name: str | None) -> str | None:
        if name is not None and not is_valid_name(name):
            raise ValueError(f"Agent 名称 {name!r} 必须是合法的 Python 标识符（CodeAgent 会把它当函数名）")
        return name

    def _setup_tools(self, tools: list[Tool]):
        """注册工具并要求名字唯一；final_answer 永远存在。"""
        if not all(isinstance(tool, Tool) for tool in tools):
            raise TypeError("所有工具都必须是 Tool 的实例")
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError(f"工具名必须唯一，检测到重复: {names}")
        self.tools: dict[str, Tool] = {tool.name: tool for tool in tools}
        self.tools.setdefault("final_answer", FinalAnswerTool())

    def _setup_managed_agents(self, managed_agents: list["MultiStepAgent"] | None):
        """
        把子 Agent 装配成工具。

        校验四件事（对应 smolagents 的 `_setup_managed_agents` +
        `_validate_tools_and_managed_agents`，再补一条深度限制）：
          1. 元素必须是 MultiStepAgent；
          2. 必须有 name + description，且 name 是合法标识符；
          3. 名字在「工具 / 子 Agent / 自身 name」里不能重复；
          4. 深度只能是 1：子 Agent 自己不能再持有 managed_agents。
        """
        self.managed_agents: dict[str, "MultiStepAgent"] = {}
        self.managed_agent_tools: dict[str, ManagedAgentTool] = {}

        if not managed_agents:
            return

        templates = self.prompt_templates.get("managed_agent") or {}
        if not templates.get("task") or not templates.get("report"):
            raise ValueError(
                "启用 managed_agents 需要 prompt_templates['managed_agent'] 的 task/report 模板；"
                "请用 build_prompt_templates() 生成模板"
            )

        for agent in managed_agents:
            if not isinstance(agent, MultiStepAgent):
                raise TypeError("managed_agents 里的元素必须是 MultiStepAgent 实例")
            if not agent.name or not agent.description:
                raise ValueError(f"子 Agent 必须同时提供 name 与 description：{agent!r}")
            if getattr(agent, "managed_agents", None):
                raise ValueError(
                    f"不支持多层委派：子 Agent {agent.name!r} 自己又持有 managed_agents"
                )
            duplicated = agent.name in self.tools or agent.name in self.managed_agents
            if duplicated or agent.name == self.name:
                raise ValueError(
                    f"工具名 / 子 Agent 名 / Agent 自身 name 必须唯一，重复：{agent.name!r}"
                )

            self.managed_agents[agent.name] = agent
            self.managed_agent_tools[agent.name] = ManagedAgentTool(
                agent=agent,
                task_template=templates["task"],
                report_template=templates["report"],
                budget_provider=lambda: self._delegation_budget,
                provide_run_summary=self.provide_run_summary,
            )
            log.info("子 Agent 已装配: %s（预算 最多 %d 次 / 子 Agent %d 步 / %ds）",
                     agent.name, self.delegation_limits.max_delegations,
                     self.delegation_limits.max_child_steps, self.delegation_limits.timeout_seconds)

    def _setup_step_callbacks(self, step_callbacks):
        if not step_callbacks:
            return
        if isinstance(step_callbacks, list):
            for callback in step_callbacks:
                self.step_callbacks.register(ActionStep, callback)
        elif isinstance(step_callbacks, dict):
            for step_cls, callbacks in step_callbacks.items():
                if not isinstance(callbacks, list):
                    callbacks = [callbacks]
                for callback in callbacks:
                    self.step_callbacks.register(step_cls, callback)
        else:
            raise ValueError("step_callbacks 必须是 list 或 dict")

    # ---------------- 子类必须实现 ----------------

    @abstractmethod
    def initialize_system_prompt(self) -> str:
        """用工具列表渲染出 system prompt。"""

    @abstractmethod
    def _step_stream(self, memory_step: ActionStep) -> Generator[Any, None, None]:
        """
        执行一步：调模型、解析动作、执行、写回观察。

        需要 yield：ModelOutput（可选）/ ToolCall / ToolOutput / ActionOutput。
        """

    @property
    def system_prompt(self) -> str:
        return self.initialize_system_prompt()

    # ---------------- 对外入口 ----------------

    def run(
        self,
        task: str,
        stream: bool = True,
        reset: bool = True,
        additional_args: dict | None = None,
        max_steps: int | None = None,
    ) -> Any:
        """
        执行任务。`stream=True` 返回生成器（逐步产出事件）；
        `stream=False` 直接返回最终答案。
        """
        max_steps = max_steps or self.max_steps
        self.task = task
        # 委派预算是「每次运行」的：重置，避免上一轮用掉的次数影响这一轮
        self._delegation_budget = DelegationBudget(self.delegation_limits)

        if additional_args:
            self.state.update(additional_args)
            self.task += (
                "\n\n你可以直接在代码里用下列变量（键名即变量名）：\n"
                f"{additional_args}"
            )

        # 每轮都重算 system prompt：instructions 或工具可能在两次提问之间变化
        self.memory.system_prompt = SystemPromptStep(system_prompt=self.system_prompt)
        if reset:
            self.memory.reset()

        self._inject_executor_state()
        self.memory.add(TaskStep(task=self.task))

        generator = self._run_stream(task=self.task, max_steps=max_steps)
        if stream:
            return generator

        final_answer = None
        for output in generator:
            if isinstance(output, FinalAnswerStep):
                final_answer = output.output
        return final_answer

    def _inject_executor_state(self):
        """CodeAgent 覆写：把工具与变量送进执行器。"""
        return None

    # ---------------- 循环本体 ----------------

    def _run_stream(self, task: str, max_steps: int) -> Generator[Any, None, None]:
        """
        多步循环。三件事：计划（可选）→ 执行一步 → 判断是否结束。

        注意这里对异常的区分（照抄 smolagents）：
          - AgentGenerationError：模型都调不通了，属于致命错误，直接抛给上层；
          - 其它 AgentError：是「模型这一手没打好」，把它写进记忆让模型自己改，
            循环继续。
        """
        self.step_number = 1
        returned_final_answer = False
        final_answer = None
        action_step = None

        while not returned_final_answer and self.step_number <= max_steps:
            # ---- 0) 历史压缩（可选，P2）----
            # 放在最前面：它影响本轮渲染出来的 prompt，必须早于计划与动作步骤
            self._maybe_condense()

            # ---- 1) 计划步骤（可选）----
            if self.planning_interval is not None and (
                self.step_number == 1 or (self.step_number - 1) % self.planning_interval == 0
            ):
                # 上游的判据是「Memory 里是否只有 TaskStep」，而不是 step_number == 1：
                # 这样 `run(reset=False)` 的第二次运行会走「更新计划」而不是重发首轮计划。
                is_first_step = len(self.memory.steps) == 1
                plan_step = self._make_planning_step(task, is_first_step=is_first_step)
                yield plan_step
                # 计划步骤也要过回调：落库/审计/前端步骤树都挂在这里
                self._finalize_step(plan_step)
                self.memory.add(plan_step)

            # ---- 2) 动作步骤 ----
            action_step = ActionStep(step_number=self.step_number, timing=Timing())
            try:
                for output in self._step_stream(action_step):
                    yield output
                    if isinstance(output, ActionOutput) and output.is_final_answer:
                        final_answer = output.output
                        self._validate_final_answer(final_answer)
                        returned_final_answer = True
                        action_step.is_final_answer = True
                        action_step.action_output = final_answer
            except AgentGenerationError:
                raise
            except AgentError as exc:
                # 可恢复错误：写进记忆，下一轮让模型自己纠正
                log.warning("第 %d 步可恢复错误: %s: %s",
                            self.step_number, type(exc).__name__, shorten(str(exc), 160))
                action_step.error = exc
            finally:
                action_step.timing.end_time = time.time()
                self._finalize_step(action_step)
                self.memory.add(action_step)
                yield action_step
                self.step_number += 1

        # ---- 3) 收尾 ----
        if not returned_final_answer and self.step_number == max_steps + 1:
            log.warning("达到最大步数 %d 仍未得到最终答案，改用兜底总结", max_steps)
            final_answer = self._handle_max_steps_reached(task)

        yield FinalAnswerStep(final_answer)

    def _finalize_step(self, step):
        step.timing.end_time = time.time()
        try:
            self.step_callbacks.callback(step, agent=self)
        except Exception as exc:  # noqa: BLE001 - 回调失败不能影响主流程
            log.warning("步骤回调执行失败（已忽略）: %s", exc)

    def _maybe_condense(self):
        """
        需要时压缩一次历史（P2）。

        失败只降级不抛错：压缩是优化项，绝不能因为它让整轮对话失败。
        断路器在 `HistoryCondenser` 内部维护（连续失败 N 次后不再尝试）。
        """
        if self.condenser is None:
            return
        try:
            before = self.memory.rendered_chars(
                keep_last_observations=(
                    self.keep_last_observations if self.observation_masking else None
                )
            )
            if not self.condenser.maybe_condense(self):
                return
            after = self.memory.rendered_chars(
                keep_last_observations=(
                    self.keep_last_observations if self.observation_masking else None
                )
            )
            compaction = self.memory.compaction
            log.info(
                "历史已压缩：覆盖第 1~%d 步，prompt %d → %d 字符（-%.0f%%），丢弃原始内容 %d 字符",
                compaction.covered_upto_step if compaction else 0,
                before, after,
                (1 - after / before) * 100 if before else 0,
                compaction.dropped_chars if compaction else 0,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("历史压缩失败（已忽略）: %s: %s", type(exc).__name__, exc)

    def _handle_max_steps_reached(self, task: str) -> Any:
        """步数用尽：带上全部记忆再问一次模型，要一个总结性答案。"""
        try:
            final_message = self.provide_final_answer(task)
        except AgentGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.error("兜底总结失败: %s", exc)
            return f"已达到最大推理步数（{self.max_steps}），任务仍未完成，请缩小问题范围后重试。"

        final_step = ActionStep(
            step_number=self.step_number,
            timing=Timing(),
            error=AgentMaxStepsError("已达到最大步数"),
            token_usage=final_message.token_usage,
            action_output=final_message.to_text(),
            is_final_answer=True,
        )
        final_step.timing.end_time = time.time()
        self._finalize_step(final_step)
        self.memory.add(final_step)
        return final_message.to_text()

    def _validate_final_answer(self, final_answer: Any):
        for check in self.final_answer_checks:
            try:
                assert check(final_answer, self.memory, agent=self)
            except Exception as exc:  # noqa: BLE001
                raise AgentError(f"最终答案校验未通过（{getattr(check, '__name__', check)}）: {exc}")

    # ---------------- 计划 ----------------

    def _make_planning_step(self, task: str, is_first_step: bool) -> PlanningStep:
        start = time.time()
        input_messages = self._build_planning_messages(task, is_first_step)

        plan_message, used_messages, trimmed = self._generate_guarded(
            lambda: input_messages,
            # 降级时保留计划模板结构，只把记忆里的观测全部掩码
            fallback_builder=(
                None if is_first_step
                else lambda: self._build_planning_messages(task, is_first_step, keep_last=0)
            ),
            stop_sequences=[END_PLAN_TAG],
        )
        # 不是所有模型都老老实实遵守 stop_sequence，落库前再清一次标记
        plan_text = plan_message.to_text().replace(END_PLAN_TAG, "").strip()

        if is_first_step:
            plan = f"任务事实与行动计划：\n```\n{plan_text}\n```"
        else:
            plan = f"更新后的计划（原任务：{truncate_content(task, 200)}）：\n```\n{plan_text}\n```"

        log.info("计划已生成（%s，%d 字%s）", "首次" if is_first_step else "更新", len(plan_text),
                 "，已降级掩码" if trimmed else "")
        return PlanningStep(
            model_input_messages=used_messages,
            model_output_message=plan_message,
            plan=plan,
            timing=Timing(start_time=start, end_time=time.time()),
            token_usage=plan_message.token_usage,
        )

    def _build_planning_messages(
        self,
        task: str,
        is_first_step: bool,
        keep_last: int | None = "__policy__",
    ) -> list[ChatMessage]:
        """构造计划提示词；`keep_last` 用于「超窗降级」时强制替换掩码策略。"""
        if is_first_step:
            return [
                ChatMessage(
                    role=MessageRole.USER,
                    content=populate_template(
                        self.prompt_templates["planning"]["initial_plan"],
                        variables=self._planning_variables(task),
                    ),
                )
            ]

        # 摘要模式去掉冗长观测，避免新计划被旧细节带跑
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=populate_template(
                    self.prompt_templates["planning"]["update_plan_pre_messages"],
                    variables={"task": task},
                ),
            )
        ]
        if keep_last == "__policy__":
            memory_messages = self.write_memory_to_messages(summary_mode=True)
        else:
            memory_messages = self.memory.to_messages(
                summary_mode=True, keep_last_observations=keep_last
            )
        messages += memory_messages[1:]
        messages.append(
            ChatMessage(
                role=MessageRole.USER,
                content=populate_template(
                    self.prompt_templates["planning"]["update_plan_post_messages"],
                    variables={
                        **self._planning_variables(task),
                        "remaining_steps": max(self.max_steps - self.step_number, 1),
                    },
                ),
            )
        )
        return messages

    def _planning_variables(self, task: str) -> dict[str, Any]:
        tags = getattr(self, "code_block_tags", (CODE_BLOCK_OPENING, CODE_BLOCK_CLOSING))
        return {
            "task": task,
            "tools": self.tools,
            "managed_agents": self.managed_agent_tools,
            "authorized_imports": getattr(self, "authorized_imports", []),
            "code_block_opening_tag": tags[0],
            "code_block_closing_tag": tags[-1],
        }

    # ---------------- 记忆渲染 ----------------

    def write_memory_to_messages(self, summary_mode: bool = False) -> list[ChatMessage]:
        """
        把记忆渲染成 messages（全项目唯一入口）。

        掩码策略在这里统一注入，因此**计划更新、兜底总结、每一步推理**都自动共享同一套
        上下文预算，不需要在三个调用点各写一遍。
        """
        return self.memory.to_messages(
            summary_mode=summary_mode,
            keep_last_observations=(
                self.keep_last_observations if self.observation_masking else None
            ),
        )

    def _render_without_observations(self) -> list[ChatMessage]:
        """紧急降级渲染：除错误/最终答案外，所有观测都掩码。"""
        return self.memory.to_messages(summary_mode=False, keep_last_observations=0)

    # ---------------- 上下文超限兜底 ----------------

    @staticmethod
    def is_context_overflow(exc: BaseException) -> bool:
        """
        判断一次模型调用失败是不是「上下文超限」。

        DeepSeek / OpenAI 兼容接口在超窗时返回 400，消息大致是
        `This model's maximum context length is 65536 tokens ...`。
        这里只做关键短语匹配，不解析具体数字：不同网关的措辞差别很大。
        """
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "maximum context length",
                "context length",
                "context_length_exceeded",
                "prompt is too long",
                "reduce the length",
                "too many tokens",
            )
        )

    def _generate_guarded(self, build_messages, fallback_builder=None, **generate_kwargs):
        """
        调模型；若因上下文超限失败，降级到「观测全掩码」再试一次。

        返回 `(chat_message, 实际使用的 messages, 是否降级过)`。
        只重试一次是刻意的：第二次还超限说明单步输出本身就过大，再试也是烧额度，
        此时把原始错误抛给上层（runtime 会转成 [ERROR] 事件）。

        Args:
            build_messages:   正常策略下的 messages 构造器
            fallback_builder: 降级时的构造器；不传则用「整段记忆 + 观测全掩码」
                （计划/兜底总结这类带额外模板的场景必须自己传，否则会丢模板）

        这里不捕获 `AgentGenerationError` 之外的异常：那些是真正的故障，不该被掩盖。
        """
        messages = build_messages()
        try:
            return self.model.generate(messages, **generate_kwargs), messages, False
        except AgentGenerationError as exc:
            if not self.observation_masking or not self.is_context_overflow(exc):
                raise
            log.warning(
                "上下文超限，降级重试（掩码全部历史观测，原 prompt %d 字符）: %s",
                sum(len(m.to_text()) for m in messages), shorten(str(exc), 160),
            )
            fallback = (fallback_builder or self._render_without_observations)()
            chat_message = self.model.generate(fallback, **generate_kwargs)
            return chat_message, fallback, True

    # ---------------- 观测裁剪（P1：按工具的字符预算） ----------------

    def _tool_char_limit(self, tool_name: str) -> int | None:
        """单个工具的观测上限：工具自己声明优先，否则用 Agent 的默认上限。"""
        tool = self.tools.get(tool_name) or self.managed_agent_tools.get(tool_name)
        declared = getattr(tool, "max_observation_chars", None)
        return declared if declared else self.observation_max_chars

    def _trim_tool_output(self, tool_name: str, text: str) -> str:
        """按工具预算截断一条工具结果（掐头留尾，保留结论所在的结尾）。"""
        limit = self._tool_char_limit(tool_name)
        if limit and len(text) > limit:
            log.debug("工具 %s 输出 %d 字符超过预算 %d，已截断", tool_name, len(text), limit)
            return truncate_content(text, limit)
        return text

    def _cap_observation(self, observation: str | None) -> str | None:
        """一步的观测总量上限（同一轮多个工具叠加后的兜底）。"""
        if not observation:
            return observation
        limit = self.observation_max_chars
        if limit and len(observation) > limit:
            log.info("单步观测 %d 字符超过上限 %d，已截断", len(observation), limit)
            return truncate_content(observation, limit)
        return observation

    # ---------------- 兜底总结 ----------------

    def provide_final_answer(self, task: str) -> ChatMessage:
        """步数用尽时，拿全部记忆再问一次模型，换取一个总结性答案。"""
        messages = self._build_final_answer_messages(task)
        try:
            chat_message, _, _ = self._generate_guarded(
                lambda: messages,
                # 兜底总结是「记忆最满」的时刻，最容易超窗：降级时只掩码观测，保留首尾模板
                fallback_builder=lambda: self._build_final_answer_messages(task, keep_last=0),
            )
            return chat_message
        except Exception as exc:  # noqa: BLE001
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"生成兜底答案时出错: {exc}",
            )

    def _build_final_answer_messages(
        self,
        task: str,
        keep_last: int | None = "__policy__",
    ) -> list[ChatMessage]:
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=self.prompt_templates["final_answer"]["pre_messages"],
            )
        ]
        if keep_last == "__policy__":
            memory_messages = self.write_memory_to_messages()
        else:
            memory_messages = self.memory.to_messages(keep_last_observations=keep_last)
        messages += memory_messages[1:]
        messages.append(
            ChatMessage(
                role=MessageRole.USER,
                content=populate_template(
                    self.prompt_templates["final_answer"]["post_messages"],
                    variables={"task": task},
                ),
            )
        )
        return messages

    # ---------------- 工具执行（两种 Agent 共用的部分） ----------------

    @property
    def tools_and_managed_agents(self) -> list[Tool]:
        """
        交给模型「可调用」的全部函数：普通工具 + 子 Agent 工具。

        - ToolCallingAgent：转成 function calling 的 JSON Schema；
        - CodeAgent：注入执行器命名空间，当普通函数调用。
        """
        return list(self.tools.values()) + list(self.managed_agent_tools.values())

    def execute_tool_call(self, tool_name: str, arguments: Any) -> Any:
        """按名字执行工具（或子 Agent）；参数校验失败与执行失败分别抛不同异常。"""
        tool = self.tools.get(tool_name) or self.managed_agent_tools.get(tool_name)
        if tool is None:
            available = ", ".join(self.tools)
            delegates = ", ".join(self.managed_agent_tools) or "无"
            raise AgentToolExecutionError(
                f"未知工具 {tool_name}，可用工具: {available}；可用子 Agent: {delegates}"
            )

        try:
            validate_tool_arguments(tool, arguments)
        except (ValueError, TypeError) as exc:
            raise AgentToolCallError(str(exc)) from exc

        started = time.perf_counter()
        try:
            result = tool(**arguments) if isinstance(arguments, dict) else tool(arguments)
        except Exception as exc:  # noqa: BLE001 - 工具异常要变成 observation 而不是崩溃
            elapsed = (time.perf_counter() - started) * 1000
            log.warning("工具 %s 执行失败（%.0fms）: %s: %s",
                        tool_name, elapsed, type(exc).__name__, shorten(str(exc), 120))
            raise AgentToolExecutionError(
                f"工具 {tool_name} 执行失败: {type(exc).__name__}: {exc}\n请重试，或换一个工具。"
            ) from exc

        elapsed = (time.perf_counter() - started) * 1000
        log.debug("工具 %s 执行成功（%.0fms）", tool_name, elapsed)
        return result


# ==============================================================
#  ToolCallingAgent：原生 function calling
# ==============================================================

class ToolCallingAgent(MultiStepAgent):
    """
    用「工具调用」作为动作语言的 Agent。

    动作来源有三级兜底：
      1. 原生 function calling 返回的 `tool_calls`（DeepSeek 支持，首选）；
      2. 模型把调用写成 JSON 文本（提示词里教过），从文本里解析；
      3. 模型干脆直接回答了问题 → 把这段文本当最终答案（可关闭）。

    第 3 级看起来「不严谨」，但对 DeepSeek 很必要：它经常在该调 final_answer 的
    时候直接给出答案，硬报错只会白白多烧几轮。开关是 `allow_text_final_answer`。

    ### 工具并发（可选，默认关闭）

    同一轮模型给出多个 `tool_calls` 时，`parallel_tools=True` 会把**普通工具**放进
    线程池并行执行（`parallel_max` 控制并发上限）。三条边界：

      - `final_answer` 必须独占一轮，混用时在执行前直接拒绝；
      - 子 Agent 要把每一步包成 `SubAgentEvent` 从主线程透传，v1 仍走串行
        （只要这一轮混了子 Agent，整轮退回串行）；
      - 事件（`ToolOutput`）按**完成顺序**到达，但写回记忆的 observations 按
        **调用顺序**拼接，保证下一轮 prompt 可复现、基准可对比。
    """

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        prompt_templates: dict[str, Any] | None = None,
        allow_text_final_answer: bool = True,
        parallel_tools: bool = False,
        parallel_max: int = 3,
        **kwargs,
    ):
        self.allow_text_final_answer = allow_text_final_answer
        # 同一轮多个工具是否并行。这里是内核层，不直接读 Config：
        # 由 runtime.build_engine() 把配置注入，离线测试可以直接构造。
        self.parallel_tools = bool(parallel_tools)
        self.parallel_max = max(1, int(parallel_max))
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=prompt_templates or TOOL_CALLING_TEMPLATES,
            **kwargs,
        )

    def initialize_system_prompt(self) -> str:
        return populate_template(
            self.prompt_templates["system_prompt"],
            variables={
                "tools": self.tools,
                "managed_agents": self.managed_agent_tools,
                "custom_instructions": self.instructions,
            },
        )

    def _step_stream(self, memory_step: ActionStep) -> Generator[Any, None, None]:
        # ---- 1) 调模型（带工具 schema；子 Agent 也是工具）----
        # 超窗时 `_generate_guarded` 会自动降级到「观测全掩码」并重试一次
        try:
            chat_message, input_messages, trimmed = self._generate_guarded(
                self.write_memory_to_messages,
                stop_sequences=["Observation:"],
                tools_to_call_from=self.tools_and_managed_agents,
            )
        except AgentGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentGenerationError(f"生成动作时出错:\n{exc}") from exc

        memory_step.model_input_messages = input_messages
        if trimmed:
            memory_step.trimmed_for_context = True

        memory_step.model_output_message = chat_message
        memory_step.model_output = chat_message.to_text()
        memory_step.token_usage = chat_message.token_usage
        yield ModelOutput(text=memory_step.model_output or "", step_number=memory_step.step_number)

        # ---- 2) 取出工具调用 ----
        if not chat_message.tool_calls:
            chat_message = self._parse_or_fallback(chat_message, memory_step)
            if chat_message is None:
                # 已经被当作纯文本最终答案处理
                memory_step.action_output = memory_step.model_output
                yield ActionOutput(output=memory_step.model_output, is_final_answer=True)
                return
        else:
            # 原生 tool_calls 的 arguments 是 **JSON 字符串**（OpenAI 协议如此），
            # 必须解码成 dict / 值再交给工具；否则会变成
            #   final_answer('{"answer": "..."}')  → 答案里带着一层 JSON
            #   calc('{"expr": "1+1"}')           → 解析失败，模型反复重试
            for chat_tool_call in chat_message.tool_calls:
                chat_tool_call.function.arguments = parse_json_if_needed(
                    chat_tool_call.function.arguments
                )

        # ---- 3) 执行工具（可并行）----
        #
        # 事件契约保持不变：先 yield 每个 ToolCall（让前端知道这一步打算调什么），
        # 再 yield 每个 ToolOutput。并行时 ToolOutput 按**完成顺序**到达，
        # 但写回 memory 的 observations 仍按**模型给的调用顺序**拼接——
        # 这样下一轮 prompt 与串行时完全一致，只有 UI 的到达顺序变了。
        tool_calls = [
            ToolCall(
                name=chat_tool_call.function.name,
                arguments=chat_tool_call.function.arguments,
                # 少数模型不给 id，用「步号 + 序号」兜底，避免并行时字典键撞车
                id=chat_tool_call.id or f"call_{memory_step.step_number}_{index}",
            )
            for index, chat_tool_call in enumerate(chat_message.tool_calls, start=1)
        ]
        # 先登记再执行：即使执行抛错，记忆里也能看到「它当时想调什么」
        memory_step.tool_calls = list(tool_calls)

        # final_answer 必须独占一轮：在**执行之前**拒绝，
        # 否则并行时它会被丢进线程池，和别的工具一起跑（顺序不可控）。
        if len(tool_calls) > 1 and any(call.name == "final_answer" for call in tool_calls):
            raise AgentExecutionError(
                "如果要给出最终答案，请不要在同一步调用其它工具，只调用 final_answer。"
            )

        for tool_call in tool_calls:
            yield tool_call

        results: dict[str, Any] = {}
        observations: dict[str, str] = {}
        try:
            if self._should_parallelize(tool_calls):
                yield from self._execute_tool_calls_parallel(tool_calls, results, observations)
            else:
                yield from self._execute_tool_calls_sequential(tool_calls, results, observations)
        except AgentError:
            # 与串行语义一致：把已完成的部分写进记忆，再交给上层回灌给模型
            memory_step.observations = self._cap_observation(
                _join_observations(tool_calls, observations)
            )
            raise

        memory_step.observations = self._cap_observation(
            _join_observations(tool_calls, observations)
        )

        final_call = next((call for call in tool_calls if call.name == "final_answer"), None)
        if final_call is not None:
            final_answer = results.get(final_call.id)
            memory_step.action_output = final_answer
            yield ActionOutput(output=final_answer, is_final_answer=True)
        else:
            yield ActionOutput(output=None, is_final_answer=False)

    # ---------------- 工具执行：串行 / 并行 ----------------

    def _should_parallelize(self, tool_calls: list[ToolCall]) -> bool:
        """
        这一轮能不能并行：开关、数量、以及「每个调用是否都被明确标记为可并行」。

        判定是**全有或全无**的：只要有一个调用不满足条件，整轮退回串行。
        这样语义最简单，也不会出现「一半并行一半串行、事件顺序无法解释」的情况。
        """
        if not self.parallel_tools or self.parallel_max <= 1 or len(tool_calls) < 2:
            return False
        # 子 Agent 的每一步要包成 SubAgentEvent 从主线程透传，
        # 跨线程转发需要事件队列（二期）；只要混了一个子 Agent，整轮退回串行
        if any(call.name in self.managed_agent_tools for call in tool_calls):
            return False
        # final_answer 已在上游要求独占，这里再兜一层
        if any(call.name == "final_answer" for call in tool_calls):
            return False
        # 核心规则：工具必须显式声明 parallel_safe（默认 False），
        # 新增工具不标记就永远不会被并行执行。
        return all(
            getattr(self.tools.get(call.name), "parallel_safe", False)
            for call in tool_calls
        )

    def _execute_tool_calls_sequential(self, tool_calls, results, observations):
        """原有行为：按模型给的顺序逐个执行，子 Agent 事件当场透传。"""
        for tool_call in tool_calls:
            started = time.perf_counter()
            delegated = self.managed_agent_tools.get(tool_call.name)
            if delegated is not None:
                # 子 Agent：把它自己的每一步包成 SubAgentEvent 透传给父层，
                # 结束时用 last_report 当 observation（失败/预算不足也会给报告）
                for sub_event in delegated.run_stream(tool_call.arguments):
                    yield sub_event
                result = delegated.last_report or ""
            else:
                result = self.execute_tool_call(tool_call.name, tool_call.arguments)

            observation = self._trim_tool_output(tool_call.name, str(result).strip())
            results[tool_call.id] = result
            observations[tool_call.id] = observation

            log.info("%s %s 返回 %d 字（%.0fms）",
                     "子 Agent" if delegated is not None else "工具",
                     tool_call.name, len(observation), (time.perf_counter() - started) * 1000)

            yield ToolOutput(
                id=tool_call.id,
                output=result,
                is_final_answer=tool_call.name == "final_answer",
                observation=observation,
                tool_call=tool_call,
            )

    def _execute_tool_calls_parallel(self, tool_calls, results, observations):
        """
        并行执行同一轮的多个**普通工具**（子 Agent / final_answer 不会走到这里）。

        - 完成顺序即事件顺序：谁先返回谁先推给前端；
        - 异常语义与串行一致：任一工具抛 AgentError 就中断本轮，
          已完成的结果保留在 memory 里，未开始的任务被取消；
        - 线程上限 = min(调用数, parallel_max)，避免请求数 × 工具数把线程打爆。
        """
        started = time.perf_counter()
        pool = ThreadPoolExecutor(
            max_workers=min(len(tool_calls), self.parallel_max),
            thread_name_prefix="tool",
        )
        try:
            futures = {}
            for call in tool_calls:
                # 复制当前上下文再提交：请求 id 等 ContextVar 才不会在工作线程里丢失。
                # 这一手是照 smolagents 抄的（agents.py:1429 `copy_context()`），
                # 否则并行工具的日志会全部挂到 rid="-" 上，排查时分不清是哪次请求。
                ctx = copy_context()
                futures[pool.submit(ctx.run, self.execute_tool_call, call.name, call.arguments)] = call
            for future in as_completed(futures):
                tool_call = futures[future]
                result = future.result()          # AgentError 会在这里重新抛出
                observation = self._trim_tool_output(tool_call.name, str(result).strip())
                results[tool_call.id] = result
                observations[tool_call.id] = observation

                log.info("工具 %s 返回 %d 字（并行完成，整轮已耗时 %.0fms）",
                         tool_call.name, len(observation),
                         (time.perf_counter() - started) * 1000)

                yield ToolOutput(
                    id=tool_call.id,
                    output=result,
                    is_final_answer=False,       # 并行批次里不可能有 final_answer
                    observation=observation,
                    tool_call=tool_call,
                )
        finally:
            # 出错时取消还没开始的任务；已经在跑的工具无法强杀，只能等它自己结束
            pool.shutdown(wait=True, cancel_futures=True)

    def _parse_or_fallback(self, chat_message: ChatMessage, memory_step: ActionStep):
        """
        没有原生 tool_calls 时：先尝试解析文本里的 JSON 调用，失败则按文本答案处理。

        返回解析后的 ChatMessage；如果判定为「纯文本最终答案」，返回 None。
        """
        try:
            return self.model.parse_tool_calls(chat_message)
        except Exception as exc:  # noqa: BLE001
            text = (chat_message.to_text() or "").strip()
            lower = text.lower()

            # 模型有时会「用文本模仿工具调用」：把历史里的调用记录复读一遍，
            # 但既不是原生 tool_calls，也不是合法 JSON。这种文本绝不能当成答案。
            # 例：
            #   Tool calls:
            #   - calc({"expr": "1+1"})
            looks_like_tool_log = (
                lower.lstrip().startswith("tool calls:")
                or lower.lstrip().startswith("calling tools")
                or "tool calls:\n-" in lower
            )
            if looks_like_tool_log:
                raise AgentParsingError(
                    "不要用文本模拟工具调用。请改用工具调用接口，"
                    "或直接调用 final_answer 提交最终答案。\n"
                    f"你刚才的输出是：\n{truncate_content(text, 400)}"
                ) from exc

            if self.allow_text_final_answer and text:
                log.info("模型未调用工具，按文本最终答案处理（%d 字）", len(text))
                return None
            raise AgentParsingError(
                "你的输出里既没有工具调用，也不是可用的答案。"
                "请按提示词格式给出一个工具调用，或直接调用 final_answer。\n"
                f"解析错误: {exc}"
            ) from exc


# ==============================================================
#  CodeAgent：Python 作为动作语言
# ==============================================================

class CodeAgent(MultiStepAgent):
    """
    用「写 Python 代码」作为动作语言的 Agent —— smolagents 的招牌。

    每一步模型输出的是一段「Thought + ```python 代码```」，代码在受限执行器里运行，
    print 结果与返回值共同构成 observation。

    与 ToolCallingAgent 的本质区别不在「能不能调工具」，而在**动作的表达力**：

        一次工具调用  vs  一段可以循环、分支、组合、计算的程序

    所以更适合「多工具编排 + 中间计算 + 结果整理」的任务
    （方法对比矩阵、实验方案里的显存估算、批量检索后排序过滤）。
    """

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        prompt_templates: dict[str, Any] | None = None,
        additional_authorized_imports: list[str] | None = None,
        executor: PythonExecutor | None = None,
        max_print_outputs_length: int | None = None,
        code_block_tags: tuple[str, str] = (CODE_BLOCK_OPENING, CODE_BLOCK_CLOSING),
        timeout_seconds: int | None = DEFAULT_TIMEOUT_SECONDS,
        **kwargs,
    ):
        # 这几个字段要在 super().__init__ 之前就位：system prompt 渲染时要用
        self.additional_authorized_imports = additional_authorized_imports or []
        self.code_block_tags = code_block_tags
        self.max_print_outputs_length = max_print_outputs_length
        # authorized_imports 也要先算好（initialize_system_prompt 会渲染它）
        if executor is not None and getattr(executor, "authorized_imports", None):
            self.authorized_imports = list(executor.authorized_imports)
        else:
            self.authorized_imports = sorted(
                set(BASE_BUILTIN_MODULES) | set(self.additional_authorized_imports)
            )

        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=prompt_templates or CODE_AGENT_TEMPLATES,
            **kwargs,
        )

        # 委派是「一次代码调用里套一整轮子 Agent 运行」，会远超单步代码的 15s 超时。
        # 这里把代码步超时提升到委派预算的墙钟上限，否则子 Agent 跑到一半就会被
        # 执行器判超时（而工作线程还杀不掉，只会重复烧 token）。
        if self.managed_agents and timeout_seconds is not None:
            delegated_timeout = self.delegation_limits.timeout_seconds
            if timeout_seconds < delegated_timeout:
                log.warning(
                    "CodeAgent 启用了子 Agent：代码步超时从 %ss 提升到 %ss（否则委派会被截断）",
                    timeout_seconds, delegated_timeout,
                )
                timeout_seconds = delegated_timeout

        self.python_executor = executor or LocalPythonExecutor(
            additional_authorized_imports=self.additional_authorized_imports,
            max_print_outputs_length=max_print_outputs_length,
            timeout_seconds=timeout_seconds,
        )

    # ---- system prompt ----

    def initialize_system_prompt(self) -> str:
        return populate_template(
            self.prompt_templates["system_prompt"],
            variables={
                "tools": self.tools,
                "managed_agents": self.managed_agent_tools,
                "authorized_imports": (
                    "任意模块" if "*" in self.authorized_imports else str(list(self.authorized_imports))
                ),
                "custom_instructions": self.instructions,
                "code_block_opening_tag": self.code_block_tags[0],
                "code_block_closing_tag": self.code_block_tags[1],
            },
        )

    def _inject_executor_state(self):
        """把工具（含子 Agent）与预置变量送进执行器（每轮都重送，避免列表变化后失效）。"""
        self.python_executor.send_tools(
            {**self.tools, **self.managed_agent_tools}
        )
        self.python_executor.send_variables(self.state)

    # ---- 单步 ----

    def _step_stream(self, memory_step: ActionStep) -> Generator[Any, None, None]:
        stop_sequences = ["Observation:", "Calling tools:"]
        opening, closing = self.code_block_tags
        # 只有当 closing 不是 opening 的子串时，才能把 closing 当停止符。
        # 默认 tags 是 ("```python", "```")，而 "```" 恰好是 "```python" 的子串，
        # 若把 closing 加进 stop，模型刚开始写 "```" 就会被截断 —— 所以这里必须判断。
        if closing not in opening:
            stop_sequences.append(closing)

        # ---- 1) 调模型（不传 tools：动作是代码，不是 function call）----
        try:
            chat_message, input_messages, trimmed = self._generate_guarded(
                self.write_memory_to_messages,
                stop_sequences=stop_sequences,
            )
        except AgentGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentGenerationError(f"生成代码动作时出错:\n{exc}") from exc

        memory_step.model_input_messages = input_messages
        memory_step.trimmed_for_context = trimmed

        output_text = chat_message.to_text() or ""

        # 把结束围栏补回历史：这样后续模型会倾向于也用围栏结尾（照抄 smolagents）
        if output_text and not output_text.strip().endswith(closing):
            output_text += closing
            chat_message.content = output_text

        memory_step.model_output_message = chat_message
        memory_step.model_output = output_text
        memory_step.token_usage = chat_message.token_usage

        # 只把「围栏之前」的推理文本作为 THINK 推给前端
        yield ModelOutput(
            text=_thought_part(output_text, self.code_block_tags),
            step_number=memory_step.step_number,
        )

        # ---- 2) 解析代码 ----
        try:
            code_action = parse_code_blobs(output_text, self.code_block_tags)
            code_action = fix_final_answer_code(code_action)
            memory_step.code_action = code_action
        except Exception as exc:  # noqa: BLE001
            raise AgentParsingError(
                f"代码解析失败:\n{exc}\n请确保代码用 {opening} 与 {closing} 包裹。"
            ) from exc

        tool_call = ToolCall(
            name="python_interpreter",
            arguments=code_action,
            id=f"call_{memory_step.step_number}",
        )
        yield tool_call
        memory_step.tool_calls = [tool_call]
        # 代码已经在 model_output 里了，不再重复渲染一次 （见 ActionStep.render_tool_calls）
        memory_step.render_tool_calls = False

        # ---- 3) 执行 ----
        log.debug("执行代码动作（%d 字符）:\n%s", len(code_action), shorten(code_action, 400))
        try:
            code_output = self.python_executor(code_action)
        except Exception as exc:  # noqa: BLE001 - 执行错误写回记忆，让模型自己修
            raise AgentExecutionError(str(exc)) from exc

        observation = "Execution logs:\n" + code_output.logs
        truncated_output = truncate_content(str(code_output.output))
        observation += "\nLast output from code snippet:\n" + truncated_output
        # P1：单步观测总量上限（代码里 print 一堆检索结果时最有效）
        observation = self._cap_observation(observation)
        memory_step.observations = observation
        memory_step.action_output = code_output.output

        log.info("代码执行完成：print %d 字，返回 %s",
                 len(code_output.logs), shorten(str(code_output.output), 80))

        yield ActionOutput(
            output=code_output.output,
            is_final_answer=code_output.is_final_answer,
        )


# ==============================================================
#  工具函数
# ==============================================================

def _join_observations(tool_calls: list[ToolCall], observations: dict[str, str]) -> str | None:
    """
    按「模型给的调用顺序」拼接观测结果。

    并行执行时 ToolOutput 按完成顺序到达，但写回记忆必须按调用顺序：
    否则同一个任务换个线程调度就得到不同的 prompt，既不可复现也会干扰基准对比。
    """
    parts = [observations[call.id] for call in tool_calls
             if call.id in observations and observations[call.id]]
    return "\n".join(parts).rstrip("\n") or None


def _thought_part(text: str, code_block_tags: tuple[str, str]) -> str:
    """
    取「围栏之前」的推理文本给前端展示。

    模型输出形如：
        Thought: 我要先检索……
        ```python
        ...
        ```
    去掉代码块、去掉 "Thought:" 前缀，剩下的就是给人看的那部分。
    """
    if not text:
        return ""
    index = text.find(code_block_tags[0])
    head = text if index == -1 else text[:index]
    head = head.strip()
    for prefix in ("Thought:", "Thought：", "思考:", "思考："):
        if head.startswith(prefix):
            head = head[len(prefix):].strip()
    return head
