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
| managed_agents | 子智能体 | 未实现 | 本期不做，docstring 里已标注 |
| CodeAgent 记忆 | model_output + tool_calls 双份代码 | tool_calls 不参与渲染 | 省 token，避免同一段代码在上下文里出现两次 |
| 文本兜底 | 解析失败即报错重试 | 工具调用解析失败时可把文本当最终答案 | DeepSeek 经常直接回答问题而不调 final_answer |
"""
import time
from abc import ABC, abstractmethod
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
    parse_code_blobs,
    parse_json_if_needed,
    populate_template,
    truncate_content,
)
from app.logging_conf import get_logger, shorten

log = get_logger("agent.core")

# 兼容两种模板键：system_prompt / planning / final_answer
EMPTY_TEMPLATES: dict[str, Any] = {
    "system_prompt": "",
    "planning": {
        "initial_plan": "",
        "update_plan_pre_messages": "",
        "update_plan_post_messages": "",
    },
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
        name: str | None = None,
        description: str | None = None,
        final_answer_checks: list | None = None,
    ):
        self.agent_name = self.__class__.__name__
        self.model = model
        self.prompt_templates = prompt_templates or EMPTY_TEMPLATES
        self.max_steps = max_steps
        self.step_number = 0
        self.planning_interval = planning_interval
        self.state: dict[str, Any] = {}
        self.name = name
        self.description = description
        self.instructions = instructions
        self.final_answer_checks = final_answer_checks or []
        self.task: str | None = None

        self._setup_tools(tools)

        # system prompt 依赖 tools / instructions，所以必须放在 _setup_tools 之后
        self.memory = AgentMemory(self.system_prompt)

        self.step_callbacks = CallbackRegistry()
        self._setup_step_callbacks(step_callbacks)

    # ---------------- 初始化 ----------------

    def _setup_tools(self, tools: list[Tool]):
        """注册工具并要求名字唯一；final_answer 永远存在。"""
        if not all(isinstance(tool, Tool) for tool in tools):
            raise TypeError("所有工具都必须是 Tool 的实例")
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError(f"工具名必须唯一，检测到重复: {names}")
        self.tools: dict[str, Tool] = {tool.name: tool for tool in tools}
        self.tools.setdefault("final_answer", FinalAnswerTool())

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
            # ---- 1) 计划步骤（可选）----
            if self.planning_interval is not None and (
                self.step_number == 1 or (self.step_number - 1) % self.planning_interval == 0
            ):
                plan_step = self._make_planning_step(task, is_first_step=self.step_number == 1)
                yield plan_step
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

        if is_first_step:
            input_messages = [
                ChatMessage(
                    role=MessageRole.USER,
                    content=populate_template(
                        self.prompt_templates["planning"]["initial_plan"],
                        variables=self._planning_variables(task),
                    ),
                )
            ]
        else:
            # 摘要模式去掉冗长观测，避免新计划被旧细节带跑
            input_messages = [
                ChatMessage(
                    role=MessageRole.SYSTEM,
                    content=populate_template(
                        self.prompt_templates["planning"]["update_plan_pre_messages"],
                        variables={"task": task},
                    ),
                )
            ]
            input_messages += self.write_memory_to_messages(summary_mode=True)[1:]
            input_messages.append(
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

        plan_message = self.model.generate(input_messages, stop_sequences=["<end_plan>"])
        plan_text = plan_message.to_text()

        if is_first_step:
            plan = f"任务事实与行动计划：\n```\n{plan_text}\n```"
        else:
            plan = f"更新后的计划（原任务：{truncate_content(task, 200)}）：\n```\n{plan_text}\n```"

        log.info("计划已生成（%s，%d 字）", "首次" if is_first_step else "更新", len(plan_text))
        return PlanningStep(
            model_input_messages=input_messages,
            model_output_message=plan_message,
            plan=plan,
            timing=Timing(start_time=start, end_time=time.time()),
            token_usage=plan_message.token_usage,
        )

    def _planning_variables(self, task: str) -> dict[str, Any]:
        tags = getattr(self, "code_block_tags", (CODE_BLOCK_OPENING, CODE_BLOCK_CLOSING))
        return {
            "task": task,
            "tools": self.tools,
            "authorized_imports": getattr(self, "authorized_imports", []),
            "code_block_opening_tag": tags[0],
            "code_block_closing_tag": tags[-1],
        }

    # ---------------- 记忆渲染 ----------------

    def write_memory_to_messages(self, summary_mode: bool = False) -> list[ChatMessage]:
        """把记忆渲染成 messages（全项目唯一入口）。"""
        return self.memory.to_messages(summary_mode=summary_mode)

    # ---------------- 兜底总结 ----------------

    def provide_final_answer(self, task: str) -> ChatMessage:
        """步数用尽时，拿全部记忆再问一次模型，换取一个总结性答案。"""
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=self.prompt_templates["final_answer"]["pre_messages"],
            )
        ]
        messages += self.write_memory_to_messages()[1:]
        messages.append(
            ChatMessage(
                role=MessageRole.USER,
                content=populate_template(
                    self.prompt_templates["final_answer"]["post_messages"],
                    variables={"task": task},
                ),
            )
        )
        try:
            return self.model.generate(messages)
        except Exception as exc:  # noqa: BLE001
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"生成兜底答案时出错: {exc}",
            )

    # ---------------- 工具执行（两种 Agent 共用的部分） ----------------

    def execute_tool_call(self, tool_name: str, arguments: Any) -> Any:
        """按名字执行工具；参数校验失败与执行失败分别抛不同异常。"""
        if tool_name not in self.tools:
            raise AgentToolExecutionError(
                f"未知工具 {tool_name}，可用工具: {', '.join(self.tools)}"
            )

        tool = self.tools[tool_name]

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
    """

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        prompt_templates: dict[str, Any] | None = None,
        allow_text_final_answer: bool = True,
        **kwargs,
    ):
        self.allow_text_final_answer = allow_text_final_answer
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
                "custom_instructions": self.instructions,
            },
        )

    def _step_stream(self, memory_step: ActionStep) -> Generator[Any, None, None]:
        input_messages = self.write_memory_to_messages()
        memory_step.model_input_messages = input_messages

        # ---- 1) 调模型（带工具 schema）----
        try:
            chat_message = self.model.generate(
                input_messages,
                stop_sequences=["Observation:"],
                tools_to_call_from=list(self.tools.values()),
            )
        except AgentGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentGenerationError(f"生成动作时出错:\n{exc}") from exc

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

        # ---- 3) 执行工具 ----
        final_answer = None
        got_final_answer = False
        observations: list[str] = []
        memory_step.tool_calls = []

        for chat_tool_call in chat_message.tool_calls:
            tool_call = ToolCall(
                name=chat_tool_call.function.name,
                arguments=chat_tool_call.function.arguments,
                id=chat_tool_call.id,
            )
            # 先登记再执行：即使执行抛错，记忆里也能看到「它当时想调什么」
            memory_step.tool_calls.append(tool_call)
            yield tool_call

            started = time.perf_counter()
            try:
                result = self.execute_tool_call(tool_call.name, tool_call.arguments)
                observation = str(result).strip()
            except AgentError:
                # 工具层面的错误同样写回记忆（ActionStep.error 会渲染成 Error: 消息）
                memory_step.observations = "\n".join(o for o in observations if o).rstrip("\n") or None
                raise

            elapsed_ms = (time.perf_counter() - started) * 1000
            is_final = tool_call.name == "final_answer"
            observations.append(observation)

            log.info("工具 %s 返回 %d 字（%.0fms）",
                     tool_call.name, len(observation), elapsed_ms)

            yield ToolOutput(
                id=tool_call.id,
                output=result,
                is_final_answer=is_final,
                observation=observation,
                tool_call=tool_call,
            )

            if is_final:
                if len(chat_message.tool_calls) > 1:
                    raise AgentExecutionError(
                        "如果要给出最终答案，请不要在同一步调用其它工具，只调用 final_answer。"
                    )
                final_answer = result
                got_final_answer = True

        memory_step.observations = "\n".join(o for o in observations if o).rstrip("\n") or None

        if got_final_answer:
            memory_step.action_output = final_answer
            yield ActionOutput(output=final_answer, is_final_answer=True)
        else:
            yield ActionOutput(output=None, is_final_answer=False)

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
                "authorized_imports": (
                    "任意模块" if "*" in self.authorized_imports else str(list(self.authorized_imports))
                ),
                "custom_instructions": self.instructions,
                "code_block_opening_tag": self.code_block_tags[0],
                "code_block_closing_tag": self.code_block_tags[1],
            },
        )

    def _inject_executor_state(self):
        """把工具与预置变量送进执行器（每轮都重送，避免工具列表变化后失效）。"""
        self.python_executor.send_tools({name: tool for name, tool in self.tools.items()})
        self.python_executor.send_variables(self.state)

    # ---- 单步 ----

    def _step_stream(self, memory_step: ActionStep) -> Generator[Any, None, None]:
        input_messages = self.write_memory_to_messages()
        memory_step.model_input_messages = input_messages

        stop_sequences = ["Observation:", "Calling tools:"]
        opening, closing = self.code_block_tags
        # 只有当 closing 不是 opening 的子串时，才能把 closing 当停止符。
        # 默认 tags 是 ("```python", "```")，而 "```" 恰好是 "```python" 的子串，
        # 若把 closing 加进 stop，模型刚开始写 "```" 就会被截断 —— 所以这里必须判断。
        if closing not in opening:
            stop_sequences.append(closing)

        # ---- 1) 调模型（不传 tools：动作是代码，不是 function call）----
        try:
            chat_message = self.model.generate(input_messages, stop_sequences=stop_sequences)
        except AgentGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentGenerationError(f"生成代码动作时出错:\n{exc}") from exc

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
