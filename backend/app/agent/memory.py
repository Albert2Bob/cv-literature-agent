"""
Agent 记忆（Memory / Step 模型）
===============================

核心思想：一次 Agent 运行 = 一串**带类型的 Step**，而不是一个越拼越长的
`{agent_scratchpad}` 字符串。这样做换来四件事：

  1. 可局部裁剪：某一个 observation 太长，只截它自己，不用重拼整段 prompt；
  2. 可回放：每一步都留了 `model_input_messages` 快照，事后能看清「它当时
     到底看到了什么」；
  3. 可压缩：`to_messages(summary_mode=True)` 丢掉观测细节，只保留动作与结论，
     正好喂给摘要模型；
  4. 可落库/可评测：`ActionStep.dict()` 直接是 JSON 友好的结构。

五种 Step：
  SystemPromptStep  系统提示            → system 消息
  TaskStep          用户任务            → user 消息（New task: …）
  ActionStep        一轮 思考+动作+观察 → assistant + tool-call + tool-response
  PlanningStep      周期性计划          → assistant + user（制造角色翻转）
  FinalAnswerStep   终止信号            → 不参与渲染，只作为事件
"""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Type

from app.agent.types import (
    ChatMessage,
    MessageRole,
    Timing,
    TokenUsage,
    ToolCall,
)
from app.agent.utils import get_dict_from_nested_dataclasses, make_json_serializable


# ==============================================================
#  Step 基类
# ==============================================================

@dataclass
class MemoryStep:
    """所有 Step 的基类：必须知道自己怎么渲染成 messages。"""

    def dict(self) -> dict:
        return get_dict_from_nested_dataclasses(self)

    def to_messages(
        self,
        summary_mode: bool = False,
        mask_observation: bool = False,
    ) -> list[ChatMessage]:
        """
        Args:
            summary_mode: 摘要模式（丢掉冗长的模型输出/计划，供压缩与计划更新使用）
            mask_observation: 观测掩码（只对 ActionStep 有意义）：把 observation 正文
                换成一行占位符，保留「第几步 / 调了哪些工具 / 原来多长」。见 AgentMemory。
        """
        raise NotImplementedError


# ==============================================================
#  五种 Step
# ==============================================================

@dataclass
class SystemPromptStep(MemoryStep):
    system_prompt: str

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        if summary_mode:
            return []
        return [ChatMessage(role=MessageRole.SYSTEM, content=self.system_prompt)]


@dataclass
class TaskStep(MemoryStep):
    task: str
    # 本项目的多轮上下文（摘要 + 最近对话）直接拼进任务文本，见 runtime.compose_task
    task_images: list | None = None

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        return [ChatMessage(role=MessageRole.USER, content=f"New task:\n{self.task}")]


@dataclass
class ActionStep(MemoryStep):
    """
    一轮完整的 ReAct 步骤：模型输出 → 工具调用 → 观察结果。

    字段含义：
      model_input_messages  这一步喂给模型的完整 messages（调试/回放神器）
      model_output          模型原始输出文本（Thought，CodeAgent 时还含代码块）
      tool_calls            这一步发起的工具调用
      code_action           CodeAgent 专用：解析出来的可执行代码
      observations          观测结果文本（可能由多次工具调用的结果拼成）
      error                 本步的错误（可恢复错误会写回记忆继续下一轮）
      is_final_answer       是否为终止步
    """
    step_number: int
    timing: Timing = field(default_factory=Timing)
    model_input_messages: list[ChatMessage] | None = None
    tool_calls: list[ToolCall] | None = None
    error: Exception | None = None
    model_output_message: ChatMessage | None = None
    model_output: str | None = None
    code_action: str | None = None
    observations: str | None = None
    action_output: Any = None
    token_usage: TokenUsage | None = None
    is_final_answer: bool = False

    # CodeAgent 的代码已经写进 model_output 了，再渲染一遍 tool_calls 会重复占用
    # 上下文，因此 CodeAgent 会把它置为 False。（与上游 smolagents 的唯一渲染差异）
    render_tool_calls: bool = True

    # 本步因「上下文超限」被降级重试过（观测全掩码）。只用于观测与排障，
    # 不参与任何渲染决策。
    trimmed_for_context: bool = False

    def dict(self) -> dict:
        return {
            "step_number": self.step_number,
            "timing": self.timing.dict(),
            "model_input_messages": (
                [make_json_serializable(get_dict_from_nested_dataclasses(m)) for m in self.model_input_messages]
                if self.model_input_messages else None
            ),
            "tool_calls": [tc.dict() if hasattr(tc, "dict") else _tool_call_dict(tc) for tc in self.tool_calls]
            if self.tool_calls else [],
            "error": self.error.dict() if hasattr(self.error, "dict") else (
                {"type": type(self.error).__name__, "message": str(self.error)} if self.error else None
            ),
            "model_output_message": (
                make_json_serializable(get_dict_from_nested_dataclasses(self.model_output_message))
                if self.model_output_message else None
            ),
            "model_output": self.model_output,
            "code_action": self.code_action,
            "observations": self.observations,
            "action_output": make_json_serializable(self.action_output),
            "token_usage": self.token_usage.dict() if self.token_usage else None,
            "is_final_answer": self.is_final_answer,
            "trimmed_for_context": self.trimmed_for_context,
        }

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        messages: list[ChatMessage] = []

        # 1) 模型本轮的文本（Thought / 代码）
        if self.model_output is not None and not summary_mode:
            messages.append(
                ChatMessage(role=MessageRole.ASSISTANT, content=self.model_output.strip())
            )

        # 2) 工具调用记录（伪角色 tool-call，渲染时会降维成 assistant 文本）
        #
        # 这里刻意用「人类可读 + 合法 JSON 参数」的格式，而不是 smolagents 的
        # `str([{'id':…, 'function':…}])`：
        #   - Python repr 用单引号，既不是合法 JSON，又很像模型该模仿的格式，
        #     DeepSeek 会原样复读这段文本当作「工具调用」，导致解析失败、空转；
        #   - 改成 "Tool calls:\n- calc({...})" 之后，模型即使模仿也不会产生
        #     半个 JSON 对象，解析器的兜底也能正常兜住。
        if self.tool_calls is not None and self.render_tool_calls:
            lines = []
            for tc in self.tool_calls:
                arguments = (
                    tc.arguments if isinstance(tc.arguments, str)
                    else json.dumps(tc.arguments, ensure_ascii=False)
                )
                lines.append(f"- {tc.name}({arguments})")
            messages.append(
                ChatMessage(role=MessageRole.TOOL_CALL, content="Tool calls:\n" + "\n".join(lines))
            )

        # 3) 观测结果（伪角色 tool-response，渲染时会降维成 user 文本）
        #
        # mask_observation=True 时只留「骨架」：第几步、调了哪些工具、原来多少字符。
        # 这是本项目控制单次 run 上下文的核心手段（见 AgentMemory.masked_step_numbers）。
        if self.observations is not None:
            content = (
                _observation_placeholder(self)
                if mask_observation
                else f"Observation:\n{self.observations}"
            )
            messages.append(
                ChatMessage(
                    role=MessageRole.TOOL_RESPONSE,
                    content=content,
                )
            )

        # 4) 错误也要写回记忆，并明确提示「别再犯同样的错」
        if self.error is not None:
            content = f"Call id: {self.tool_calls[0].id}\n" if self.tool_calls else ""
            content += (
                "Error:\n"
                + str(self.error)
                + "\n现在请重试：注意不要重复之前的错误！如果已经连续失败多次，请换一种完全不同的思路。\n"
            )
            messages.append(ChatMessage(role=MessageRole.TOOL_RESPONSE, content=content))

        return messages


def _observation_placeholder(step: "ActionStep") -> str:
    """
    被掩码的 observation 长什么样。

    三个信息缺一不可：
      - **第几步**：模型才能把它和上面的思考/代码对上；
      - **调了哪些工具**：否则模型不知道自己已经检索过什么；
      - **原长度 + 可以重新调用**：避免它凭残缺信息硬答，也避免它无谓地重查。

    刻意不写「内容摘要」：写了就还得判断哪些内容重要，那是 P2 压缩器的事。
    """
    tools = "、".join(tc.name for tc in (step.tool_calls or [])) or "工具"
    size = len(step.observations or "")
    return (
        f"Observation:\n（第 {step.step_number} 步 {tools} 的输出共 {size:,} 字符，"
        f"已省略；如仍需细节可重新调用）"
    )


def _tool_call_dict(tool_call: ToolCall) -> dict:
    """把 ToolCall 转成 OpenAI tool_call 形状的 dict。"""
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_call.name,
            "arguments": make_json_serializable(tool_call.arguments),
        },
    }


@dataclass
class PlanningStep(MemoryStep):
    """周期性计划（`planning_interval` 开启时才有）。"""
    model_input_messages: list[ChatMessage]
    model_output_message: ChatMessage
    plan: str
    timing: Timing = field(default_factory=Timing)
    token_usage: TokenUsage | None = None

    def dict(self) -> dict:
        return {
            "model_input_messages": [
                make_json_serializable(get_dict_from_nested_dataclasses(m)) for m in self.model_input_messages
            ],
            "model_output_message": make_json_serializable(
                get_dict_from_nested_dataclasses(self.model_output_message)
            ),
            "plan": self.plan,
            "timing": self.timing.dict(),
            "token_usage": self.token_usage.dict() if self.token_usage else None,
        }

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        if summary_mode:
            return []
        # 第二条 user 消息是刻意的：制造一次角色翻转，防止模型顺着计划继续往下写
        return [
            ChatMessage(role=MessageRole.ASSISTANT, content=self.plan.strip()),
            ChatMessage(role=MessageRole.USER, content="现在按这个计划开始执行。"),
        ]


@dataclass
class FinalAnswerStep(MemoryStep):
    output: Any

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        return []


@dataclass
class CompactStep(MemoryStep):
    """
    LLM 压缩产物（P2）：把「较早的一批步骤」压成一段工作摘要。

    它**不是**普通 Step 的替代品：原始 `ActionStep` 仍然完整保留在 `AgentMemory.steps`
    里（trace / 回放 / 排障都不受影响），压缩只发生在**渲染**阶段——
    被覆盖的步骤不再进入 prompt，改由这一条摘要代表。

    字段：
        summary           压缩后的摘要文本
        covered_upto_step 覆盖到第几个 ActionStep（含），渲染时该步及更早的步骤被跳过
        dropped_chars     被压缩掉的总字符数（用于日志与基准）
        token_usage       压缩这次模型调用的用量（计入 run 总成本）
    """
    summary: str
    covered_upto_step: int
    dropped_chars: int = 0
    timing: Timing = field(default_factory=Timing)
    token_usage: TokenUsage | None = None

    def dict(self) -> dict:
        return {
            "summary": self.summary,
            "covered_upto_step": self.covered_upto_step,
            "dropped_chars": self.dropped_chars,
            "timing": self.timing.dict(),
            "token_usage": self.token_usage.dict() if self.token_usage else None,
        }

    def to_messages(self, summary_mode: bool = False, mask_observation: bool = False) -> list[ChatMessage]:
        if summary_mode:
            # 摘要模式下保留压缩结果：它本身就是「摘要」，再丢一次就真没信息了
            pass
        # 与 PlanningStep 同理：第二条 user 消息制造角色翻转，避免模型顺着摘要继续写
        return [
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"【历史工作摘要（第 1~{self.covered_upto_step} 步，原始记录已压缩）】\n{self.summary}",
            ),
            ChatMessage(
                role=MessageRole.USER,
                content="以上是已经完成的工作。请继续完成任务，不要重复已完成的部分。",
            ),
        ]


# ==============================================================
#  AgentMemory
# ==============================================================

class AgentMemory:
    """
    Agent 的全部记忆：一个 system prompt + 一串 Step。

    注意 `write_memory_to_messages()` 是**唯一**把记忆变成 prompt 的地方，
    这是这套设计的核心约束：渲染规则属于 Step 自己，Agent 只负责串起来。
    """

    def __init__(self, system_prompt: str):
        self.system_prompt: SystemPromptStep = SystemPromptStep(system_prompt=system_prompt)
        self.steps: list[MemoryStep] = []
        # P2 压缩产物；None 表示还没压缩过（默认路径，行为与旧版完全一致）
        self.compaction: CompactStep | None = None
        # 压缩次数（观测用：基准与日志会读它）
        self.compaction_count: int = 0

    def reset(self):
        """清空步骤，保留 system prompt。"""
        self.steps = []
        self.compaction = None
        self.compaction_count = 0

    def add(self, step: MemoryStep):
        self.steps.append(step)

    # ---------------- 观测掩码（上下文预算的核心） ----------------

    def masked_step_numbers(self, keep_last_observations: int | None) -> set[int]:
        """
        算出「哪些步骤的 observation 应该被掩码」。

        三条判据，缺一不可：
          1. 必须是 `ActionStep`（计划/任务步骤没有观测，且本身很短）；
          2. 不在最近 `keep_last_observations` 个 ActionStep 之内——最近几步的观测
             通常正是下一步要做判断的依据，删了会直接让模型失去上下文；
          3. `error is None` 且不是最终答案步：错误信息很短、却是「别再犯」的关键，
             最终答案步的观测就是答案本身，两者都不能删。

        Args:
            keep_last_observations: `None` 表示不掩码（旧行为，测试与离线脚本默认走这条）。
                0 表示除错误/最终答案外全部掩码（上下文超限时的紧急降级）。
        """
        if keep_last_observations is None:
            return set()

        keep = max(0, int(keep_last_observations))
        action_steps = [s for s in self.steps if isinstance(s, ActionStep)]
        candidates = action_steps[:-keep] if keep else action_steps
        return {
            s.step_number
            for s in candidates
            if s.observations and s.error is None and not s.is_final_answer
        }

    def to_messages(
        self,
        summary_mode: bool = False,
        keep_last_observations: int | None = None,
    ) -> list[ChatMessage]:
        """
        Args:
            summary_mode: 摘要模式（计划更新、兜底总结用）
            keep_last_observations: 观测掩码策略；`None` = 不掩码（完全等价于旧行为）

        渲染顺序：system → Task → (压缩摘要) → 未被压缩的步骤。
        被压缩覆盖的步骤**不会消失**，只是不进入 prompt（原始对象仍在 `self.steps` 里）。
        """
        masked = self.masked_step_numbers(keep_last_observations)
        cutoff = self._compaction_cutoff()
        messages = self.system_prompt.to_messages(summary_mode=summary_mode)
        has_task = False

        for index, step in enumerate(self.steps):
            if isinstance(step, TaskStep):
                has_task = True
                messages.extend(step.to_messages(summary_mode=summary_mode))
                if self.compaction is not None:
                    messages.extend(self.compaction.to_messages(summary_mode=summary_mode))
                continue
            if index <= cutoff:
                continue
            step_number = getattr(step, "step_number", None)
            messages.extend(
                step.to_messages(
                    summary_mode=summary_mode,
                    mask_observation=step_number in masked,
                )
            )

        # 极端情况：记忆里还没有 TaskStep 就先有了压缩结果（不应发生，但别让摘要丢掉）
        if self.compaction is not None and not has_task:
            messages[0:0] = self.compaction.to_messages(summary_mode=summary_mode)

        return messages

    def _compaction_cutoff(self) -> int:
        """返回「被压缩覆盖的最后一步」在 `steps` 里的下标；没压缩过返回 -1。"""
        if self.compaction is None:
            return -1
        target = self.compaction.covered_upto_step
        cutoff = -1
        for index, step in enumerate(self.steps):
            if isinstance(step, ActionStep) and step.step_number <= target:
                cutoff = index
        return cutoff

    def rendered_chars(self, summary_mode: bool = False, keep_last_observations: int | None = None) -> int:
        """当前渲染出来的 prompt 字符数（日志/基准用，不做额外分配）。"""
        return sum(
            len(m.to_text())
            for m in self.to_messages(
                summary_mode=summary_mode,
                keep_last_observations=keep_last_observations,
            )
        )

    def get_succinct_steps(self) -> list[dict]:
        """精简视图：去掉最占空间的 model_input_messages。"""
        return [
            {k: v for k, v in step.dict().items() if k != "model_input_messages"}
            for step in self.steps
        ]

    def get_full_steps(self) -> list[dict]:
        return [step.dict() for step in self.steps] if self.steps else []

    def return_full_code(self) -> str:
        """CodeAgent 专用：把每一步的代码拼成一段完整脚本（可复现/可存档）。"""
        return "\n\n".join(
            step.code_action
            for step in self.steps
            if isinstance(step, ActionStep) and step.code_action
        )

    def total_token_usage(self) -> TokenUsage | None:
        """汇总 token 用量；有任一步缺失用量则返回 None（与 smolagents 语义一致）。"""
        total = TokenUsage()
        for step in self.steps:
            if isinstance(step, (ActionStep, PlanningStep)):
                if step.token_usage is None:
                    return None
                total = total + step.token_usage
        # 压缩调用同样花钱，必须计入 run 总成本
        if self.compaction is not None and self.compaction.token_usage is not None:
            total = total + self.compaction.token_usage
        return total


# ==============================================================
#  步骤回调
# ==============================================================

class CallbackRegistry:
    """
    按 Step 类型注册回调（日志 / 计费 / 落库 / 审计都挂在这里）。

    这样做的好处：引擎不必知道有哪些观察者，观察者也不必改引擎。
    """

    def __init__(self):
        self._callbacks: dict[Type[MemoryStep], list[Callable]] = {}

    def register(self, step_cls: Type[MemoryStep], callback: Callable):
        self._callbacks.setdefault(step_cls, []).append(callback)

    def callback(self, memory_step: MemoryStep, **kwargs):
        for cls in memory_step.__class__.__mro__:
            for cb in self._callbacks.get(cls, []):
                cb(memory_step, **kwargs)


def now_timing() -> Timing:
    return Timing(start_time=time.time())
