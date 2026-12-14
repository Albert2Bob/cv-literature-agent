"""
子 Agent 委派（managed agents）
================================

把「另一个 MultiStepAgent」包装成父 Agent 的一个工具，实现**深度 = 1** 的委派：

    父 Agent（manager）                     子 Agent（worker）
    ─────────────────                       ──────────────────
    决定「做什么」                           在独立上下文里决定「怎么做」
    调 literature_scout(task="…")  ───────▶  自己的 SystemPrompt + 工具 + Memory
    只把一份报告写回自己的 Memory   ◀───────  返回结论 + 工作摘要

对应 smolagents 的 `managed_agents`，但按本项目的工具协议重写：上游是把 Agent
对象直接混进工具列表（依赖鸭子类型），本项目要求严格的 `Tool` 子类
（`_setup_tools` 会做类型检查，`validate_tool_arguments` 直接读 `inputs`），
所以这里用 `ManagedAgentTool` 做适配。

### 三个刻意的约束（与上游的差异）

| 约束 | smolagents | 本项目 | 原因 |
|---|---|---|---|
| 深度 | 可任意嵌套 | 只能 1 层 | 每多一层，token 与调试成本指数上升 |
| 预算 | 无 | 次数 + 子步数 + 墙钟 | 父层 `max_steps` 数不到子 Agent 的步数 |
| 报告 | 原始答案（可选附全量摘要） | 截断 + 结构化摘要 | 防止子 Agent 的长报告撑爆父上下文 |

### 失败策略

子 Agent 失败（撞步数上限、模型调用报错、工具异常）**不向上抛**，而是返回一份
「失败报告 + 已有进展摘要」作为 observation。理由：父 Agent 还有预算，它应该
看到失败原因后自己换一条路，而不是整轮对话直接 500。

### 事件透传

`run_stream()` 把子 Agent 的每一步包成 `SubAgentEvent` 交回父层，runtime 再渲染成
`[THINK] [literature_scout] …` 这样的带归属事件。`forward()` 是给 CodeAgent 用的
同步版本（代码里调用子 Agent 时拿不到流），此时事件不透传、只留报告。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

from app.agent.errors import AgentToolCallError
from app.agent.memory import ActionStep, FinalAnswerStep
from app.agent.tools import Tool, validate_tool_arguments
from app.agent.types import SubAgentEvent
from app.agent.utils import populate_template, truncate_content
from app.logging_conf import get_logger, shorten

log = get_logger("agent.managed")

# 子 Agent 报告的上限：父 Agent 要把这份报告放进下一轮 prompt，
# 太长会把父层的上下文挤掉（宁可截断，也不要整段灌进去）。
MAX_REPORT_CHARS = 4_000
# 工作摘要（附在报告后）的上限
MAX_SUMMARY_CHARS = 1_200


# ==============================================================
#  预算
# ==============================================================

@dataclass
class DelegationLimits:
    """
    委派预算。由 runtime 从配置注入，离线测试可以直接构造。

    - max_delegations: 一次父 Agent 运行里最多委派几次
    - max_child_steps: 每个子 Agent 最多跑几步（还会受子 Agent 自身 max_steps 约束）
    - timeout_seconds: 整轮委派的总墙钟预算（所有子 Agent 共享）
    """
    max_delegations: int = 2
    max_child_steps: int = 3
    timeout_seconds: int = 90


@dataclass
class DelegationBudget:
    """一次父 Agent 运行内的委派计数与计时。每次 `run()` 都会重建。"""

    limits: DelegationLimits = field(default_factory=DelegationLimits)
    started_at: float = field(default_factory=time.time)
    used: int = 0

    def remaining_seconds(self) -> float:
        return self.limits.timeout_seconds - (time.time() - self.started_at)

    def try_consume(self) -> str | None:
        """
        尝试占用一次委派额度。

        返回 None 表示可以委派；返回字符串表示拒绝原因（由调用方转成 observation，
        让父 Agent 知道「预算用完了，请自己完成」）。
        """
        if self.used >= self.limits.max_delegations:
            return f"本次运行最多允许 {self.limits.max_delegations} 次委派，已经用完"
        if self.remaining_seconds() <= 5:
            return f"本次运行的委派总时长（{self.limits.timeout_seconds} 秒）已用完"
        self.used += 1
        return None

    def child_max_steps(self, child_max_steps: int) -> int:
        return max(1, min(child_max_steps, self.limits.max_child_steps))


# ==============================================================
#  适配器：子 Agent → Tool
# ==============================================================

class ManagedAgentTool(Tool):
    """
    把一个子 Agent 包装成父 Agent 可调用的工具。

    子 Agent 必须是「已经构造好的 MultiStepAgent 实例」，并且：
      - 有合法的 `name`（Python 标识符，因为 CodeAgent 会把它当函数名）与 `description`；
      - 自己不能再持有 `managed_agents`（深度=1，由父类在装配时校验）。

    这里只负责「调用 + 报告包装 + 预算」；名字唯一性、模板存在性、深度限制
    都由 `MultiStepAgent._setup_managed_agents()` 统一校验。
    """

    # 类属性占位：真正的值在 __init__ 里按子 Agent 覆盖（Tool 的自检只要求类属性存在）
    name = "managed_agent"
    description = "调用一个子 Agent 完成任务，返回它的结论报告。"
    inputs = {
        "task": {"type": "string", "description": "交给子 Agent 的完整任务描述（它看不到父 Agent 的对话历史）"},
        "additional_args": {
            "type": "object",
            "description": "额外上下文变量（可选），会以变量说明的形式追加到子任务里",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        agent: Any,
        task_template: str,
        report_template: str,
        budget_provider: Callable[[], DelegationBudget] | None = None,
        provide_run_summary: bool = True,
    ):
        if not getattr(agent, "name", ""):
            raise ValueError("子 Agent 必须有 name")
        if not getattr(agent, "description", ""):
            raise ValueError(f"子 Agent {agent.name} 必须有 description（模型靠它决定什么时候委派）")

        self.agent = agent
        self.name = agent.name
        self.description = agent.description
        self.task_template = task_template
        self.report_template = report_template
        self.budget_provider = budget_provider or (lambda: DelegationBudget())
        self.provide_run_summary = provide_run_summary
        # 最近一次委派的报告：run_stream 结束时写回，供父层当 observation 用
        self.last_report: str | None = None
        super().__init__()

    # ---------------- 对外两种调用形态 ----------------

    def forward(self, task: str, additional_args: dict | None = None) -> str:
        """
        同步执行（CodeAgent 在代码里调用子 Agent 时走这里）。

        失败与预算不足都不抛异常：返回降级报告，父 Agent 的 ActionStep 会把
        这份报告当 observation，下一轮自己决定怎么办。
        """
        refusal = self._consume()
        if refusal:
            self.last_report = self._refusal_report(refusal)
            return self.last_report
        try:
            result = self.agent.run(
                self._full_task(task),
                stream=False,
                reset=True,
                additional_args=additional_args,
                max_steps=self._child_steps(),
            )
            self.last_report = self._build_report(result)
        except Exception as exc:  # noqa: BLE001 - 子 Agent 失败必须降级，不能拖垮父层
            self.last_report = self._build_failure_report(exc)
        return self.last_report

    def run_stream(self, arguments: Any) -> Generator[SubAgentEvent, None, None]:
        """
        流式执行（ToolCallingAgent 走这里，能看到子 Agent 的每一步）。

        `arguments` 是模型给的参数：dict（`{"task": ...}`）或裸字符串都接受。
        结束时把报告写进 `self.last_report`。
        """
        task, additional_args = self._normalize_arguments(arguments)
        refusal = self._consume()
        if refusal:
            self.last_report = self._refusal_report(refusal)
            return

        result: Any = None
        try:
            for event in self.agent.run(
                self._full_task(task),
                stream=True,
                reset=True,
                additional_args=additional_args,
                max_steps=self._child_steps(),
            ):
                if isinstance(event, FinalAnswerStep):
                    result = event.output
                yield SubAgentEvent(agent=self.name, event=event)
        except Exception as exc:  # noqa: BLE001
            log.warning("子 Agent %s 执行失败: %s: %s", self.name, type(exc).__name__, shorten(str(exc), 160))
            # 字符串事件由 runtime 渲染成 [WARN]
            yield SubAgentEvent(agent=self.name, event=f"执行失败：{type(exc).__name__}: {exc}")
            self.last_report = self._build_failure_report(exc)
            return

        self.last_report = self._build_report(result)

    # ---------------- 内部 ----------------

    def _consume(self) -> str | None:
        return self.budget_provider().try_consume()

    def _child_steps(self) -> int:
        return self.budget_provider().child_max_steps(self.agent.max_steps)

    def _normalize_arguments(self, arguments: Any) -> tuple[str, dict | None]:
        if isinstance(arguments, dict):
            try:
                validate_tool_arguments(self, arguments)
            except (ValueError, TypeError) as exc:
                # 与普通工具保持一致：参数错误是可恢复错误，交给父层的错误回灌机制
                raise AgentToolCallError(str(exc)) from exc
            return str(arguments["task"]), arguments.get("additional_args")
        return str(arguments), None

    def _full_task(self, task: str) -> str:
        return populate_template(self.task_template, {"name": self.name, "task": task})

    def _build_report(self, result: Any) -> str:
        answer = result if isinstance(result, str) else ("" if result is None else str(result))
        answer = answer.strip()

        if answer:
            report = populate_template(self.report_template, {"name": self.name, "final_answer": answer})
        else:
            # 子 Agent 撞步数上限时，兜底总结可能拿不到文本答案；此时报告里至少要有工作摘要
            report = (
                f"子 Agent '{self.name}' 已结束，但没有给出文字结论（通常是撞到了步数上限）。\n"
                "以下是它实际做过的事情，请据此判断下一步："
            )

        if self.provide_run_summary:
            summary = self._work_summary()
            if summary:
                report += "\n\n<summary_of_work>\n" + summary + "\n</summary_of_work>"
        return truncate_content(report, MAX_REPORT_CHARS)

    def _build_failure_report(self, exc: Exception) -> str:
        report = (
            f"子 Agent '{self.name}' 未能完成任务：{type(exc).__name__}: {exc}\n"
            "它已经做过的尝试如下（供你判断下一步）：\n"
            f"{self._work_summary() or '（没有可用进展）'}\n"
            "请换一种方式：自己调用工具完成，或把任务拆得更小再委派。"
        )
        return truncate_content(report, MAX_REPORT_CHARS)

    def _refusal_report(self, reason: str) -> str:
        return (
            f"本次委派被拒绝：{reason}。\n"
            "请不要再委派，直接用你自己的工具完成任务；如果信息不足，就在答案里说明缺少什么。"
        )

    def _work_summary(self) -> str:
        """把子 Agent 的 ActionStep 压成几行，附在报告后面，方便父 Agent 复核。"""
        steps = [s for s in getattr(self.agent.memory, "steps", []) if isinstance(s, ActionStep)]
        if not steps:
            return ""

        lines: list[str] = []
        for step in steps[-4:]:
            if (
                not step.tool_calls
                and not step.observations
                and not step.model_output
                and step.error is None
            ):
                # 兜底总结产生的空步骤：不占摘要篇幅
                continue
            tools = "、".join(tc.name for tc in (step.tool_calls or [])) or "（无工具调用）"
            observation = (step.observations or step.model_output or "").strip().replace("\n", " ")
            lines.append(f"- 第 {step.step_number} 步：{tools} → {shorten(observation, 120)}")
            if step.error is not None:
                lines.append(f"  ⚠️ 该步失败：{shorten(str(step.error), 120)}")
        return truncate_content("\n".join(lines), MAX_SUMMARY_CHARS)
