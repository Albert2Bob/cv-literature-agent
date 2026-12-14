"""
历史压缩器（P2）：把「较早的步骤」压成一段摘要
==============================================

为什么需要它
------------
观测掩码（P0）是**无状态**的：它只是不把旧观测发出去，模型仍能看到「第 3 步我调了
search_arxiv，返回 8,412 字符，已省略」。当任务确实依赖那 8,412 字符里的结论时，
模型只能重新调用工具——这就是掩码的天花板。

压缩器解决的是这个天花板：在超预算时，**花一次模型调用**，把旧步骤里的结论固化下来，
以一段几百字的摘要替代它们，同时把原始步骤从 prompt 里彻底移除。

设计上的三个硬约束
------------------
1. **只在渲染侧生效**：`CompactStep` 是「渲染替身」，原始 `ActionStep` 原样保留，
   所以 trace、回放、事后排障都不受影响。
2. **压缩本身也要花钱**：压缩 prompt 里的每条旧观测都要先按 `source_chars` 截断，
   否则「为了省 token 而花掉同样多的 token」。触发阈值也定得比较高（默认 70%）。
3. **必须带断路器**：连续失败 N 次就彻底放弃，避免每一步都白烧一次调用
   （这条借鉴 Claude Code 的 auto-compact 实现）。

接入方式
--------
`MultiStepAgent._run_stream()` 在每一轮开始前调用 `maybe_condense(self)`；
是否启用、阈值多少由 `Config.AGENT_COMPACT*` 决定，默认关闭。
"""
import time
from typing import TYPE_CHECKING

from app.agent.memory import ActionStep, CompactStep, PlanningStep
from app.agent.types import ChatMessage, MessageRole, Timing

if TYPE_CHECKING:
    from app.agent.agents import MultiStepAgent
    from app.agent.models import Model

# 压缩 prompt 里允许保留的摘要长度上限（字符）
DEFAULT_SUMMARY_CHARS = 1200
# 压缩 prompt 里每条旧观测最多保留的字符数（防止「压缩也超窗」）
DEFAULT_SOURCE_CHARS = 1500
# 估算 token 时每 token 对应的字符数（与 chat_history 的惯例一致）
CHARS_PER_TOKEN = 2
# 至少能回收这么多字符才值得压缩（约等于一次压缩调用的成本量级）
DEFAULT_MIN_RECLAIM_CHARS = 4000

COMPACT_PROMPT = """\
你是一次 Agent 运行的上下文压缩器。下面会给出「较早的步骤记录」（已按预算截断），
请把它压缩成一段工作摘要，供后续步骤继续使用。

要求：
1. 只保留：已经做过什么、得到了什么结论或数据、哪些尝试失败/走不通；
2. 关键实体原样保留：模型名、数据集名、指标数值、论文标题、URL；
3. 不要编造；拿不准的写「不确定」；
4. 不要输出分析过程，直接给摘要，不超过 {summary_chars} 字。

【原始任务】
{task}

【较早的步骤记录】
{records}

【工作摘要】"""


class HistoryCondenser:
    """
    超预算时把旧步骤压成摘要。

    Args:
        model:            用来生成摘要的模型（与 Agent 同一个即可；要更省也可以换成小模型）
        window_tokens:    模型上下文窗口，用于计算触发阈值
        trigger_ratio:    掩码后的 prompt 超过窗口的这个比例时才压缩
        max_failures:     连续失败多少次后彻底放弃（断路器）
        keep_last_steps:  最近几步不参与压缩（它们正是下一步的依据）
        summary_chars:    摘要长度上限
        source_chars:     压缩输入里每条观测的截断长度
        min_reclaim_chars: 至少能回收这么多字符才值得压缩（压缩本身有成本）
    """

    def __init__(
        self,
        model: "Model",
        window_tokens: int = 64_000,
        trigger_ratio: float = 0.7,
        max_failures: int = 2,
        keep_last_steps: int = 2,
        summary_chars: int = DEFAULT_SUMMARY_CHARS,
        source_chars: int = DEFAULT_SOURCE_CHARS,
        min_reclaim_chars: int = DEFAULT_MIN_RECLAIM_CHARS,
    ):
        self.model = model
        self.window_tokens = max(1, int(window_tokens))
        self.trigger_ratio = float(trigger_ratio)
        self.max_failures = max(1, int(max_failures))
        self.keep_last_steps = max(0, int(keep_last_steps))
        self.summary_chars = max(200, int(summary_chars))
        self.source_chars = max(200, int(source_chars))
        self.min_reclaim_chars = max(0, int(min_reclaim_chars))

        self.failures = 0          # 连续失败次数（成功后清零）
        self.compactions = 0       # 成功压缩次数
        self.skipped_reason = ""   # 最近一次没压缩的原因（观测/排障用）

    # ---------------- 对外入口 ----------------

    def maybe_condense(self, agent: "MultiStepAgent") -> bool:
        """
        需要且值得压缩时执行一次；返回是否真的压缩了。

        任何异常都被吞掉并计入断路器：压缩是「优化」，失败绝不能影响主流程。
        """
        if self.failures >= self.max_failures:
            self.skipped_reason = "断路器已打开"
            return False

        candidates = self._candidates(agent.memory.steps)
        if not candidates:
            self.skipped_reason = "可压缩步骤不足"
            return False
        # 已经压到这一步了：没有新内容可压，别重复花一次调用
        compaction = agent.memory.compaction
        if compaction is not None and candidates[-1].step_number <= compaction.covered_upto_step:
            self.skipped_reason = "无新增可压缩内容"
            return False
        # 回收量太小就不值得压（压缩调用本身也要花钱）
        reclaimable = sum(
            len(s.observations or "") + len(s.model_output or "") for s in candidates
        )
        if reclaimable < self.min_reclaim_chars:
            self.skipped_reason = f"可回收字符太少（{reclaimable:,}）"
            return False

        estimated = agent.memory.rendered_chars(
            keep_last_observations=getattr(agent, "keep_last_observations", None)
            if getattr(agent, "observation_masking", False) else None
        ) // CHARS_PER_TOKEN
        if estimated < self.trigger_ratio * self.window_tokens:
            self.skipped_reason = f"未达阈值（{estimated:,} / {int(self.trigger_ratio * self.window_tokens):,}）"
            return False

        return self._condense(agent, candidates)

    # ---------------- 内部 ----------------

    def _candidates(self, steps: list) -> list[ActionStep]:
        """可压缩的步骤：除最近 keep_last_steps 个 ActionStep 之外的全部。"""
        action_steps = [s for s in steps if isinstance(s, ActionStep)]
        return action_steps[:-self.keep_last_steps] if self.keep_last_steps else action_steps

    def _condense(self, agent: "MultiStepAgent", candidates: list[ActionStep]) -> bool:
        covered_upto = candidates[-1].step_number
        covered_ids = {id(s) for s in candidates}
        # 用下标确定压缩范围：范围里的计划步骤也一并压掉（它只对当时有效）
        cutoff_index = max(
            (i for i, s in enumerate(agent.memory.steps) if id(s) in covered_ids),
            default=-1,
        )
        records = self._render_records(agent.memory.steps[: cutoff_index + 1])
        prompt = [
            ChatMessage(
                role=MessageRole.USER,
                content=COMPACT_PROMPT.format(
                    summary_chars=self.summary_chars,
                    task=_shorten(agent.task or "(未知)", 400),
                    records=records,
                ),
            )
        ]

        started = time.time()
        try:
            message = self.model.generate(prompt)
        except Exception as exc:  # noqa: BLE001 - 压缩失败不能拖垮主流程
            self.failures += 1
            self.skipped_reason = f"压缩调用失败（{type(exc).__name__}）"
            return False

        summary = (message.to_text() or "").strip()
        if not summary:
            self.failures += 1
            self.skipped_reason = "压缩结果为空"
            return False

        dropped = sum(
            len(s.observations or "") + len(s.model_output or "") for s in candidates
        )
        agent.memory.compaction = CompactStep(
            summary=_shorten(summary, self.summary_chars),
            covered_upto_step=covered_upto,
            dropped_chars=dropped,
            timing=Timing(start_time=started, end_time=time.time()),
            token_usage=message.token_usage,
        )
        agent.memory.compaction_count += 1
        self.failures = 0
        self.compactions += 1
        self.skipped_reason = ""
        return True

    def _render_records(self, steps: list) -> str:
        """
        把待压缩的步骤渲染成「人话记录」。

        刻意不直接复用 `to_messages()`：那会带上一堆伪角色前缀，既占字符又不利于模型阅读。
        这里只要「第几步、调了什么、结果要点」。TaskStep 不在列表里（它是当前任务，
        由 prompt 的【原始任务】段单独给出）。
        """
        lines: list[str] = []
        for step in steps:
            if isinstance(step, PlanningStep):
                lines.append(f"[计划] {_shorten(step.plan, 300)}")
                continue
            if not isinstance(step, ActionStep):
                continue
            tools = "、".join(tc.name for tc in (step.tool_calls or [])) or "（无工具）"
            lines.append(f"[第 {step.step_number} 步] 调用：{tools}")
            if step.model_output:
                lines.append("  思考：" + _shorten(step.model_output, 400))
            if step.observations:
                lines.append("  结果：" + _shorten(step.observations, self.source_chars))
            if step.error is not None:
                lines.append("  失败：" + _shorten(str(step.error), 200))
        return "\n".join(lines)


def _shorten(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "…（已截断）"
