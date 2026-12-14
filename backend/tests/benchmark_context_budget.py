"""
上下文预算基准：单次 run 内的 prompt 增长与总输入成本
=====================================================

为什么需要这个脚本
------------------
Agent 的成本不是「一次调用多少钱」，而是「每个 step 把整段历史重发一遍」。
所以一个改动好不好，不能只看最终答案对不对，还要看：

    peak_tokens   单步最大输入（决定「会不会直接超窗报错」）
    total_tokens  全程输入之和（决定「这一轮对话花多少钱」）

本脚本用真实内核（MultiStepAgent + AgentMemory 渲染）跑完全离线的模拟任务，
把这两个数字量出来，并支持逐层打开优化开关，得到「修改前 / 修改后」的对比。

用法
----
    python backend/tests/benchmark_context_budget.py            # 跑全部阶段
    python backend/tests/benchmark_context_budget.py --stage p0 # 只跑某阶段

注意
----
token 用 `chars // 2` 估算（与 chat_history 的惯例一致）。对中文这是**低估**，
真实约 `chars * 0.7`，所以绝对值偏乐观，但相对比较（前后差异）是有效的。
"""
import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agents import CodeAgent, ToolCallingAgent  # noqa: E402
from app.agent.condense import HistoryCondenser  # noqa: E402
from app.agent.errors import AgentGenerationError  # noqa: E402
from app.agent.models import ScriptedModel  # noqa: E402
from app.agent.tools import Tool  # noqa: E402
from app.agent.types import (  # noqa: E402
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    TokenUsage,
)
from app.logging_conf import setup_logging  # noqa: E402

# 基准只关心数字，不关心过程日志；WARNING 及以上仍保留（能看出降级/重试）
setup_logging(level="WARNING", to_file=False)
logging.disable(logging.WARNING)

# 模拟「模型窗口」：超过这个量，真实 API 会返回 400
WINDOW_TOKENS = 60_000
CHARS_PER_TOKEN = 2


# ==============================================================
#  假工具：返回指定长度的文本，用来构造可控的观测尺寸
# ==============================================================

class FetchTool(Tool):
    name = "fetch"
    description = "返回指定字符数的模拟检索结果。"
    inputs = {"n": {"type": "integer", "description": "字符数"}}
    output_type = "string"

    def __init__(self, name: str = "fetch", max_observation_chars: int | None = None):
        self.name = name
        self.max_observation_chars = max_observation_chars
        self.is_initialized = True      # 跳过 Tool.setup() 的懒加载
        self.calls: list[int] = []

    def forward(self, n: int) -> str:
        self.calls.append(int(n))
        return "文" * int(n)


# ==============================================================
#  会记账的脚本化模型：记录每次 prompt 长度，并按窗口模拟超限报错
# ==============================================================

@dataclass
class RunStats:
    prompts: list[int] = field(default_factory=list)   # 成功调用的 prompt 字符数
    rejected: list[int] = field(default_factory=list)  # 被窗口拒绝的 prompt 字符数
    calls: int = 0
    failed_step: int | None = None
    finished: bool = False
    trimmed_steps: int = 0        # 被「超窗降级」救回来的步骤数（P0.5）
    compacted: int = 0            # 触发的 LLM 压缩次数（P2）
    compact_prompts: list[int] = field(default_factory=list)  # 压缩调用自身的 prompt

    @property
    def peak_tokens(self) -> int:
        """成功调用的峰值（失败那次的 prompt 不计入：它没有产生任何价值）。"""
        return (max(self.prompts) // CHARS_PER_TOKEN) if self.prompts else 0

    @property
    def total_tokens(self) -> int:
        """全程真实消耗：成功 + 被拒绝 + 压缩调用都算钱。"""
        return (
            sum(self.prompts) + sum(self.rejected) + sum(self.compact_prompts)
        ) // CHARS_PER_TOKEN


class RecordingModel(ScriptedModel):
    """在 ScriptedModel 外面套一层：记账 + 模拟上下文窗口。"""

    def __init__(self, responses, stats: RunStats, window_tokens: int = WINDOW_TOKENS):
        super().__init__(responses)
        self.stats = stats
        self.window_tokens = window_tokens

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        chars = sum(len(m.to_text()) for m in messages)
        if chars // CHARS_PER_TOKEN > self.window_tokens:
            self.stats.rejected.append(chars)
            raise AgentGenerationError(
                f"模型调用失败: BadRequestError: This model's maximum context length is "
                f"{self.window_tokens} tokens. However, you requested "
                f"{chars // CHARS_PER_TOKEN} tokens."
            )
        self.stats.prompts.append(chars)
        self.stats.calls += 1
        return super().generate(
            messages, stop_sequences=stop_sequences, tools_to_call_from=tools_to_call_from
        )


class CondenseRecordingModel(ScriptedModel):
    """压缩器专用模型：固定返回一段摘要，同时把它自己的 prompt 计入成本。"""

    def __init__(self, stats: RunStats):
        super().__init__(["【摘要】已完成：检索到 3 篇 3DGS 压缩论文；结论是 A 方法压缩率高、"
                          "B 方法保真度好；C 方法因缺少代码未能复现。关键指标保留：PSNR 28.4。"])
        self.stats_holder = stats.compact_prompts

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.stats_holder.append(sum(len(m.to_text()) for m in messages))
        return super().generate(
            messages, stop_sequences=stop_sequences, tools_to_call_from=tools_to_call_from
        )


# ==============================================================
#  脚本：每一步调哪些工具、每个工具返回多少字符
# ==============================================================

def tool_call_message(specs: list[tuple[str, dict, int]], step: int) -> ChatMessage:
    """构造一条「模型决定调用若干工具」的消息。"""
    calls = []
    for index, (name, args, _) in enumerate(specs, start=1):
        calls.append(
            ChatMessageToolCall(
                function=ChatMessageToolCallFunction(name=name, arguments=args),
                id=f"call_{step}_{index}",
            )
        )
    return ChatMessage(role=MessageRole.ASSISTANT, content="我需要检索。", tool_calls=calls)


def final_answer_message(answer: str = "完成") -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="结束。",
        tool_calls=[
            ChatMessageToolCall(
                function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": answer}),
                id="call_final",
            )
        ],
    )


def build_tool_calling_run(step_specs: list[list[tuple[str, dict, int]]], tools: list[Tool]):
    """把「每步调什么工具」变成一段脚本，最后一步收敛到 final_answer。"""
    responses = [tool_call_message(specs, i) for i, specs in enumerate(step_specs, start=1)]
    responses.append(final_answer_message())
    return responses


# ==============================================================
#  场景
# ==============================================================

@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    steps: int
    tools_per_step: int
    chars_per_tool: int


SCENARIOS = [
    Scenario("typical", "A 典型：8 步 × 1 工具 × 1.2k", steps=8, tools_per_step=1, chars_per_tool=1200),
    Scenario("dense", "B 密集检索：6 步 × 3 工具 × 8k", steps=6, tools_per_step=3, chars_per_tool=8000),
    # C 用来验证 P0.5：掩码 keep=2 也顶不住「单步 4×20k」，只有降级到 keep=0 才活得下来
    Scenario("huge", "C 超长单步：3 步 × 4 工具 × 20k", steps=3, tools_per_step=4, chars_per_tool=20_000),
]


@dataclass(frozen=True)
class Strategy:
    key: str
    label: str
    masking: bool = False
    keep_last: int = 2
    observation_max_chars: int | None = None
    per_tool_chars: int | None = None
    compact: bool = False


STRATEGIES = [
    Strategy("baseline", "修改前（无任何预算）"),
    Strategy("p0", "P0 观测掩码 keep=2", masking=True, keep_last=2),
    Strategy("p1", "P0+P1 掩码 + 单步 12k / 单工具 6k",
             masking=True, keep_last=2, observation_max_chars=12_000, per_tool_chars=6_000),
    Strategy("p2only", "P0+P2 掩码 + 压缩（不做单步截断）",
             masking=True, keep_last=2, compact=True),
    Strategy("p2", "P0+P1+P2 掩码 + 截断 + 压缩",
             masking=True, keep_last=2, observation_max_chars=12_000,
             per_tool_chars=6_000, compact=True),
]


def run_scenario(scenario: Scenario, strategy: Strategy) -> RunStats:
    """跑一次完整任务，返回记账结果。"""
    stats = RunStats()
    search_tools = []
    for i in range(scenario.tools_per_step):
        search_tools.append(
            FetchTool(name=f"search_{i}", max_observation_chars=strategy.per_tool_chars)
        )
    fake_tools = list(search_tools)

    step_specs = [
        [(f"search_{i % len(search_tools)}", {"n": scenario.chars_per_tool}, scenario.chars_per_tool)
         for i in range(scenario.tools_per_step)]
        for _ in range(scenario.steps)
    ]
    responses = build_tool_calling_run(step_specs, fake_tools)

    condenser = None
    if strategy.compact:
        condenser = HistoryCondenser(
            model=CondenseRecordingModel(stats),
            window_tokens=WINDOW_TOKENS,
            trigger_ratio=0.7,
            max_failures=2,
            keep_last_steps=strategy.keep_last,
        )

    agent = ToolCallingAgent(
        tools=fake_tools,
        model=RecordingModel(responses, stats),
        instructions="基准测试",
        max_steps=scenario.steps + 1,
        observation_masking=strategy.masking,
        keep_last_observations=strategy.keep_last,
        observation_max_chars=strategy.observation_max_chars,
        condenser=condenser,
    )

    try:
        for _ in agent.run("模拟一次密集检索任务", stream=True):
            pass
        stats.finished = True
    except AgentGenerationError:
        stats.failed_step = stats.calls + 1
    stats.trimmed_steps = sum(
        1 for step in agent.memory.steps if getattr(step, "trimmed_for_context", False)
    )
    stats.compacted = getattr(agent.memory, "compaction_count", 0)
    return stats


def format_table(rows: list[tuple[str, str, RunStats]]) -> str:
    lines = [
        "| 场景 | 策略 | API 调用 | 峰值输入 | 占窗口 | 全程输入 | 超窗尝试 | 降级/压缩 | 结果 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for scenario_key, strategy_label, stats in rows:
        ratio = stats.peak_tokens / WINDOW_TOKENS
        verdict = "✅ 完成" if stats.finished else f"❌ 第 {stats.failed_step} 次调用超窗"
        rescue = f"{stats.trimmed_steps}/{stats.compacted}" if (stats.trimmed_steps or stats.compacted) else "-"
        lines.append(
            f"| {scenario_key} | {strategy_label} | {stats.calls} | "
            f"{stats.peak_tokens:,} | {ratio:.0%} | {stats.total_tokens:,} | "
            f"{len(stats.rejected) or '-'} | {rescue} | {verdict} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="上下文预算 A/B 基准")
    parser.add_argument("--stage", default="all", help="baseline / p0 / p1 / all")
    args = parser.parse_args()

    chosen = [s for s in STRATEGIES if args.stage in ("all", s.key)]
    if not chosen:
        raise SystemExit(f"未知阶段 {args.stage}，可选: {[s.key for s in STRATEGIES] + ['all']}")

    print(f"模拟窗口 {WINDOW_TOKENS:,} token；token ≈ 字符数 / {CHARS_PER_TOKEN}\n")
    rows: list[tuple[str, str, RunStats]] = []
    for scenario in SCENARIOS:
        print(f"--- {scenario.label} ---")
        for strategy in chosen:
            stats = run_scenario(scenario, strategy)
            rows.append((scenario.key, strategy.label, stats))
            verdict = "完成" if stats.finished else f"超窗(第{stats.failed_step}次调用)"
            print(
                f"  {strategy.label:<34} 调用 {stats.calls:>2} 次 | "
                f"峰值 {stats.peak_tokens:>7,} token ({stats.peak_tokens / WINDOW_TOKENS:>4.0%}) | "
                f"全程 {stats.total_tokens:>8,} | {verdict}"
            )
        print()

    print(format_table(rows))


if __name__ == "__main__":
    main()
