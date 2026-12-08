"""
上下文预算验收：掩码 / 超窗降级 / 工具预算 / LLM 压缩
====================================================

与 benchmark_context_budget.py 的分工：
    benchmark  回答「快不快、省多少」（数量）
    verify     回答「对不对、边界会不会崩」（质量）

全部离线：不联网、不调真实模型、不需要数据库。
运行：python backend/tests/verify_context_budget.py
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agents import ToolCallingAgent  # noqa: E402
from app.agent.condense import HistoryCondenser  # noqa: E402
from app.agent.errors import AgentGenerationError  # noqa: E402
from app.agent.memory import ActionStep, AgentMemory, CompactStep, TaskStep  # noqa: E402
from app.agent.models import ScriptedModel  # noqa: E402
from app.agent.tools import Tool  # noqa: E402
from app.agent.types import (  # noqa: E402
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Timing,
    ToolCall,
    TokenUsage,
)

PASSED = 0
FAILED: list[str] = []


def expect(condition, message):
    global PASSED
    if condition:
        PASSED += 1
    else:
        FAILED.append(message)
        print(f"  [FAIL] {message}")


class EchoTool(Tool):
    """返回固定长度的文本；max_observation_chars 可由用例设置。"""
    name = "echo"
    description = "返回指定长度的模拟结果。"
    inputs = {"n": {"type": "integer", "description": "字符数"}}
    output_type = "string"

    def __init__(self, max_observation_chars=None):
        self.max_observation_chars = max_observation_chars
        self.is_initialized = True

    def forward(self, n: int) -> str:
        return "观" * int(n)


def make_step(number: int, obs: str | None, *, error=None, final=False) -> ActionStep:
    step = ActionStep(
        step_number=number,
        timing=Timing(end_time=0),
        observations=obs,
        error=error,
        is_final_answer=final,
        token_usage=TokenUsage(10, 5),
    )
    step.model_output = f"思考 {number}"
    step.tool_calls = [ToolCall(name="echo", arguments={"n": len(obs or "")}, id=f"c{number}")]
    return step


def build_memory(observations: list[str]) -> AgentMemory:
    memory = AgentMemory("系统提示")
    memory.add(TaskStep(task="任务"))
    for index, obs in enumerate(observations, start=1):
        memory.add(make_step(index, obs))
    return memory


# ==============================================================
#  1. 观测掩码
# ==============================================================

def test_masking_keeps_recent():
    memory = build_memory(["a" * 1000, "b" * 1000, "c" * 1000, "d" * 1000])
    text = "\n".join(m.to_text() for m in memory.to_messages(keep_last_observations=2))

    expect("c" * 100 in text and "d" * 100 in text, "最近两步的观测应完整保留")
    expect("a" * 100 not in text and "b" * 100 not in text, "较早两步的观测应被掩码")
    expect(text.count("已省略") == 2, f"应有 2 处省略占位，实际 {text.count('已省略')}")
    expect("第 1 步" in text and "echo" in text, "占位符应包含步号与工具名")
    expect("1,000 字符" in text, "占位符应给出原始长度")


def test_masking_is_render_only():
    memory = build_memory(["a" * 500, "b" * 500, "c" * 500])
    memory.to_messages(keep_last_observations=1)
    observations = [s.observations for s in memory.steps if isinstance(s, ActionStep)]
    expect(observations == ["a" * 500, "b" * 500, "c" * 500], "掩码不得修改 ActionStep 原始观测（trace 必须完整）")


def test_masking_skips_errors_and_final_answer():
    memory = AgentMemory("系统提示")
    memory.add(TaskStep(task="任务"))
    memory.add(make_step(1, "e" * 500))
    memory.add(make_step(2, "错误观测", error=AgentErrorStub()))
    memory.add(make_step(3, "最终答案", final=True))
    memory.add(make_step(4, "最近1", ))
    memory.add(make_step(5, "最近2", ))
    text = "\n".join(m.to_text() for m in memory.to_messages(keep_last_observations=2))

    expect("a" * 10 not in text, "普通旧观测应被掩码")
    expect("错误观测" in text, "带 error 的步不应被掩码（要防重复犯错）")
    expect("最终答案" in text, "最终答案步不应被掩码")


class AgentErrorStub(Exception):
    def dict(self):
        return {"type": "Stub", "message": "boom"}


def test_masking_off_is_legacy():
    memory = build_memory(["a" * 100, "b" * 100, "c" * 100])
    text = "\n".join(m.to_text() for m in memory.to_messages())
    expect("a" * 100 in text and "已省略" not in text, "不传 keep_last 时应完全等价于旧行为")


def test_masking_with_summary_mode():
    """计划更新用 summary_mode，掩码必须同样生效（否则计划 prompt 仍会爆）。"""
    memory = build_memory(["a" * 1000, "b" * 1000, "c" * 1000])
    text = "\n".join(
        m.to_text() for m in memory.to_messages(summary_mode=True, keep_last_observations=1)
    )
    expect("a" * 100 not in text, "summary_mode 下旧观测也应被掩码")
    expect("c" * 100 in text, "summary_mode 下最近一步观测应保留")


def test_keep_last_zero_masks_everything():
    memory = build_memory(["a" * 100, "b" * 100])
    text = "\n".join(m.to_text() for m in memory.to_messages(keep_last_observations=0))
    expect("a" * 100 not in text and "b" * 100 not in text, "keep_last=0 应掩码全部观测")


# ==============================================================
#  2. 工具级 / 单步预算
# ==============================================================

def test_tool_budget_and_step_budget():
    agent = ToolCallingAgent(
        tools=[EchoTool(max_observation_chars=1000)],
        model=ScriptedModel(["x"]),
        instructions="测试",
        observation_max_chars=1500,      # 步级上限
    )
    trimmed = agent._trim_tool_output("echo", "文" * 5000)
    expect(len(trimmed) <= 1000 + 80, f"工具预算未生效：{len(trimmed)}")
    expect("已截断" in trimmed, "截断应带明确提示")

    capped = agent._cap_observation("文" * 5000)
    expect(len(capped) <= 1500 + 80, f"单步预算未生效：{len(capped)}")

    # 未声明预算的工具走 Agent 默认上限
    agent.tools["plain"] = EchoTool()
    limit = agent._tool_char_limit("plain")
    expect(limit == 1500, f"未声明预算的工具应回落到 Agent 默认上限，实际 {limit}")


# ==============================================================
#  3. 超窗降级
# ==============================================================

class OverflowOnceModel(ScriptedModel):
    """第一次调用抛「上下文超限」，之后正常返回。"""

    def __init__(self, responses):
        super().__init__(responses)
        self.attempts = 0

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.attempts += 1
        if self.attempts == 1:
            raise AgentGenerationError(
                "模型调用失败: BadRequestError: This model's maximum context length is 65536 tokens."
            )
        return super().generate(
            messages, stop_sequences=stop_sequences, tools_to_call_from=tools_to_call_from
        )


def test_overflow_retry_once():
    tool_call = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="答案",
        tool_calls=[ChatMessageToolCall(
            function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": "完成"}),
            id="c1",
        )],
    )
    agent = ToolCallingAgent(
        tools=[EchoTool()],
        model=OverflowOnceModel([tool_call]),
        instructions="测试",
        observation_masking=True,
        keep_last_observations=2,
        max_steps=2,
    )
    result = agent.run("随便问问", stream=False)
    expect(result == "完成", f"降级后应正常完成，实际 {result!r}")
    expect(agent.model.attempts == 2, f"应只重试一次，实际调用 {agent.model.attempts} 次")
    trimmed = [s for s in agent.memory.steps if getattr(s, "trimmed_for_context", False)]
    expect(len(trimmed) == 1, "应记录 trimmed_for_context 标记（可观测性）")


def test_overflow_not_retried_when_masking_off():
    agent = ToolCallingAgent(
        tools=[EchoTool()],
        model=OverflowOnceModel([ChatMessage(role=MessageRole.ASSISTANT, content="x")]),
        instructions="测试",
        observation_masking=False,
        max_steps=1,
    )
    try:
        agent.run("问题", stream=False)
        expect(False, "关闭掩码时不应做降级重试")
    except AgentGenerationError:
        expect(True, "")


# ==============================================================
#  4. LLM 压缩
# ==============================================================

class SummaryModel(ScriptedModel):
    def __init__(self):
        super().__init__(["工作摘要：检索了 3 篇论文，结论是 A 方法最优。"])
        self.attempts = 0

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.attempts += 1
        return super().generate(
            messages, stop_sequences=stop_sequences, tools_to_call_from=tools_to_call_from
        )


def make_condense_agent(memory_obs: list[str], masking: bool = True):
    model = ScriptedModel(["x"])
    agent = ToolCallingAgent(
        tools=[EchoTool()],
        model=model,
        instructions="测试",
        observation_masking=masking,
        keep_last_observations=2,
        max_steps=10,
    )
    agent.memory.reset()
    agent.memory.add(TaskStep(task="任务"))
    for index, obs in enumerate(memory_obs, start=1):
        agent.memory.add(make_step(index, obs))
    agent.task = "任务"
    return agent


def test_condenser_shrinks_prompt_and_keeps_steps():
    """不开掩码时，压缩对 prompt 的收缩最直观：整段旧观测被摘要替代。"""
    observations = [f"步骤{i}内容" + "观" * 30_000 for i in range(1, 7)]
    agent = make_condense_agent(observations, masking=False)
    before = agent.memory.rendered_chars()

    condenser = HistoryCondenser(
        model=SummaryModel(), window_tokens=10_000, trigger_ratio=0.5,
        keep_last_steps=2, min_reclaim_chars=1000,
    )
    ok = condenser.maybe_condense(agent)
    after = agent.memory.rendered_chars()

    expect(ok, f"应触发压缩（跳过原因：{condenser.skipped_reason}）")
    expect(after < before / 2, f"压缩后 prompt 应显著变短：{before} → {after}")
    expect(agent.memory.compaction_count == 1, "compaction_count 应 +1")
    expect(len([s for s in agent.memory.steps if isinstance(s, ActionStep)]) == 6,
           "原始步骤必须全量保留（只影响渲染）")

    text = "\n".join(m.to_text() for m in agent.memory.to_messages())
    expect("工作摘要" in text, "渲染结果里应出现压缩摘要")
    expect("步骤1内容" not in text and "步骤4内容" not in text,
           "被压缩覆盖的步骤不应再进入 prompt")
    expect("步骤5内容" in text and "步骤6内容" in text, "最近两步必须完整保留")


def test_condenser_with_masking_replaces_skeleton():
    """
    掩码与压缩同时开启时，压缩**不再显著缩短 prompt**（掩码已经把观测换成了占位符），
    它的价值是把「第 N 步调了 X，已省略」这种骨架换成语义结论。
    这条用例固定这个语义，避免以后误以为 P2 是省 token 的手段。
    """
    observations = [f"步骤{i}内容" + "观" * 30_000 for i in range(1, 7)]
    agent = make_condense_agent(observations, masking=True)
    before = agent.memory.rendered_chars(keep_last_observations=2)

    condenser = HistoryCondenser(
        model=SummaryModel(), window_tokens=10_000, trigger_ratio=0.5,
        keep_last_steps=2, min_reclaim_chars=1000,
    )
    expect(condenser.maybe_condense(agent), "掩码开启时也应能触发压缩")
    after = agent.memory.rendered_chars(keep_last_observations=2)

    expect(after <= before * 1.05, f"压缩不应让 prompt 明显变大：{before} → {after}")
    text = "\n".join(m.to_text() for m in agent.memory.to_messages(keep_last_observations=2))
    expect("工作摘要" in text, "摘要应进入 prompt")
    expect("第 1 步 echo 的输出" not in text, "被压缩步骤的占位骨架也应消失")
    expect("步骤6内容" in text, "最近一步必须完整保留")


def test_condenser_respects_threshold():
    agent = make_condense_agent(["观" * 500] * 6)
    condenser = HistoryCondenser(
        model=SummaryModel(), window_tokens=10_000_000, trigger_ratio=0.7,
        keep_last_steps=2, min_reclaim_chars=1000,
    )
    expect(not condenser.maybe_condense(agent), "未达阈值不应压缩")
    expect("未达阈值" in condenser.skipped_reason, f"应记录跳过原因：{condenser.skipped_reason}")


class BrokenSummaryModel(ScriptedModel):
    def __init__(self):
        super().__init__(["x"])

    def generate(self, *args, **kwargs):
        raise RuntimeError("摘要模型挂了")


def test_condenser_circuit_breaker():
    agent = make_condense_agent(["观" * 30_000] * 6)
    condenser = HistoryCondenser(
        model=BrokenSummaryModel(), window_tokens=10_000, trigger_ratio=0.5,
        keep_last_steps=2, max_failures=2, min_reclaim_chars=1000,
    )
    for _ in range(5):
        condenser.maybe_condense(agent)

    expect(condenser.failures == 2, f"连续失败应停在 max_failures=2，实际 {condenser.failures}")
    expect(agent.memory.compaction_count == 0, "失败的压缩不应落下摘要")
    expect(condenser.skipped_reason == "断路器已打开", "断路器打开后应直接跳过")


def test_condenser_adds_token_usage():
    agent = make_condense_agent(["观" * 30_000] * 6)
    condenser = HistoryCondenser(
        model=SummaryModel(), window_tokens=10_000, trigger_ratio=0.5,
        keep_last_steps=2, min_reclaim_chars=1000,
    )
    condenser.maybe_condense(agent)
    total = agent.memory.total_token_usage()
    expect(total is not None and total.input_tokens > 0, "压缩调用的 token 应计入 run 总量")


def test_compact_step_rendering():
    step = CompactStep(
        summary="摘要正文",
        covered_upto_step=3,
        dropped_chars=12_345,
        timing=Timing(end_time=0),
        token_usage=TokenUsage(10, 5),
    )
    messages = step.to_messages()
    expect("第 1~3 步" in messages[0].to_text(), "压缩步骤应标明覆盖范围")
    expect(messages[1].role == MessageRole.USER, "压缩步骤后应有 user 角色翻转消息")
    expect(step.dict()["dropped_chars"] == 12_345, "CompactStep.dict() 应可序列化")


# ==============================================================
#  5. 端到端：掩码 + 降级 + 压缩同时开启
# ==============================================================

def test_end_to_end_flags():
    agent = ToolCallingAgent(
        tools=[EchoTool(max_observation_chars=1000)],
        model=ScriptedModel(["x"]),
        instructions="测试",
        observation_masking=True,
        keep_last_observations=2,
        observation_max_chars=1500,
        condenser=None,
    )
    agent.memory.reset()
    agent.memory.add(TaskStep(task="任务"))
    agent.memory.add(make_step(1, "旧观测" * 100))
    agent.memory.add(make_step(2, "次新" * 100))
    agent.memory.add(make_step(3, "最新" * 100))
    messages = agent.write_memory_to_messages()
    text = "\n".join(m.to_text() for m in messages)
    expect("旧观测" not in text, "write_memory_to_messages 应自动带上掩码策略")
    expect("最新" * 100 in text, "最新观测应完整保留")


def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            FAILED.append(f"{test.__name__}: {type(exc).__name__}: {exc}")
            print(f"  [ERROR] {test.__name__}: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 62)
    if FAILED:
        print(f"结论：通过 {PASSED} 项，失败 {len(FAILED)} 项")
        for item in FAILED:
            print("  - " + item)
        return 1
    print(f"结论：全部通过（{PASSED} 项断言，{len(tests)} 个用例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
