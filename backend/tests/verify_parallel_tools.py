"""
工具并发（同一轮多 tool_calls）离线验证
======================================

不依赖网络 / 数据库 / DeepSeek，只跑 `app/agent/` 的循环本身。

覆盖：
  1. 并行：一轮 3 个慢工具，墙钟 ≈ 最慢的那个（而不是三个之和）
  2. 事件顺序：ToolOutput 按**完成顺序**到达，observations 按**调用顺序**写回
  3. 串行：开关关闭时与旧行为完全一致（顺序 + 耗时）
  4. 错误：任一工具失败 → 本轮中断，已完成的结果保留在记忆里
  5. final_answer 与其它工具同轮 → 执行前直接拒绝（工具不会真的跑）
  6. 子 Agent 混在同一轮 / 只有一个调用 → 整轮退回串行
  7. parallel_safe：只要有一个工具没标记，整轮退回串行
  8. 请求上下文：copy_context 让工作线程保留链路 id；默认构造即串行

用法（在 backend/ 目录或项目根目录都可以）：
    python backend/tests/verify_parallel_tools.py
"""
import os
import sys
import threading
import time

# 允许从任意目录直接运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agent.agents import ToolCallingAgent  # noqa: E402
from app.agent.memory import ActionStep  # noqa: E402
from app.agent.models import ScriptedModel  # noqa: E402
from app.agent.tools import Tool  # noqa: E402
from app.logging_conf import get_request_id, set_request_context  # noqa: E402
from app.agent.types import (  # noqa: E402
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    ToolCall,
    ToolOutput,
    TokenUsage,
)

# 记录每次工具执行所在的线程，用来证明「真的并发了」
THREADS: list[str] = []


class _TimedTool(Tool):
    """按 delay 睡一会儿再回显 tag 的假工具。"""

    # 基类也要满足 Tool 的类属性自检（子类会覆盖 name/description/delay）
    name = "timed"
    description = "按时长睡眠的假工具基类"
    inputs = {"tag": {"type": "string", "description": "回显的标签"}}
    output_type = "string"
    delay = 0.0
    calls = 0
    # 明确声明：只读、无共享状态，允许与同轮其它工具并行
    parallel_safe = True

    def forward(self, tag):
        type(self).calls += 1
        THREADS.append(threading.current_thread().name)
        time.sleep(self.delay)
        return tag


class SlowTool(_TimedTool):
    name = "slow"
    description = "耗时 0.5 秒的假工具"
    delay = 0.5


class MidTool(_TimedTool):
    name = "mid"
    description = "耗时 0.3 秒的假工具"
    delay = 0.3


class FastTool(_TimedTool):
    name = "fast"
    description = "耗时 0.1 秒的假工具"
    delay = 0.1


class BoomTool(_TimedTool):
    name = "boom"
    description = "执行到一半就失败的假工具"
    delay = 0.25

    def forward(self, tag):
        type(self).calls += 1
        THREADS.append(threading.current_thread().name)
        time.sleep(self.delay)
        raise ValueError("boom 故意失败")


class ContextProbeTool(_TimedTool):
    """读取日志链路 id 的假工具：验证 ContextVar 被复制进了工作线程。"""

    name = "context_probe"
    description = "记录当前请求 id 的假工具"
    delay = 0.0
    seen: list[str] = []

    def forward(self, tag):
        ContextProbeTool.seen.append(get_request_id())
        return tag


class UnmarkedTool(_TimedTool):
    """故意不声明 parallel_safe 的假工具：混进同一轮时必须退回串行。"""

    name = "unmarked"
    description = "未声明可并行的假工具"
    delay = 0.2
    parallel_safe = False


def _tool_call(name, arguments, call_id):
    return ChatMessageToolCall(
        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
        id=call_id,
        type="function",
    )


def _assistant(*calls):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=list(calls),
        token_usage=TokenUsage(10, 5),
    )


def _make_agent(tools, responses, parallel, max_steps=3):
    return ToolCallingAgent(
        tools=tools,
        model=ScriptedModel(responses),
        max_steps=max_steps,
        instructions="并发验证",
        parallel_tools=parallel,
        parallel_max=3,
    )


def _run(agent):
    """跑完一轮，返回 (事件列表, 墙钟秒数, 最终答案)。"""
    started = time.perf_counter()
    events = list(agent.run("并发验证任务"))
    elapsed = time.perf_counter() - started
    return events, elapsed, agent.memory.steps[-1]


def _first_action(agent):
    return next(step for step in agent.memory.steps
                if isinstance(step, ActionStep) and step.tool_calls)


# ==============================================================
#  用例
# ==============================================================

def test_parallel_timing_and_order():
    THREADS.clear()
    calls = [
        _tool_call("slow", {"tag": "slow"}, "c1"),
        _tool_call("mid", {"tag": "mid"}, "c2"),
        _tool_call("fast", {"tag": "fast"}, "c3"),
    ]
    agent = _make_agent(
        [SlowTool(), MidTool(), FastTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "done"}, "c4"))],
        parallel=True,
    )
    events, elapsed, _ = _run(agent)

    outputs = [event.output for event in events
               if isinstance(event, ToolOutput) and event.tool_call.name != "final_answer"]
    assert outputs == ["fast", "mid", "slow"], f"事件未按完成顺序到达: {outputs}"
    assert elapsed < 0.7, f"串行要 0.9s，并行应 ≈0.5s，实测 {elapsed:.2f}s"

    action = _first_action(agent)
    assert action.observations == "slow\nmid\nfast", f"观测顺序应为调用顺序: {action.observations!r}"

    worker_threads = {name for name in THREADS if name.startswith("tool")}
    assert len(worker_threads) >= 2, f"没有看到工作线程（{THREADS}），可能根本没并发"
    return f"{elapsed * 1000:.0f}ms（串行需 900ms），线程={sorted(worker_threads)}"


def test_sequential_when_disabled():
    THREADS.clear()
    calls = [
        _tool_call("slow", {"tag": "slow"}, "c1"),
        _tool_call("mid", {"tag": "mid"}, "c2"),
        _tool_call("fast", {"tag": "fast"}, "c3"),
    ]
    agent = _make_agent(
        [SlowTool(), MidTool(), FastTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "done"}, "c4"))],
        parallel=False,
    )
    events, elapsed, _ = _run(agent)

    outputs = [event.output for event in events
               if isinstance(event, ToolOutput) and event.tool_call.name != "final_answer"]
    assert outputs == ["slow", "mid", "fast"], f"串行顺序异常: {outputs}"
    assert elapsed >= 0.85, f"串行应 ≈0.9s，实测 {elapsed:.2f}s"
    assert _first_action(agent).observations == "slow\nmid\nfast"
    return f"{elapsed * 1000:.0f}ms，顺序=调用顺序"


def test_error_aborts_but_keeps_finished():
    THREADS.clear()
    calls = [
        _tool_call("slow", {"tag": "slow"}, "c1"),
        _tool_call("boom", {"tag": "boom"}, "c2"),
        _tool_call("fast", {"tag": "fast"}, "c3"),
    ]
    agent = _make_agent(
        [SlowTool(), BoomTool(), FastTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "收尾"}, "c4"))],
        parallel=True,
    )
    _run(agent)

    action = _first_action(agent)
    assert action.error is not None, "工具失败没有写回 ActionStep.error"
    assert "boom" in str(action.error), f"错误信息异常: {action.error}"
    # fast（0.1s）先完成并写入记忆；slow（0.5s）在出错后不再采用
    assert action.observations == "fast", f"已完成结果未保留: {action.observations!r}"
    return f"错误={type(action.error).__name__}，保留观测={action.observations!r}"


def test_final_answer_rejected_before_execution():
    calls = [
        _tool_call("slow", {"tag": "should-not-run"}, "c1"),
        _tool_call("final_answer", {"answer": "提前结束"}, "c2"),
    ]
    agent = _make_agent(
        [SlowTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "收尾"}, "c3"))],
        parallel=True,
    )
    before = SlowTool.calls
    _run(agent)

    action = _first_action(agent)
    assert action.error is not None, "final_answer 混用没有被拒绝"
    assert "final_answer" in str(action.error), f"错误信息异常: {action.error}"
    assert SlowTool.calls == before, "拒绝应该发生在执行之前，但 slow 工具还是跑了"
    return "执行前即拒绝，工具未被执行"


def test_managed_agent_falls_back_to_sequential():
    agent = _make_agent([FastTool()], ["占位"], parallel=True)
    agent.managed_agent_tools = {"scout": object()}  # 只用于判定，不参与执行

    mixed = [
        ToolCall(name="fast", arguments={"tag": "a"}, id="1"),
        ToolCall(name="scout", arguments={}, id="2"),
    ]
    single = [ToolCall(name="fast", arguments={"tag": "a"}, id="1")]
    assert agent._should_parallelize(mixed) is False, "混入子 Agent 时不应并行"
    assert agent._should_parallelize(single) is False, "单个工具不应起线程池"
    return "子 Agent / 单调用都会退回串行"


def test_unmarked_tool_forces_sequential():
    """同一轮里只要有一个工具没声明 parallel_safe，整轮退回串行。"""
    calls = [
        _tool_call("slow", {"tag": "slow"}, "c1"),
        _tool_call("unmarked", {"tag": "unmarked"}, "c2"),
    ]
    agent = _make_agent(
        [SlowTool(), UnmarkedTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "ok"}, "c3"))],
        parallel=True,
    )
    events, elapsed, _ = _run(agent)

    outputs = [event.output for event in events
               if isinstance(event, ToolOutput) and event.tool_call.name != "final_answer"]
    assert outputs == ["slow", "unmarked"], f"未标记工具应保持调用顺序: {outputs}"
    assert elapsed >= 0.65, f"未标记工具应退回串行（0.7s），实测 {elapsed:.2f}s"
    return f"{elapsed * 1000:.0f}ms，未标记工具已退回串行"


def test_parallel_preserves_log_context():
    """并行工具应继承请求上下文（copy_context），否则日志会丢掉链路 id。"""
    ContextProbeTool.seen.clear()
    set_request_context("rid-parallel-test")
    calls = [
        _tool_call("context_probe", {"tag": "a"}, "c1"),
        _tool_call("context_probe", {"tag": "b"}, "c2"),
    ]
    agent = _make_agent(
        [ContextProbeTool()],
        [_assistant(*calls), _assistant(_tool_call("final_answer", {"answer": "ok"}, "c3"))],
        parallel=True,
    )
    _run(agent)

    assert ContextProbeTool.seen, "工具没有执行"
    assert all(rid == "rid-parallel-test" for rid in ContextProbeTool.seen), \
        f"工作线程丢失请求上下文: {ContextProbeTool.seen}"
    return f"请求 id 已带到 {len(ContextProbeTool.seen)} 个工作线程"


def test_default_is_serial():
    """不传 parallel_tools 时必须是串行（兼容既有调用方）。"""
    agent = ToolCallingAgent(
        tools=[FastTool()],
        model=ScriptedModel(["占位"]),
        instructions="并发验证",
    )
    assert agent.parallel_tools is False
    return "默认关闭"


# ==============================================================
#  入口
# ==============================================================

CASES = [
    ("并行：墙钟 ≈ 最慢工具，事件按完成顺序", test_parallel_timing_and_order),
    ("串行：关闭开关后与旧行为一致", test_sequential_when_disabled),
    ("错误：中断本轮、保留已完成观测", test_error_aborts_but_keeps_finished),
    ("final_answer：与其它工具同轮时执行前拒绝", test_final_answer_rejected_before_execution),
    ("子 Agent / 单调用：退回串行", test_managed_agent_falls_back_to_sequential),
    ("parallel_safe：未标记工具整轮退回串行", test_unmarked_tool_forces_sequential),
    ("请求上下文：并行线程保留链路 id", test_parallel_preserves_log_context),
    ("默认值：不传参数即串行", test_default_is_serial),
]


def main():
    passed, failed = 0, 0
    for name, fn in CASES:
        try:
            detail = fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"[OK]   {name}" + (f" —— {detail}" if detail else ""))
    print(f"\n通过 {passed} / {passed + failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
