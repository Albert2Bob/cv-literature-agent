"""
新引擎离线验证脚本（不依赖网络 / 数据库）
=========================================

覆盖 `app/agent/` 里最容易出错、也最难在浏览器里观察到的几块：

  1. 记忆渲染（Step → messages，伪角色降维、连续同角色合并）
  2. 工具协议（Tool 子类、@tool 装饰器、参数校验、三种投影）
  3. 受限执行器（print 捕获、变量跨步、final_answer、危险写法拦截、超时）
  4. ToolCallingAgent（原生 tool_calls / 文本 JSON 兜底 / 纯文本答案兜底）
  5. CodeAgent（Thought+代码解析、执行、final_answer 终止）
  6. LangChain 工具桥（LangChain → Tool → LangChain 往返）
  7. 计划（首次 / 更新 / 回调 / 计划模板按动作语言区分）
  8. 子 Agent 委派（事件透传、报告回灌、预算、名称与深度校验、失败降级）

用法：
    python tests/verify_engine.py            # 纯离线
    python tests/verify_engine.py --live     # 额外跑一次真实 DeepSeek 调用（需要 .env 里的 Key）
"""
import os
import sys
import time

# 允许从 backend/ 目录直接运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agent.agents import CodeAgent, ToolCallingAgent  # noqa: E402
from app.agent.errors import InterpreterError  # noqa: E402
from app.agent.executor import LocalPythonExecutor  # noqa: E402
from app.agent.managed import DelegationLimits  # noqa: E402
from app.agent.memory import ActionStep, AgentMemory, PlanningStep, TaskStep  # noqa: E402
from app.agent.models import ScriptedModel  # noqa: E402
from app.agent.tools import Tool, tool, validate_tool_arguments  # noqa: E402
from app.agent.types import (  # noqa: E402
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    ModelOutput,
    SubAgentEvent,
    TokenUsage,
    ToolCall,
)

PASS, FAIL = [], []


def check(name, fn):
    """执行一个检查函数，记录结果。"""
    try:
        detail = fn() or ""
        PASS.append(name)
        print(f"  [OK]   {name}" + (f" —— {detail}" if detail else ""))
    except Exception as exc:  # noqa: BLE001
        FAIL.append((name, exc))
        print(f"  [FAIL] {name} -> {type(exc).__name__}: {exc}")


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


# ==============================================================
#  测试用工具
# ==============================================================

class AddTool(Tool):
    name = "add"
    description = "把两个数字相加。"
    inputs = {
        "a": {"type": "number", "description": "第一个加数"},
        "b": {"type": "number", "description": "第二个加数"},
    }
    output_type = "number"

    def forward(self, a, b):
        return a + b


@tool
def word_count(text: str) -> int:
    """统计文本的字符数。

    Args:
        text: 待统计的文本
    """
    return len(text)


# ==============================================================
#  1. 记忆
# ==============================================================

def test_memory():
    memory = AgentMemory("你是科研助理")
    memory.add(TaskStep(task="算一下 3+4"))
    step = ActionStep(step_number=1, model_output="Thought: 用 add 工具")
    step.tool_calls = [ToolCall(name="add", arguments={"a": 3, "b": 4}, id="call_1")]
    step.observations = "7"
    memory.add(step)

    messages = memory.to_messages()
    roles = [m.role.value for m in messages]
    expect(roles == ["system", "user", "assistant", "tool-call", "tool-response"], f"角色顺序异常: {roles}")
    expect("New task" in messages[1].to_text(), "任务文本缺少 New task 前缀")
    expect("Observation" in messages[-1].to_text(), "观测缺少 Observation 前缀")

    dict_step = step.dict()
    expect(dict_step["tool_calls"][0]["function"]["name"] == "add", "ActionStep.dict() 缺工具调用")
    return f"{len(messages)} 条消息"


# ==============================================================
#  2. 工具协议
# ==============================================================

def test_tools():
    add = AddTool()
    expect(add(3, 4) == 7, "Tool.__call__ 失败")
    expect(add({"a": 1, "b": 2}) == 3, "整包 dict 传参失败")
    expect(add.to_code_prompt().startswith("def add(a: number, b: number) -> number"), "代码投影异常")
    expect(add.to_openai_schema()["function"]["parameters"]["required"] == ["a", "b"], "JSON Schema 异常")

    wc = word_count
    expect(wc("abc") == 3, "@tool 装饰器生成的工具调用失败")
    expect(wc.inputs["text"]["type"] == "string", "@tool 参数类型推导异常")
    expect("统计文本" in wc.description, "@tool 描述提取异常")

    validate_tool_arguments(add, {"a": 1, "b": 2})
    for bad, exc_type in (({"a": 1}, ValueError), ({"a": 1, "b": 2, "c": 3}, ValueError), ({"a": "x", "b": 2}, TypeError)):
        try:
            validate_tool_arguments(add, bad)
        except exc_type:
            continue
        raise AssertionError(f"参数校验未拦截: {bad}")
    return f"{add.name}/{wc.name}"


# ==============================================================
#  3. 受限执行器
# ==============================================================

def test_executor():
    ex = LocalPythonExecutor()
    out = ex("a = 3\nb = 4\nprint('积：', a * b)\na * b")
    expect(out.output == 12, f"返回值异常: {out.output}")
    expect("积： 12" in out.logs, f"print 未捕获: {out.logs!r}")
    expect(not out.is_final_answer, "不应是最终答案")

    # 变量跨步保留
    expect(ex("a + b").output == 7, "变量未跨步保留")

    # import 白名单内
    expect(ex("import math\nround(math.sqrt(16))").output == 4, "白名单 import 失败")

    # final_answer 立即终止（后面的代码不执行）
    out = ex("final_answer({'total': 42})\nraise RuntimeError('不应执行到这里')")
    expect(out.is_final_answer, "final_answer 未触发终止")
    expect(out.output == {"total": 42}, f"最终答案异常: {out.output}")

    # 危险写法
    dangerous = [
        ("import os", "危险模块"),
        ("import subprocess", "危险模块"),
        ("().__class__", "dunder 属性"),
        ('getattr((), "__class__")', "getattr 绕过"),
        ("open('/etc/passwd')", "open"),
        ("eval('1+1')", "eval"),
        ("exec('x=1')", "exec"),
        ("__builtins__", "dunder 变量"),
    ]
    for code, label in dangerous:
        try:
            ex(code)
        except InterpreterError:
            continue
        raise AssertionError(f"危险写法未被拦截（{label}）: {code}")

    # 运行时错误转成可读报错
    try:
        ex("1 / 0")
    except InterpreterError as exc:
        expect("ZeroDivisionError" in str(exc), f"运行时错误信息不完整: {exc}")
    else:
        raise AssertionError("运行时错误未被包装")

    # 超时（用 sleep 而不是死循环，避免残留线程烧 CPU）
    slow = LocalPythonExecutor(timeout_seconds=1)
    try:
        slow("import time\ntime.sleep(3)")
    except InterpreterError as exc:
        expect("超时" in str(exc) or "秒" in str(exc), f"超时信息异常: {exc}")
    else:
        raise AssertionError("超时未被拦截")

    return "print/state/final_answer/拦截/超时 全部通过"


# ==============================================================
#  4. ToolCallingAgent
# ==============================================================

def _tool_call(name, arguments, call_id="call_1"):
    return ChatMessageToolCall(
        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
        id=call_id,
        type="function",
    )


def test_tool_calling_native():
    """原生 tool_calls：add(3,4) → final_answer(7)"""
    first = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[_tool_call("add", {"a": 3, "b": 4})],
        token_usage=TokenUsage(10, 5),
    )
    second = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[_tool_call("final_answer", {"answer": "7"}, "call_2")],
        token_usage=TokenUsage(12, 5),
    )
    model = ScriptedModel([first, second])
    agent = ToolCallingAgent(tools=[AddTool()], model=model, max_steps=3, instructions="测试")
    result = agent.run("3 + 4 等于多少？", stream=False)

    expect(result == "7", f"最终答案异常: {result!r}")
    expect(len(agent.memory.steps) == 3, f"步数异常: {len(agent.memory.steps)}")
    actions = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    expect(actions[0].observations == "7", f"第一步观测异常: {actions[0].observations!r}")
    expect(actions[1].is_final_answer, "第二步未标记为最终答案")
    # 记忆里应该能看到 Observation 回灌
    messages = agent.write_memory_to_messages()
    expect(any("Observation" in m.to_text() for m in messages), "观测未写回记忆")
    return f"步数={len(agent.memory.steps)} 答案={result}"


def test_tool_calling_text_json():
    """模型不走原生 function calling，而是把调用写成 JSON 文本。"""
    model = ScriptedModel([
        'Thought: 需要用 add。\nAction:\n{"name": "add", "arguments": {"a": 5, "b": 6}}',
        'Thought: 算好了。\nAction:\n{"name": "final_answer", "arguments": {"answer": "11"}}',
    ])
    agent = ToolCallingAgent(tools=[AddTool()], model=model, max_steps=3, instructions="测试")
    result = agent.run("5+6", stream=False)
    expect(result == "11", f"文本 JSON 兜底失败: {result!r}")
    return "JSON 文本兜底 OK"


def test_tool_calling_text_answer():
    """模型直接给文本答案（不调 final_answer）→ 按最终答案处理。"""
    model = ScriptedModel(["这是一段直接回答，没有工具调用。"])
    agent = ToolCallingAgent(tools=[AddTool()], model=model, max_steps=2, instructions="测试")
    result = agent.run("你好", stream=False)
    expect("直接回答" in str(result), f"文本答案兜底失败: {result!r}")
    return "纯文本兜底 OK"


def test_tool_error_recovery():
    """工具参数错误 → 写回记忆继续，而不是整轮失败。"""
    bad = ChatMessage(role=MessageRole.ASSISTANT, content="",
                      tool_calls=[_tool_call("add", {"a": 1})])   # 少参数
    good = ChatMessage(role=MessageRole.ASSISTANT, content="",
                       tool_calls=[_tool_call("final_answer", {"answer": "已修正"})])
    agent = ToolCallingAgent(tools=[AddTool()], model=ScriptedModel([bad, good]),
                             max_steps=3, instructions="测试")
    result = agent.run("3+4", stream=False)
    expect(result == "已修正", f"错误恢复失败: {result!r}")
    first = [s for s in agent.memory.steps if isinstance(s, ActionStep)][0]
    expect(first.error is not None, "第一大步未记录错误")
    return "错误写回 + 重试 OK"


# ==============================================================
#  5. CodeAgent
# ==============================================================

def test_code_agent():
    model = ScriptedModel([
        'Thought: 先算一下。\n```python\nresult = add(3, 4)\nprint("和 =", result)\n```',
        'Thought: 结果已经算出来了。\n```python\nfinal_answer(result * 2)\n```',
    ])
    agent = CodeAgent(tools=[AddTool()], model=model, max_steps=3, instructions="测试")
    result = agent.run("3+4 再乘以 2", stream=False)

    expect(result == 14, f"代码动作结果异常: {result!r}")
    actions = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    expect(actions[0].code_action.startswith("result = add(3, 4)"), "代码解析异常")
    expect("和 = 7" in (actions[0].observations or ""), f"observation 缺 print: {actions[0].observations!r}")
    expect(actions[1].is_final_answer, "第二步未标记最终答案")
    return f"答案={result}"


def test_code_agent_parse_error():
    """模型没写代码块 → 解析错误写回记忆，下一步改对。"""
    model = ScriptedModel([
        "Thought: 我直接说答案吧。答案是 7。",
        'Thought: 抱歉，我按格式重写。\n```python\nfinal_answer(7)\n```',
    ])
    agent = CodeAgent(tools=[AddTool()], model=model, max_steps=3, instructions="测试")
    result = agent.run("3+4", stream=False)
    expect(result == 7, f"解析失败后的恢复异常: {result!r}")
    first = [s for s in agent.memory.steps if isinstance(s, ActionStep)][0]
    expect(first.error is not None, "第一步未记录解析错误")
    return "解析错误写回 OK"


def test_code_events():
    """事件流顺序：THINK(代码块之前) → 代码 → 工具 → 观测 → action。"""
    model = ScriptedModel(['Thought: 开始。\n```python\nfinal_answer("done")\n```'])
    agent = CodeAgent(tools=[], model=model, max_steps=2, instructions="测试")
    events = list(agent.run("测试"))
    kinds = [type(e).__name__ for e in events]
    expect("ModelOutput" in kinds and "ToolCall" in kinds, f"事件缺失: {kinds}")
    think = next(e for e in events if type(e).__name__ == "ModelOutput")
    expect(think.text == "开始。", f"THINK 文本应去掉代码块: {think.text!r}")
    return " → ".join(kinds)


# ==============================================================
#  6. LangChain 工具桥
# ==============================================================

def test_bridge():
    from langchain_core.tools import tool as lc_tool

    from app.agent.bridge import from_langchain_tool, to_langchain_tool

    @lc_tool
    def lc_multiply(a: int, b: int) -> int:
        """两个整数相乘。

        Args:
            a: 第一个因子
            b: 第二个因子
        """
        return a * b

    projected = from_langchain_tool(lc_multiply)
    expect(projected.name == "lc_multiply", "工具名未继承")
    expect(set(projected.inputs) == {"a", "b"}, f"参数未继承: {projected.inputs}")
    expect(projected(a=6, b=7) == "42", f"调用结果异常: {projected(a=6, b=7)!r}")
    schema = projected.to_openai_schema()["function"]["parameters"]
    expect(schema["properties"]["a"]["type"] == "integer", f"类型映射异常: {schema}")

    # 反向：本项目 Tool → LangChain 工具
    back = to_langchain_tool(AddTool())
    expect(back.invoke({"a": 2, "b": 3}) == 5, "反向投影调用失败")
    return "LangChain→Tool→LangChain 往返 OK"


# ==============================================================
#  7. 提示词渲染与 OpenAI 请求体
# ==============================================================

def test_prompt_rendering():
    """两份 system prompt 都要能渲染成功（Jinja 变量拼错只会在运行时暴露）。"""
    from app.agent.prompts import RESEARCH_INSTRUCTIONS

    tools = [AddTool(), word_count]
    tool_agent = ToolCallingAgent(
        tools=tools, model=ScriptedModel(["x"]), instructions=RESEARCH_INSTRUCTIONS
    )
    tool_prompt = tool_agent.system_prompt
    expect("add" in tool_prompt and "word_count" in tool_prompt, "工具清单未渲染")
    expect("final_answer" in tool_prompt, "final_answer 未出现在提示词")
    expect("统计文本" in tool_prompt, "技能/领域指令未渲染")
    expect("{{" not in tool_prompt, "模板变量未完全替换")

    code_agent = CodeAgent(
        tools=tools, model=ScriptedModel(["x"]), instructions=RESEARCH_INSTRUCTIONS
    )
    code_prompt = code_agent.system_prompt
    expect("```python" in code_prompt, "代码围栏未渲染")
    expect("def add(a: number, b: number) -> number" in code_prompt, "工具函数签名未渲染")
    expect("math" in code_prompt, "允许导入的模块未渲染")
    expect("{{" not in code_prompt, "模板变量未完全替换")
    return f"tool_calling {len(tool_prompt)} 字 / code {len(code_prompt)} 字"


def test_openai_request_payload():
    """用假 client 检查真正发出去的请求体（角色降维 / tools / stop / 解析）。"""
    from types import SimpleNamespace

    from app.agent.models import OpenAIServerModel

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content="我来算一下。",
                    tool_calls=[SimpleNamespace(
                        id="call_x",
                        type="function",
                        function=SimpleNamespace(name="add", arguments='{"a": 1, "b": 2}'),
                    )],
                ),
            )],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    model = OpenAIServerModel(
        model_id="deepseek-chat", temperature=0.2, max_tokens=512, client=client
    )

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="你是科研助理"),
        ChatMessage(role=MessageRole.USER, content="算 1+2"),
        ChatMessage(role=MessageRole.TOOL_CALL, content="Calling tools: []"),
        ChatMessage(role=MessageRole.TOOL_RESPONSE, content="Observation:\n3"),
    ]
    result = model.generate(messages, stop_sequences=["Observation:"], tools_to_call_from=[AddTool()])

    expect(captured["model"] == "deepseek-chat", "model 未传入")
    expect(captured["temperature"] == 0.2, "temperature 未传入")
    # tool-call → assistant，tool-response → user（伪角色降维）
    expect([m["role"] for m in captured["messages"]] == ["system", "user", "assistant", "user"],
           f"角色降维异常: {[m['role'] for m in captured['messages']]}")
    expect("Observation" in captured["messages"][-1]["content"], "观测文本未降维成 user 消息")
    expect(captured["tools"][0]["function"]["name"] == "add", "tools schema 未传入")
    expect(captured["tool_choice"] == "auto", "tool_choice 异常")
    expect(captured["stop"] == ["Observation:"], "stop 未传入")

    expect(result.content == "我来算一下。", "内容解析异常")
    expect(result.tool_calls[0].function.name == "add", "tool_calls 未解析")
    expect(result.token_usage.input_tokens == 100, "token 用量未解析")
    return "请求体与响应解析 OK"


def test_engine_routes():
    """引擎目录接口与参数校验（不碰模型，纯路由层）。"""
    from flask import Flask

    from app.routes.engine import engine_bp

    app = Flask(__name__)
    app.register_blueprint(engine_bp)
    app.testing = True
    client = app.test_client()

    resp = client.get("/api/ai/engines")
    expect(resp.status_code == 200, f"引擎目录接口异常: {resp.status_code}")
    payload = resp.get_json()
    keys = [item["key"] for item in payload["data"]]
    expect(keys == ["chain", "react", "tool_calling", "code"], f"引擎顺序/数量异常: {keys}")
    for item in payload["data"]:
        for field in ("name", "family", "family_label", "chat_type", "route", "tagline", "use_cases"):
            expect(field in item, f"引擎 {item['key']} 缺字段 {field}")

    expect(client.get("/api/ai/engine/chat").status_code == 400, "缺 message 未返回 400")
    expect(client.get("/api/ai/engine/chat?engine=nope&message=hi").status_code == 400, "未知引擎未返回 400")

    # code 引擎被配置关闭时：接口 403 + 目录里标记不可用
    from app.config import Config

    original = Config.AGENT_CODE_EXEC
    try:
        Config.AGENT_CODE_EXEC = False
        expect(client.get("/api/ai/engine/chat?engine=code&message=hi").status_code == 403,
               "关闭代码执行后 code 引擎未返回 403")
        catalog = client.get("/api/ai/engines").get_json()
        code_entry = next(item for item in catalog["data"] if item["key"] == "code")
        expect(code_entry["available"] is False, "目录未标记 code 引擎不可用")
        expect(bool(code_entry.get("unavailable_reason")), "缺少不可用原因说明")
    finally:
        Config.AGENT_CODE_EXEC = original

    return f"{len(keys)} 条引擎 / 参数校验 / 代码执行开关 OK"


def test_sse_pipeline():
    """
    端到端：Flask 路由 → runtime → SSE 编码 → 客户端解析。

    这里把模型换成 ScriptedModel，所以能离线验证「事件协议」这件事本身：
    前端拿到的 [THINK]/[CODE]/[STEP]/[FINAL]/[DONE] 是否按预期出现。
    """
    import app.agent.runtime as runtime
    from flask import Flask

    from app.routes.engine import engine_bp

    class FakeChain:
        """模拟 LCEL 链：只要实现 .stream({...}) 即可。"""

        def stream(self, _inputs):
            for chunk in ("你好，", "我是", "Chain 引擎。"):
                yield chunk

    class FakeAddTool(AddTool):
        pass

    original_build = runtime.build_engine

    def fake_build_engine(engine_key, context=""):
        if engine_key == "chain":
            return FakeChain()
        if engine_key == "tool_calling":
            first = ChatMessage(
                role=MessageRole.ASSISTANT, content="Thought: 用 add 算一下。",
                tool_calls=[_tool_call("add", {"a": 3, "b": 4})],
            )
            second = ChatMessage(
                role=MessageRole.ASSISTANT, content="Thought: 算完了。",
                tool_calls=[_tool_call("final_answer", {"answer": "7"}, "call_2")],
            )
            return ToolCallingAgent(tools=[FakeAddTool()], model=ScriptedModel([first, second]),
                                    max_steps=3, instructions="测试")
        if engine_key == "code":
            model = ScriptedModel([
                'Thought: 写段代码算。\n```python\nprint("开始")\nresult = add(3, 4)\n```',
                'Thought: 提交结果。\n```python\nfinal_answer(result)\n```',
            ])
            return CodeAgent(tools=[FakeAddTool()], model=model, max_steps=3, instructions="测试")
        raise AssertionError(f"未预期的引擎: {engine_key}")

    runtime.build_engine = fake_build_engine
    try:
        app = Flask(__name__)
        app.register_blueprint(engine_bp)
        app.testing = True
        client = app.test_client()

        def read_events(query):
            response = client.get(f"/api/ai/engine/chat?{query}", buffered=False)
            expect(response.status_code == 200, f"HTTP {response.status_code}")
            raw = b"".join(response.response).decode("utf-8")
            events = []
            for block in raw.split("\n\n"):
                lines = [line[5:].lstrip(" ") for line in block.splitlines() if line.startswith("data:")]
                if lines:
                    events.append("\n".join(lines))
            # [THINKING] 是 sse_response 的首帧心跳，前端会忽略，这里同样跳过
            return [e for e in events if e != "[THINKING]"]

        # ---- chain：只有 META + TOKEN + DONE ----
        events = read_events("engine=chain&message=hi")
        expect(events[0].startswith("[META]"), f"chain 首事件应为 META: {events[:2]}")
        expect(any(e.startswith("[TOKEN]") for e in events), "chain 未产出 TOKEN")
        expect(events[-1] == "[DONE]", f"chain 未以 DONE 结束: {events[-1]!r}")
        joined = "".join(e[len("[TOKEN]"):] for e in events if e.startswith("[TOKEN]"))
        expect("Chain 引擎" in joined, f"chain 文本拼接异常: {joined!r}")

        # ---- tool_calling：META → THINK → STEP → FINAL → DONE ----
        events = read_events("engine=tool_calling&message=3%2B4")
        kinds = [e.split("]")[0] + "]" for e in events]
        expect(kinds[0] == "[META]", f"首事件应为 META: {kinds[:3]}")
        expect("[THINK]" in kinds, f"缺 THINK: {kinds}")
        expect("[STEP]" in kinds, f"缺 STEP: {kinds}")
        expect("[FINAL]" in kinds, f"缺 FINAL: {kinds}")
        expect(events[-1] == "[DONE]", "未以 DONE 结束")
        step = next(e for e in events if e.startswith("[STEP]"))
        expect("工具: add" in step and "结果: 7" in step, f"STEP 载荷异常: {step!r}")
        final = next(e for e in events if e.startswith("[FINAL]"))
        expect(final.endswith("7"), f"FINAL 载荷异常: {final!r}")

        # ---- code：META → THINK → CODE → STEP? → FINAL → DONE ----
        events = read_events("engine=code&message=3%2B4")
        kinds = [e.split("]")[0] + "]" for e in events]
        expect("[CODE]" in kinds, f"code 引擎缺 CODE 事件: {kinds}")
        expect("[THINK]" in kinds, "code 引擎缺 THINK 事件")
        code_event = next(e for e in events if e.startswith("[CODE]"))
        expect("add(3, 4)" in code_event, f"CODE 载荷异常: {code_event!r}")
        expect(any(e.startswith("[FINAL]") and e.rstrip().endswith("7") for e in events),
               f"code 引擎最终答案异常: {[e for e in events if e.startswith('[FINAL]')]}")
        return "chain / tool_calling / code 三条路径的 SSE 事件均符合协议"
    finally:
        runtime.build_engine = original_build


def test_text_tool_call_parsing():
    """
    文本形态的工具调用解析：模型不走原生 function calling 时的兜底。

    真实模型会吐四种写法，任意一种解析失败都会退化成「把调用文本当答案」。
    """
    from app.agent.utils import parse_tool_call_blobs

    # 1) 标准 JSON
    calls = parse_tool_call_blobs('前面的思考\n{"name": "add", "arguments": {"a": 1, "b": 2}}')
    expect(calls == [{"name": "add", "arguments": {"a": 1, "b": 2}}], f"标准 JSON 解析异常: {calls}")

    # 2) 带 function 包装 + arguments 是字符串
    calls = parse_tool_call_blobs(
        '{"function": {"name": "add", "arguments": "{\\"a\\": 3, \\"b\\": 4}"}}'
    )
    expect(calls[0]["name"] == "add", f"function 包装解析异常: {calls}")

    # 3) Python repr（单引号）——DeepSeek 模仿历史记录时最常见的形态
    calls = parse_tool_call_blobs("Tool calls:\n[{'name': 'calc', 'arguments': {'expr': '1+1'}}]")
    expect(calls == [{"name": "calc", "arguments": {"expr": "1+1"}}], f"Python repr 解析异常: {calls}")

    # 4) 一次多个调用
    calls = parse_tool_call_blobs(
        "[{'name': 'a', 'arguments': {}}, {'name': 'b', 'arguments': {'x': 1}}]"
    )
    expect(len(calls) == 2 and calls[1]["name"] == "b", f"多调用解析异常: {calls}")

    # 5) 复读记忆里的「每行一个调用」格式
    calls = parse_tool_call_blobs('Tool calls:\n- calc({"expr": "1+1"})\n- calc({"expr": "2+2"})')
    expect(len(calls) == 2 and calls[0]["name"] == "calc", f"bullet 格式解析异常: {calls}")
    expect(calls[0]["arguments"] == {"expr": "1+1"}, f"bullet 参数解析异常: {calls[0]}")

    # 5.1) 复读时重复出现的同一调用要去重
    calls = parse_tool_call_blobs('- calc({"expr": "1+1"})\n- calc({"expr": "1+1"})')
    expect(len(calls) == 1, f"重复调用未去重: {calls}")

    # 5.2) 整段抄历史（>4 条）要拒绝，不能真去执行 20 次
    too_many = "Tool calls:\n" + "\n".join(f'- calc({{"expr": "{i}+1"}})' for i in range(6))
    try:
        parse_tool_call_blobs(too_many)
    except ValueError as exc:
        expect("复读" in str(exc), f"超限报错信息异常: {exc}")
    else:
        raise AssertionError("整段复读未被拒绝")

    # 6) 完全没有调用时要报错，而不是返回空
    try:
        parse_tool_call_blobs("我觉得答案是 42。")
    except ValueError:
        pass
    else:
        raise AssertionError("无工具调用时未报错")

    # 7) 解析结果要能接到 Model.parse_tool_calls 上
    from app.agent.models import ScriptedModel

    model = ScriptedModel(["x"])
    message = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="[{'name': 'add', 'arguments': {'a': 7, 'b': 8}}]",
    )
    parsed = model.parse_tool_calls(message)
    expect(parsed.tool_calls[0].function.arguments == {"a": 7, "b": 8}, "parse_tool_calls 未解析参数")
    return "5 种文本形态 + 无调用报错"


def test_bridge_single_string_tool():
    """MCP 类「单字符串输入」工具：三种传参方式都要能落到位置参数上。"""
    from langchain_core.tools import StructuredTool

    from app.agent.bridge import from_langchain_tool
    from app.llm.mcp_tools import McpStringInput

    received: list[str] = []

    def _call(action_input: str) -> str:
        received.append(action_input)
        return f"ok:{action_input}"

    lc_tool = StructuredTool(
        name="fake_search",
        description="假检索工具",
        args_schema=McpStringInput,
        func=_call,
    )
    tool = from_langchain_tool(lc_tool)

    expect(tool(input="hello") == "ok:hello", "按 schema 传 input 失败")
    expect(tool(query="world") == "ok:world", "按语义传 query 失败")
    expect(tool({"query": "bag"}) == 'ok:{"query": "bag"}', "整包 dict 传参失败")
    expect(received[:2] == ["hello", "world"], f"底层收到的参数异常: {received}")
    expect("bag" in received[2] and received[2].startswith("{"), f"dict 未序列化为 JSON: {received[2]!r}")
    return "input / query / dict 三种写法 OK"


# ==============================================================
#  8. 计划（planning）
# ==============================================================

def _assistant_call(name, arguments, call_id="call_1"):
    """把工具调用包成 ScriptedModel 认识的 assistant 消息。"""
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[_tool_call(name, arguments, call_id)],
        token_usage=TokenUsage(10, 5),
    )


def test_planning():
    """首次计划 + 更新计划 + 回调 + 按动作语言区分的计划模板。"""
    fired = []
    model = ScriptedModel([
        "1. 先用 add 算一下\n2. 再提交\n<end_plan>",
        _assistant_call("add", {"a": 1, "b": 1}),
        _assistant_call("final_answer", {"answer": "2"}, "call_2"),
    ])
    agent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=2, instructions="测试", planning_interval=1,
    )
    agent._setup_step_callbacks({PlanningStep: lambda step, **kwargs: fired.append(step)})

    events = list(agent.run("算 1+1", stream=True))
    plans = [e for e in events if isinstance(e, PlanningStep)]
    expect(len(plans) == 2, f"planning_interval=1 应产生 2 个计划，实际 {len(plans)}")
    expect("<end_plan>" not in plans[0].plan, "计划里的 <end_plan> 未清理")
    expect("任务事实与行动计划" in plans[0].plan, f"首次计划格式异常: {plans[0].plan[:50]}")
    expect("更新后的计划" in plans[1].plan, f"更新计划格式异常: {plans[1].plan[:50]}")
    # 计划步骤也必须触发 step_callbacks（此前漏了 _finalize_step）
    expect(len(fired) == 2, f"PlanningStep 回调触发 {len(fired)} 次，应为 2")

    messages = agent.write_memory_to_messages()
    expect(any("现在按这个计划开始执行" in m.to_text() for m in messages), "计划未写回记忆（缺角色翻转消息）")
    expect(agent.memory.total_token_usage() is not None, "计划步骤的 token 未计入总量")

    # ToolCallingAgent 的计划提示词应使用 function calling 投影，而不是 Python 代码围栏
    planning_prompt = plans[0].model_input_messages[0].to_text()
    expect("```python" not in planning_prompt, "ToolCallingAgent 的计划提示词仍是代码块风格")
    expect("参数:" in planning_prompt, f"计划提示词缺少工具说明: {planning_prompt[-200:]}")

    # 没有计划模板却开启 planning：应在装配期失败，而不是运行到一半 KeyError
    try:
        ToolCallingAgent(
            tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="测试",
            planning_interval=1, prompt_templates={"system_prompt": "只有系统提示词"},
        )
    except ValueError:
        pass
    else:
        raise AssertionError("缺少 planning 模板时未在装配期报错")
    return f"{len(plans)} 个计划 / 回调 {len(fired)} 次"


def test_planning_is_first_step_semantics():
    """reset=False 的第二次运行应走「更新计划」，而不是重发首轮计划。"""
    model = ScriptedModel([
        "首轮计划",
        _assistant_call("add", {"a": 1, "b": 2}),
        _assistant_call("final_answer", {"answer": "3"}, "call_2"),
        "第二轮计划",
        _assistant_call("final_answer", {"answer": "3 again"}, "call_3"),
    ])
    agent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=3, instructions="测试", planning_interval=1,
    )
    list(agent.run("第一次", stream=True))
    list(agent.run("第二次", stream=True, reset=False))
    plans = [s for s in agent.memory.steps if isinstance(s, PlanningStep)]
    expect(len(plans) >= 3, f"两次运行的计划数异常: {len(plans)}")
    expect("更新后的计划" in plans[-1].plan, "reset=False 的第二次运行仍被当成首次计划")
    return f"计划数 {len(plans)}"


# ==============================================================
#  9. 子 Agent 委派（managed agents）
# ==============================================================

def _make_child(title="检索结论：三篇论文。", name="scout", description="检索论文子 Agent", model=None):
    return ToolCallingAgent(
        tools=[AddTool()],
        model=model or ScriptedModel([title]),
        max_steps=2,
        instructions="你是检索子 Agent",
        name=name,
        description=description,
    )


def test_managed_agents():
    """父 Agent 委派 → 子 Agent 运行 → 报告回灌 + 事件透传 + 预算计数。"""
    child = _make_child()
    model = ScriptedModel([
        _assistant_call("scout", {"task": "找三篇 3DGS 论文"}),
        _assistant_call("final_answer", {"answer": "已汇总"}, "call_2"),
    ])
    parent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=3, instructions="主 Agent",
        managed_agents=[child],
        delegation_limits=DelegationLimits(max_delegations=1, max_child_steps=2, timeout_seconds=30),
    )
    expect("scout" in parent.system_prompt, "system prompt 未列出子 Agent")

    events = list(parent.run("查论文", stream=True))
    subs = [e for e in events if isinstance(e, SubAgentEvent)]
    expect(subs, "子 Agent 的事件没有透传给父层")
    expect(any(isinstance(e.event, ModelOutput) for e in subs), "子 Agent 的思考事件缺失")

    action = [s for s in parent.memory.steps if isinstance(s, ActionStep)][0]
    expect([tc.name for tc in (action.tool_calls or [])] == ["scout"], "父层未记录委派调用")
    expect("三篇论文" in (action.observations or ""), f"子 Agent 报告未回灌父记忆: {action.observations!r}")
    expect("summary_of_work" in (action.observations or ""), "父记忆缺子 Agent 工作摘要")
    expect(parent._delegation_budget.used == 1, "委派预算未计数")
    expect(child.memory.steps, "子 Agent 没有真正运行")
    expect(child.write_memory_to_messages(), "子 Agent 记忆为空")

    # 第二次委派：预算用尽 → 拒绝报告，父层继续
    return f"透传 {len(subs)} 个事件 / 报告 {len(action.observations)} 字"


def test_managed_agent_budget():
    """委派次数用尽后不再运行子 Agent，而是把「拒绝原因」写回父记忆。"""
    child_model = ScriptedModel(["子结论"])
    child = _make_child(model=child_model)
    model = ScriptedModel([
        _assistant_call("scout", {"task": "第一次"}),
        _assistant_call("scout", {"task": "第二次"}, "call_2"),
        _assistant_call("final_answer", {"answer": "ok"}, "call_3"),
    ])
    parent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=4, instructions="主",
        managed_agents=[child],
        delegation_limits=DelegationLimits(max_delegations=1, max_child_steps=2, timeout_seconds=30),
    )
    list(parent.run("连续两次委派", stream=True))
    actions = [s for s in parent.memory.steps if isinstance(s, ActionStep)]
    expect(len(child_model.calls) == 1, f"预算用尽后子 Agent 仍被调用: {len(child_model.calls)} 次")
    expect("委派被拒绝" in (actions[1].observations or ""), "缺少预算拒绝提示")
    return "第 2 次委派被拦截"


def test_managed_agent_failure():
    """子 Agent 失败要降级成报告，不能拖垮父层。"""

    class ExplodingModel(ScriptedModel):
        def generate(self, *args, **kwargs):
            raise RuntimeError("模拟模型故障")

    child = _make_child(model=ExplodingModel(["x"]))
    model = ScriptedModel([
        _assistant_call("scout", {"task": "检索"}),
        _assistant_call("final_answer", {"answer": "父层仍完成"}, "call_2"),
    ])
    parent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=3, instructions="主",
        managed_agents=[child],
        delegation_limits=DelegationLimits(max_delegations=1, max_child_steps=2, timeout_seconds=30),
    )
    events = list(parent.run("失败委派", stream=True))
    action = [s for s in parent.memory.steps if isinstance(s, ActionStep)][0]
    expect("未能完成任务" in (action.observations or ""), "子 Agent 失败未降级成报告")
    expect("模型故障" in (action.observations or ""), "失败报告未保留异常信息")
    expect(any(isinstance(e, SubAgentEvent) and isinstance(e.event, str) for e in events),
           "子 Agent 失败事件未透传")
    expect(parent.run("再来", stream=False) == "父层仍完成", "父层没有继续完成")
    return "失败降级 OK"


def test_managed_agent_bad_arguments():
    """委派参数缺 task：应作为可恢复错误写回父记忆，而不是整轮失败。"""
    child = _make_child()
    model = ScriptedModel([
        _assistant_call("scout", {"query": "3DGS"}),
        _assistant_call("final_answer", {"answer": "父层修正后完成"}, "call_2"),
    ])
    parent = ToolCallingAgent(
        tools=[AddTool()], model=model, max_steps=3, instructions="主",
        managed_agents=[child],
        delegation_limits=DelegationLimits(max_delegations=1, max_child_steps=2, timeout_seconds=30),
    )
    result = parent.run("错参委派", stream=False)
    first = [s for s in parent.memory.steps if isinstance(s, ActionStep)][0]
    expect(first.error is not None, "委派参数错误未写回记忆")
    expect("task" in str(first.error), f"错误信息缺少参数提示: {first.error}")
    expect(result == "父层修正后完成", f"参数错误后父层未继续: {result!r}")
    return "参数错误可恢复"


def test_managed_agent_validation():
    """名称唯一、深度=1、必填 description、合法标识符。"""

    def expect_error(fn, label):
        try:
            fn()
        except (ValueError, TypeError):
            return
        raise AssertionError(f"未拦截：{label}")

    # 1) 与工具重名
    expect_error(lambda: ToolCallingAgent(
        tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="主",
        managed_agents=[_make_child(name="add", description="重名")],
    ), "子 Agent 与工具重名")

    # 2) 与自身 name 重名
    expect_error(lambda: ToolCallingAgent(
        tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="主",
        name="scout", managed_agents=[_make_child(name="scout")],
    ), "子 Agent 与父 Agent 重名")

    # 3) 非法标识符
    expect_error(lambda: _make_child(name="not valid"), "子 Agent 名字不是合法标识符")

    # 4) 缺 description
    expect_error(lambda: ToolCallingAgent(
        tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="主",
        managed_agents=[_make_child(description="")],
    ), "子 Agent 缺少 description")

    # 5) 深度=2
    grand = _make_child(name="grand", description="孙子")
    middle = ToolCallingAgent(
        tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="中",
        name="middle", description="中层", managed_agents=[grand],
    )
    expect_error(lambda: ToolCallingAgent(
        tools=[AddTool()], model=ScriptedModel(["x"]), max_steps=2, instructions="主",
        managed_agents=[middle],
    ), "多层委派")
    return "5 类非法装配全部拦截"


def test_managed_agent_code_engine():
    """CodeAgent：子 Agent 注入执行器，代码里可直接调用；超时随委派预算提升。"""
    child = _make_child()
    parent = CodeAgent(
        tools=[AddTool()],
        model=ScriptedModel([
            'Thought: 委派检索。\n```python\nreport = scout(task="检索 3DGS")\nprint(report)\n```',
            'Thought: 汇总。\n```python\nfinal_answer("ok")\n```',
        ]),
        max_steps=2,
        instructions="主",
        managed_agents=[child],
        timeout_seconds=15,
    )
    expect(parent.python_executor.timeout_seconds == parent.delegation_limits.timeout_seconds,
           f"代码步超时未提升: {parent.python_executor.timeout_seconds}")
    result = parent.run("用代码委派", stream=False)
    expect(result == "ok", f"CodeAgent 委派后未完成: {result!r}")
    action = [s for s in parent.memory.steps if isinstance(s, ActionStep)][0]
    expect("三篇论文" in (action.observations or ""), "代码里调子 Agent 的报告未进 observation")
    return "代码内委派 OK"


# ==============================================================
#  10. 真实模型冒烟（--live）
# ==============================================================

def live_smoke():
    from app.config import Config

    if not Config.DEEPSEEK_API_KEY:
        print("跳过 --live：未配置 DEEPSEEK_API_KEY")
        return

    from app.agent.runtime import build_engine, stream_engine

    print("\n" + "=" * 70)
    print("Live 冒烟测试（真实 DeepSeek 调用）")
    print("=" * 70)
    for engine in ("tool_calling", "code"):
        print(f"\n--- 引擎 {engine} ---")
        started = time.perf_counter()
        events = []
        try:
            for event in stream_engine(engine, "请算一下 ResNet-50 的 2048*7*7 是多少，只要结果。"):
                events.append(event)
                print("  ", event.splitlines()[0][:150])
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {engine} -> {type(exc).__name__}: {exc}")
            FAIL.append((f"live:{engine}", exc))
            continue
        elapsed = time.perf_counter() - started
        final = [e for e in events if e.startswith("[FINAL]")]
        errors = [e for e in events if e.startswith("[ERROR]")]
        if final and not errors:
            PASS.append(f"live:{engine}")
            print(f"  [OK] {engine} 耗时 {elapsed:.1f}s")
        else:
            FAIL.append((f"live:{engine}", Exception(f"无最终答案 errors={errors[:1]}")))
            print(f"  [FAIL] {engine} 无最终答案")


# ==============================================================
#  主流程
# ==============================================================

def main():
    print("=" * 70)
    print("新引擎离线验证")
    print("=" * 70)

    print("\n[1] 记忆模型")
    check("Step 渲染与序列化", test_memory)

    print("\n[2] 工具协议")
    check("Tool / @tool / 参数校验 / 三投影", test_tools)

    print("\n[3] 受限执行器")
    check("执行器核心行为与安全拦截", test_executor)

    print("\n[4] ToolCallingAgent")
    check("原生 tool_calls", test_tool_calling_native)
    check("文本 JSON 兜底", test_tool_calling_text_json)
    check("纯文本答案兜底", test_tool_calling_text_answer)
    check("工具错误写回重试", test_tool_error_recovery)

    print("\n[5] CodeAgent")
    check("代码动作 + final_answer", test_code_agent)
    check("代码解析错误恢复", test_code_agent_parse_error)
    check("事件流顺序", test_code_events)

    print("\n[6] LangChain 工具桥")
    check("工具投影往返", test_bridge)

    print("\n[7] 提示词与请求体")
    check("两份 system prompt 渲染", test_prompt_rendering)
    check("OpenAI 请求体组装", test_openai_request_payload)

    print("\n[8] 路由层")
    check("引擎目录接口与参数校验", test_engine_routes)

    print("\n[9] 文本动作与工具桥")
    check("文本形态工具调用解析", test_text_tool_call_parsing)
    check("单字符串工具传参", test_bridge_single_string_tool)

    print("\n[10] 计划（planning）")
    check("首次 / 更新 / 回调 / 模板", test_planning)
    check("reset=False 的首次/更新判定", test_planning_is_first_step_semantics)

    print("\n[11] 子 Agent 委派（managed agents）")
    check("委派 + 事件透传 + 报告回灌", test_managed_agents)
    check("委派预算", test_managed_agent_budget)
    check("子 Agent 失败降级", test_managed_agent_failure)
    check("委派参数错误可恢复", test_managed_agent_bad_arguments)
    check("装配校验（重名 / 深度 / 必填）", test_managed_agent_validation)
    check("CodeAgent 内委派", test_managed_agent_code_engine)

    print("\n[12] SSE 端到端")
    check("三条引擎路径的事件协议", test_sse_pipeline)

    if "--live" in sys.argv:
        live_smoke()

    print("\n" + "=" * 70)
    print(f"结论：通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name, exc in FAIL:
        print(f"  - {name}: {type(exc).__name__}: {exc}")
    print("=" * 70)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
