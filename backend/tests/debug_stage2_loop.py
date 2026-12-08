import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agents import ToolCallingAgent
from app.agent.memory import FinalAnswerStep
from app.agent.models import ScriptedModel
from app.agent.tools import Tool
from app.agent.types import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    TokenUsage,
)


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


def make_tool_call(name, arguments, call_id):
    return ChatMessageToolCall(
        function=ChatMessageToolCallFunction(
            name=name,
            arguments=arguments,
        ),
        id=call_id,
        type="function",
    )


# 第一轮：模型决定调用 add
first_response = ChatMessage(
    role=MessageRole.ASSISTANT,
    content="",
    tool_calls=[
        make_tool_call(
            "add",
            {"a": 3, "b": 4},
            "call_1",
        )
    ],
    token_usage=TokenUsage(10, 5),
)

# 第二轮：模型根据 Observation=7 提交最终答案
second_response = ChatMessage(
    role=MessageRole.ASSISTANT,
    content="",
    tool_calls=[
        make_tool_call(
            "final_answer",
            {"answer": "7"},
            "call_2",
        )
    ],
    token_usage=TokenUsage(12, 5),
)

model = ScriptedModel([
    first_response,
    second_response,
])

agent = ToolCallingAgent(
    tools=[AddTool()],
    model=model,
    max_steps=3,
    instructions="这是一个调试案例",
)

# 第一行只创建生成器，并完成 TaskStep 初始化
generator = agent.run(
    "3 + 4 等于多少？",
    stream=True,
)

print(
    "消费生成器前：",
    [type(step).__name__ for step in agent.memory.steps],
)

# 真正触发 _run_stream()
events = list(generator)

print("\n事件顺序：")
for event in events:
    print(
        type(event).__name__,
        getattr(event, "output", None),
    )

print("\nMemory：")
for step in agent.memory.steps:
    print(type(step).__name__, step.dict())

print("\n模型每轮看到的消息：")
for round_number, messages in enumerate(model.calls, start=1):
    print(f"第 {round_number} 轮：")
    for message in messages:
        print(" ", message)

final_event = next(
    event for event in events
    if isinstance(event, FinalAnswerStep)
)

print("\n最终答案：", final_event.output)