import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.agent.memory import AgentMemory, TaskStep, ActionStep
from app.agent.models import get_clean_message_list
from app.agent.types import ToolCall, TokenUsage


# 1. 创建记忆
memory = AgentMemory("你是科研助理")

# 2. 保存用户任务
task_step = TaskStep(task="算一下 3+4")
memory.add(task_step)

# 3. 模拟模型完成了一轮思考和工具调用
action_step = ActionStep(
    step_number=1,
    model_output="Thought: 用 add 工具",
    token_usage=TokenUsage(input_tokens=20, output_tokens=8),
)

action_step.tool_calls = [
    ToolCall(
        name="add",
        arguments={"a": 3, "b": 4},
        id="call_1",
    )
]

action_step.observations = "7"
memory.add(action_step)

# 4. Step → Agent 内部消息
internal_messages = memory.to_messages()

print("\n=== Agent 内部消息 ===")
for index, message in enumerate(internal_messages, start=1):
    print(index, message.role.value, repr(message.to_text()))

# 5. 内部消息 → 模型接口消息
provider_messages = get_clean_message_list(internal_messages)

print("\n=== 发送给模型的消息 ===")
for index, message in enumerate(provider_messages, start=1):
    print(index, message)

# 6. 序列化
snapshot = action_step.dict()

print("\n=== ActionStep 快照 ===")
print(snapshot)

# 7. summary_mode
summary_messages = memory.to_messages(summary_mode=True)

print("\n=== summary_mode ===")
for index, message in enumerate(summary_messages, start=1):
    print(index, message.role.value, repr(message.to_text()))

# 8. reset
memory.reset()

print("\n=== reset 后 ===")
print("system_prompt =", memory.system_prompt.system_prompt)
print("steps =", memory.steps)