"""
统一工具协议（Tool）
===================

照抄 `smolagents/tools.py` 的核心部分：`Tool` 基类 + `@tool` 装饰器 +
`validate_tool_arguments` + `ToolCollection`，并把「工具自检」里依赖
`smolagents` 内部类型推导的那一段换成了本项目自己写的轻量 schema 提取。

### 为什么这套协议值得抄

一个工具只声明一次（`name / description / inputs / output_type / forward`），
然后被投影成三种消费形式：

| 消费者 | 需要什么 | Tool 提供的方法 |
|---|---|---|
| 原生 function calling（ToolCallingAgent） | JSON Schema | `to_openai_schema()` |
| Python 代码动作（CodeAgent） | 带签名与 docstring 的函数 | `to_code_prompt()` |
| 文本提示（人读/兜底） | 一行参数说明 | `to_tool_calling_prompt()` |

这正是本项目最缺的东西：LangChain 的 ReAct 只会给 `Action Input` 一个**字符串**，
所以 `mcp_tools.py` 里才需要把多参数 MCP 工具「降维」成单字符串。
有了 `inputs` 这个中间表示，「降维」只是三种投影之一，而不是唯一路径。

### `final_answer` 是一个工具，而不是一段文本

这是 smolagents 最聪明的设计之一：**用「调用工具」表示结束**。
好处是「模型说了 Final Answer 但其实还想调工具」这种歧义从根上不存在了。
CodeAgent 里它被注入执行器命名空间并抛 `FinalAnswerException` 立刻中止；
ToolCallingAgent 里它是 `tool_calls` 里的一个普通名字，命中即收尾。
"""
import inspect
import textwrap
import types as pytypes
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin

from app.agent.utils import is_valid_name

# inputs 里允许出现的类型名（与 JSON Schema 对齐，外加 any/null）
AUTHORIZED_TYPES = [
    "string",
    "boolean",
    "integer",
    "number",
    "image",
    "audio",
    "array",
    "object",
    "any",
    "null",
]

# Python 类型注解 → inputs.type
CONVERSION_DICT = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    dict: "object",
}


def _json_type_of(value: Any) -> str:
    """运行期值 → inputs.type（参数校验用）。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple, set)):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "any"


# ==============================================================
#  基类
# ==============================================================

class BaseTool(ABC):
    """最小接口：Agent 只要求「有名字、可调用」。"""

    name: str

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:
        pass


class Tool(BaseTool):
    """
    工具基类。子类需要提供四个类属性并实现 `forward`：

        name:        工具名（必须是合法 Python 标识符，CodeAgent 会当函数名用）
        description: 给模型看的说明（做什么、输入什么、返回什么）
        inputs:      {"参数名": {"type": "string", "description": "..."}}
        output_type: 返回值类型名（string / number / object / any ...）
    """

    name: str
    description: str
    inputs: dict[str, dict[str, Any]]
    output_type: str

    # 动态生成的工具（如 LangChain 桥接）无法声明真实签名时把它置为 True
    skip_forward_signature_validation: bool = False

    # 是否允许与同一轮里的其它工具**并行执行**。
    # 默认 False 是刻意的：并行意味着「同时读写共享资源」，只有明确只读、
    # 无共享可变状态的工具才应该打开它。新增工具不标记就永远走串行。
    parallel_safe: bool = False

    # 本工具返回结果被写进 observation 时的字符上限。
    # None = 用 Agent 的默认上限（Config.AGENT_OBS_MAX_CHARS）。
    # 检索类工具应该给得比计算类大：它们的返回既有用又很长。
    max_observation_chars: int | None = None

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
        self.validate_arguments()

    # ---- 子类定义完成后立即自检，把问题挡在启动期 ----
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._validate_class_definition()

    @classmethod
    def _validate_class_definition(cls):
        """类级别的静态检查（比实例级更早失败）。"""
        for attr in ("name", "description", "inputs", "output_type"):
            if getattr(cls, attr, None) is None:
                raise TypeError(f"工具 {cls.__name__} 必须定义类属性 {attr}")
        if not isinstance(cls.inputs, dict):
            raise TypeError(f"工具 {cls.name} 的 inputs 必须是 dict")
        if not is_valid_name(cls.name):
            raise ValueError(f"工具名 {cls.name!r} 不是合法的 Python 标识符")
        if cls.output_type not in AUTHORIZED_TYPES:
            raise ValueError(f"工具 {cls.name} 的 output_type={cls.output_type!r} 不在 {AUTHORIZED_TYPES} 内")
        for input_name, spec in cls.inputs.items():
            if not isinstance(spec, dict) or "type" not in spec or "description" not in spec:
                raise ValueError(
                    f"工具 {cls.name} 的参数 {input_name} 必须形如 "
                    '{"type": "string", "description": "..."}'
                )

    def validate_arguments(self):
        """实例级检查：签名必须与 inputs 完全对应（少一个参数就是 bug）。"""
        if self.skip_forward_signature_validation:
            return
        signature = inspect.signature(self.forward)
        actual = {k for k in signature.parameters if k != "self"}
        expected = set(self.inputs)
        if actual != expected:
            raise ValueError(
                f"工具 {self.name} 的 forward 参数是 {sorted(actual)}，"
                f"但 inputs 声明的是 {sorted(expected)}，二者必须一致"
            )

    def forward(self, *args, **kwargs):
        raise NotImplementedError("请在 Tool 子类中实现 forward()")

    def setup(self):
        """首次调用前的准备工作（加载模型等重活）。默认无需准备。"""
        self.is_initialized = True

    def __call__(self, *args, **kwargs):
        if not self.is_initialized:
            self.setup()

        # 允许 tool({...}) 这种「整包传参」写法
        if len(args) == 1 and not kwargs and isinstance(args[0], dict):
            potential = args[0]
            if all(key in self.inputs for key in potential):
                args, kwargs = (), potential

        return self.forward(*args, **kwargs)

    # ---------------- 三种投影 ----------------

    def to_code_prompt(self) -> str:
        """投影 1：给 CodeAgent 的 Python 函数签名 + docstring。"""
        args_signature = ", ".join(
            f"{arg_name}: {arg_schema['type']}" for arg_name, arg_schema in self.inputs.items()
        )
        tool_signature = f"({args_signature}) -> {self.output_type}"
        tool_doc = self.description

        if self.inputs:
            args_descriptions = "\n".join(
                f"{arg_name}: {arg_schema['description']}"
                for arg_name, arg_schema in self.inputs.items()
            )
            tool_doc += f"\n\nArgs:\n{textwrap.indent(args_descriptions, '    ')}"

        tool_doc = f'"""{tool_doc}\n"""'
        return f"def {self.name}{tool_signature}:\n{textwrap.indent(tool_doc, '    ')}"

    def to_tool_calling_prompt(self) -> str:
        """投影 2：给文本提示的一行式说明。"""
        return (
            f"{self.name}: {self.description}\n"
            f"    参数: {self.inputs}\n"
            f"    返回类型: {self.output_type}"
        )

    def to_openai_schema(self) -> dict:
        """投影 3：给原生 function calling 的 JSON Schema。"""
        properties = {}
        required = []
        for key, spec in self.inputs.items():
            prop = dict(spec)
            if prop.get("type") == "any":
                prop["type"] = "string"
            properties[key] = prop
            if not prop.get("nullable", False):
                required.append(key)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def __repr__(self) -> str:
        return f"<Tool {self.name} inputs={list(self.inputs)}>"


# ==============================================================
#  内置工具：final_answer
# ==============================================================

class FinalAnswerTool(Tool):
    """
    终止工具。**它不做任何事，只是把参数原样返回**。

    真正的「终止」效果来自两处：
      - CodeAgent：执行器里注入的版本会抛 FinalAnswerException；
      - ToolCallingAgent：引擎看到工具名是 final_answer 就把结果当最终答案。
    """
    name = "final_answer"
    description = "提交任务的最终答案。想结束任务时必须调用它，否则会一直循环。"
    inputs = {"answer": {"type": "any", "description": "给用户的最终答案，可以是字符串或结构化数据"}}
    output_type = "any"

    def forward(self, answer: Any) -> Any:
        return answer


# ==============================================================
#  @tool 装饰器：函数 → Tool
# ==============================================================

_ARGS_HEADERS = ("args:", "arguments:", "parameters:", "参数:", "参数：")
_RETURNS_HEADERS = ("returns:", "return:", "yields:", "返回:", "返回：")


def _split_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """
    把 docstring 拆成 (总体描述, {参数名: 说明})。

    只解析最常见的一种格式（`Args:` 段 + `名字: 说明` 行），
    够用且不会像完整 docstring 解析器那样引入一堆边界情况。
    """
    if not doc:
        return "", {}

    lines = textwrap.dedent(doc).splitlines()
    description_lines: list[str] = []
    arg_descriptions: dict[str, str] = {}
    section = None

    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()

        if lower in _ARGS_HEADERS:
            section = "args"
            continue
        if lower in _RETURNS_HEADERS:
            section = "returns"
            continue

        if section == "args":
            if not stripped:
                continue
            # 支持 "query: 检索词" / "query (str): 检索词" 两种写法
            if ":" in stripped:
                name_part, desc = stripped.split(":", 1)
                name = name_part.split("(")[0].strip()
                if name:
                    arg_descriptions[name] = desc.strip()
            continue

        if section is None and stripped:
            description_lines.append(line)

    return "\n".join(description_lines).strip(), arg_descriptions


def _annotation_to_inputs(annotation: Any) -> dict[str, Any]:
    """类型注解 → {"type": ..., "nullable": bool}。支持 Optional 与 `X | None`。"""
    if annotation is inspect.Parameter.empty:
        return {"type": "any"}

    origin = get_origin(annotation)
    nullable = False
    if origin in (typing.Union, pytypes.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        nullable = len(args) != len(get_args(annotation))
        annotation = args[0] if len(args) == 1 else Any
        origin = get_origin(annotation)

    type_name = CONVERSION_DICT.get(annotation)
    if type_name is None:
        if origin in (list, typing.List):
            type_name = "array"
        elif origin in (dict, typing.Dict):
            type_name = "object"
        else:
            type_name = "any"

    spec: dict[str, Any] = {"type": type_name}
    if nullable:
        spec["nullable"] = True
    return spec


def get_tool_schema(function: Callable) -> dict:
    """
    从函数提取工具 schema（对应 smolagents 的 `get_json_schema`，但只保留本项目用得到的部分）。

    约定（与 smolagents 一致）：
      - 必须有类型注解，否则参数类型退化成 "any"；
      - docstring 第一段是工具描述，`Args:` 段写每个参数的说明。
    """
    if not function.__doc__:
        raise ValueError(f"工具函数 {function.__name__} 缺少 docstring（模型需要它来判断何时调用）")

    description, arg_descriptions = _split_docstring(function.__doc__)
    signature = inspect.signature(function)

    inputs: dict[str, dict[str, Any]] = {}
    for name, param in signature.parameters.items():
        if name in ("self", "cls"):
            continue
        spec = _annotation_to_inputs(param.annotation)
        spec["description"] = arg_descriptions.get(name, name)
        if param.default is not inspect.Parameter.empty:
            spec["nullable"] = True
        inputs[name] = spec

    return_type = signature.return_annotation
    if return_type is inspect.Signature.empty:
        output_type = "null" if not inputs else "any"
    else:
        output_type = _annotation_to_inputs(return_type)["type"]

    return {
        "name": function.__name__,
        "description": description or function.__name__,
        "inputs": inputs,
        "output_type": output_type,
    }


def tool(tool_function: Callable | None = None, *, parallel_safe: bool = False) -> "Tool | Callable":
    """
    把普通函数变成一个 Tool 实例（照抄 smolagents 的做法：动态创建 Tool 子类）。

    用法：
        @tool
        def word_count(text: str) -> int:
            '''统计字数。'''

        @tool(parallel_safe=True)          # 明确声明「只读、可并行」
        def get_time():
            '''取当前时间。'''
    """
    def _build(fn: Callable) -> Tool:
        schema = get_tool_schema(fn)

        class SimpleTool(Tool):
            name = schema["name"]
            description = schema["description"]
            inputs = schema["inputs"]
            output_type = schema["output_type"]

            def __init__(self):
                self.is_initialized = True

            def validate_arguments(self):
                # schema 就是从 forward 本身推导出来的，再做一次签名比对没有意义，
                # 而且动态函数的签名没有 self，反而会误报。
                return None

            def forward(self, *args, **kwargs):
                return fn(*args, **kwargs)

        SimpleTool.__name__ = f"SimpleTool_{schema['name']}"
        instance = SimpleTool()
        # 类体里直接写 `parallel_safe = parallel_safe` 会因作用域问题取不到闭包变量，
        # 所以创建实例后再覆盖（实例属性优先于类属性）。
        instance.parallel_safe = bool(parallel_safe)
        return instance

    # 兼容 @tool 与 @tool(parallel_safe=True) 两种写法
    if tool_function is None:
        return _build
    return _build(tool_function)


# ==============================================================
#  参数校验
# ==============================================================

def validate_tool_arguments(tool: Tool, arguments: Any) -> None:
    """
    校验工具参数（照抄 smolagents）：

      - 多传了参数 → ValueError
      - 少传了必填参数 → ValueError
      - 类型不匹配 → TypeError（integer → number 不算错）
      - nullable 参数可传 None 或干脆不传
    """
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            if key not in tool.inputs:
                raise ValueError(
                    f"参数 {key!r} 不在工具 {tool.name} 的输入定义里，"
                    f"可用参数: {list(tool.inputs)}"
                )
            actual_type = _json_type_of(value)
            expected_type = tool.inputs[key]["type"]
            expected_nullable = tool.inputs[key].get("nullable", False)

            matched = (
                actual_type in expected_type
                if isinstance(expected_type, list)
                else actual_type == expected_type
            )
            if not matched and expected_type != "any" and not (actual_type == "null" and expected_nullable):
                if actual_type == "integer" and expected_type == "number":
                    continue
                raise TypeError(
                    f"参数 {key} 的类型是 {actual_type!r}，但工具要求 {expected_type!r}"
                )

        for key, spec in tool.inputs.items():
            if key not in arguments and not spec.get("nullable", False):
                raise ValueError(f"缺少必填参数 {key}")
        return

    # 单参数工具的简写形式：tool("值")
    expected_type = list(tool.inputs.values())[0]["type"] if tool.inputs else "any"
    if _json_type_of(arguments) != expected_type and expected_type != "any":
        raise TypeError(
            f"参数类型是 {type(arguments).__name__}，但工具要求 {expected_type}"
        )


# ==============================================================
#  工具集合
# ==============================================================

@dataclass
class ToolCollection:
    """一组工具的容器，提供按名查找与批量投影。"""

    tools: list[Tool]

    def __iter__(self):
        return iter(self.tools)

    def __len__(self) -> int:
        return len(self.tools)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def as_dict(self) -> dict[str, Tool]:
        return {t.name: t for t in self.tools}

    def get(self, name: str) -> Tool | None:
        return self.as_dict().get(name)

    def openai_schemas(self) -> list[dict]:
        return [t.to_openai_schema() for t in self.tools]

    def describe_for_prompt(self) -> str:
        return "\n".join(t.to_tool_calling_prompt() for t in self.tools)

    def describe_for_code(self) -> str:
        return "\n".join(t.to_code_prompt() for t in self.tools)
