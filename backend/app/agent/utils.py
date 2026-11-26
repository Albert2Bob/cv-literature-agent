"""
Agent 通用工具函数
==================

来源说明（逐条对应 smolagents）：
  - truncate_content / make_json_serializable / get_dict_from_nested_dataclasses /
    parse_json_blob / extract_code_from_text / parse_code_blobs / is_valid_name
    → 直接照抄 `smolagents/utils.py`，只做了 Python 3.11 类型注解与注释上的调整。
  - populate_template → 照抄 `smolagents/agents.py` 的 Jinja2 渲染。

这些函数之所以值得原样保留，是因为它们踩过的坑都很真实：
  - `truncate_content` 是「掐头留尾」而不是简单截断，保留了结论所在的结尾；
  - `parse_code_blobs` 有三层兜底（指定语言围栏 → 任意 python 围栏 → 整段裸代码），
    绝大多数模型格式漂移都能救回来；
  - `parse_json_blob` 专门识别「一次给了多个工具调用」这种常见错误并给出人话报错。
"""
import ast
import json
import re
import textwrap
from typing import Any

from jinja2 import StrictUndefined, Template

# 单个 observation / 工具返回文本的最大长度：超出后掐头留尾
MAX_LENGTH_TRUNCATE_CONTENT = 20000


# ==============================================================
#  文本 / 序列化
# ==============================================================

def truncate_content(content: str, max_length: int = MAX_LENGTH_TRUNCATE_CONTENT) -> str:
    """把过长文本截成「前半 + 提示 + 后半」，保留首尾信息。"""
    content = str(content)
    if len(content) <= max_length:
        return content
    return (
        content[: max_length // 2]
        + f"\n..._内容过长，已截断以控制在 {max_length} 字符以内_...\n"
        + content[-max_length // 2:]
    )


def make_json_serializable(obj: Any) -> Any:
    """递归转换任意对象，使其可被 json.dumps 序列化（落库/调试用）。"""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        # 字符串里如果本身就是 JSON，顺手展开，方便前端直接消费
        if isinstance(obj, str):
            try:
                if (obj.startswith("{") and obj.endswith("}")) or (
                    obj.startswith("[") and obj.endswith("]")
                ):
                    return make_json_serializable(json.loads(obj))
            except json.JSONDecodeError:
                pass
        return obj
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {
            "_type": obj.__class__.__name__,
            **{k: make_json_serializable(v) for k, v in obj.__dict__.items()},
        }
    return str(obj)


def get_dict_from_nested_dataclasses(obj: Any, ignore_key: str | None = None) -> Any:
    """把嵌套 dataclass 转成 dict（`raw` 这类不可序列化的字段按需忽略）。"""
    from dataclasses import asdict

    def convert(value):
        if hasattr(value, "__dataclass_fields__"):
            return {k: convert(v) for k, v in asdict(value).items() if k != ignore_key}
        return value

    return convert(obj)


def parse_json_if_needed(arguments: str | dict | None) -> str | dict:
    """模型常把 arguments 写成 JSON 字符串，这里能解就解，解不了原样返回。"""
    if isinstance(arguments, dict) or arguments is None:
        return arguments
    try:
        return json.loads(arguments)
    except Exception:  # noqa: BLE001 - 不是合法 JSON 就按原样往下传
        return arguments


def extract_structured_blob(text: str) -> Any | None:
    """
    从任意文本里抠出**第一个完整的 JSON / Python 字面量**（对象或数组）。

    比正则可靠：按括号深度配对，跳过字符串内部的括号，因此能处理
    `[{'a': 1}, {'b': 2}]`（Python repr）与 `{"a": [1, 2]}`（JSON）两种形态。

    Agent 场景里它用来兜住两种真实情况：
      1. 模型没走原生 tool calling，而是把动作写成 JSON 文本；
      2. 模型模仿历史里的工具调用记录，吐出 Python repr（单引号）。
    """
    for start, char in enumerate(text):
        if char not in "{[":
            continue
        blob = _balanced_slice(text, start)
        if blob is None:
            continue
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(blob)
            except Exception:  # noqa: BLE001 - 换下一个解析器
                continue
    return None


def _balanced_slice(text: str, start: int) -> str | None:
    """从 start 处的 { 或 [ 开始，返回配对完整的子串。"""
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    quote = ""
    escaped = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                in_string = False
            continue
        if char in ("'", '"'):
            in_string = True
            quote = char
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                if char != closing:
                    return None
                return text[start: index + 1]
    return None


_TOOL_CALL_LINE_RE = re.compile(r"^\s*[-*]\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$", re.MULTILINE)


def parse_tool_call_lines(text: str) -> list[dict]:
    """
    解析「每行一个调用」的文本形态：`- calc({"expr": "1+1"})`。

    这是本项目记忆里渲染工具调用的格式（见 `ActionStep.to_messages`）。
    DeepSeek 会模仿它来「调用工具」，与其报错让它重试一轮，不如直接执行——
    本质上这只是一种动作序列化方式，和 JSON 文本是同一层的东西。
    """
    calls: list[dict] = []
    for match in _TOOL_CALL_LINE_RE.finditer(text):
        name, raw_arguments = match.group(1), match.group(2).strip()
        arguments: Any = None
        if raw_arguments:
            for parser in (json.loads, ast.literal_eval):
                try:
                    arguments = parser(raw_arguments)
                    break
                except Exception:  # noqa: BLE001
                    continue
            else:
                arguments = raw_arguments.strip("'\"")
        calls.append({"name": name, "arguments": arguments})
    return calls


# 「复读历史调用记录」最多允许多少条：超过这个数基本可以断定它在整段抄历史，
# 而不是真的想并行调用（实测抄起来可以到 20+ 条，执行下去会雪崩）。
MAX_BULLET_CALLS = 4


def _dedupe_calls(calls: list[dict]) -> list[dict]:
    seen = set()
    unique: list[dict] = []
    for call in calls:
        try:
            key = (call["name"], json.dumps(call["arguments"], sort_keys=True, ensure_ascii=False, default=str))
        except Exception:  # noqa: BLE001
            key = (call["name"], str(call["arguments"]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(call)
    return unique


def parse_tool_call_blobs(text: str) -> list[dict]:
    """
    把模型输出里的「工具调用」统一解析成 [{"name":…, "arguments":…}]。

    兼容四种写法（真实模型都会吐）：
      {"name": "calc", "arguments": {"expr": "1+1"}}
      {"function": {"name": "calc", "arguments": "{\\"expr\\": \\"1+1\\"}"}}
      [{"name": …}, {"name": …}]                 ← 一次多个调用
      [{'name': 'calc', 'arguments': {'expr': '1+1'}}]   ← Python repr 单引号
      - calc({"expr": "1+1"})                    ← 复读记忆里的调用记录（最多 4 条）

    最后一类要特别小心：模型会**整段抄历史**，把 20 多条旧调用当成新动作。
    因此这里做去重 + 条数上限，超限直接报错，交给引擎的「不要复读」提示重试。
    """
    blob = extract_structured_blob(text)
    calls = _calls_from_blob(blob) if blob is not None else []

    if not calls:
        lines = _dedupe_calls(parse_tool_call_lines(text))
        if lines:
            if len(lines) > MAX_BULLET_CALLS:
                raise ValueError(
                    f"检测到 {len(lines)} 条「- tool(...)」形式的调用，疑似整段复读历史记录。"
                    "请改用工具调用接口发起新调用。"
                )
            calls = lines

    if not calls:
        raise ValueError(
            "模型输出里没有找到可解析的工具调用（支持 JSON / Python repr / `- tool(args)` 行）。"
        )
    return calls


def _calls_from_blob(blob: Any) -> list[dict]:
    items = blob if isinstance(blob, list) else [blob]
    calls: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        source = function if isinstance(function, dict) else item
        name = source.get("name") or source.get("tool") or source.get("tool_name")
        if not name:
            continue
        arguments = source.get("arguments", source.get("args", source.get("parameters")))
        calls.append({"name": name, "arguments": arguments})
    return calls


def parse_json_blob(json_blob: str) -> tuple[dict, str]:
    """从一段文本里抠出第一个 JSON 对象，返回 (json, JSON 之前的文本)。"""
    try:
        first = json_blob.find("{")
        last = [m.start() for m in re.finditer("}", json_blob)][-1]
        json_str = json_blob[first: last + 1]
        return json.loads(json_str, strict=False), json_blob[:first]
    except IndexError:
        raise ValueError("模型输出里没有找到任何 JSON 片段。")
    except json.JSONDecodeError as exc:
        pos = exc.pos
        if json_blob[pos - 1: pos + 2] == "},\n":
            raise ValueError(
                "JSON 不合法：你可能在一次动作里给了多个工具调用。一次只给一个。"
            )
        raise ValueError(
            f"JSON 不合法：{exc}\nJSON 片段：{json_blob}\n"
            f"解析失败位置附近的内容：'{json_blob[pos - 4: pos + 5]}'"
        )


# ==============================================================
#  代码动作解析（CodeAgent 专用）
# ==============================================================

def extract_code_from_text(text: str, code_block_tags: tuple[str, str]) -> str | None:
    """按给定围栏标签抽取代码块，多个块用空行拼接。"""
    pattern = rf"{code_block_tags[0]}(.*?){code_block_tags[1]}"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return "\n\n".join(match.strip() for match in matches)
    return None


def parse_code_blobs(text: str, code_block_tags: tuple[str, str] = ("```python", "```")) -> str:
    """
    从模型输出里抽取可执行代码。

    三层兜底（顺序很重要）：
      1. 严格按配置的围栏（默认 ```python ... ```）；
      2. 退一步按任意 ```python / ```py 围栏（模型换个写法也能救）；
      3. 再退一步，把整段文本当代码试 `ast.parse`（模型直接吐代码没加围栏）。
    全失败时抛 ValueError，异常会变成 observation 让模型自己修格式。
    """
    matches = extract_code_from_text(text, code_block_tags)
    if not matches:  # 兜底 1：markdown 围栏，语言标记宽松匹配
        matches = extract_code_from_text(text, ("```(?:python|py)", "\n```"))
    if not matches:  # 兜底 2：无语言标记的裸围栏
        matches = extract_code_from_text(text, ("```", "\n```"))
    if matches:
        return matches

    # 兜底 3：整段文本就是代码
    try:
        ast.parse(text)
        return text
    except SyntaxError:
        pass

    if "final" in text and "answer" in text:
        raise ValueError(
            textwrap.dedent(
                f"""
                代码片段无效：没有找到 {code_block_tags[0]} ... {code_block_tags[1]} 包裹的内容。
                你的输出是：
                {text}
                看起来你想给出最终答案，正确写法是：
                {code_block_tags[0]}
                final_answer("你的最终答案")
                {code_block_tags[1]}
                """
            ).strip()
        )
    raise ValueError(
        textwrap.dedent(
            f"""
            代码片段无效：没有找到 {code_block_tags[0]} ... {code_block_tags[1]} 包裹的内容。
            你的输出是：
            {text}
            正确格式示例：
            Thought: 你的推理
            {code_block_tags[0]}
            # 你的 Python 代码
            {code_block_tags[1]}
            """
        ).strip()
    )


def fix_final_answer_code(code: str) -> str:
    """
    修正常见笔误：模型有时写 `final_answer = ...`（赋值），会把 final_answer 工具覆盖掉。

    这里把「赋值给 final_answer」重命名成 `final_answer_variable`，
    但保留 `final_answer(...)` 函数调用不动。（照抄 smolagents）
    """
    assignment_pattern = r"(?<!\.)(?<!\w)\bfinal_answer\s*="
    if "final_answer(" not in code or not re.search(assignment_pattern, code):
        return code
    code = re.sub(r"(?<!\.)(?<!\w)(\bfinal_answer)(\s*=)", r"final_answer_variable\2", code)
    return re.sub(r"(?<!\.)(?<!\w)(\bfinal_answer\b)(?!\s*\()", "final_answer_variable", code)


# ==============================================================
#  其它
# ==============================================================

def is_valid_name(name: str) -> bool:
    """工具名/参数名必须是合法的 Python 标识符（因为 CodeAgent 会把它当函数名用）。"""
    import keyword

    return name.isidentifier() and not keyword.iskeyword(name)


def populate_template(template: str, variables: dict[str, Any]) -> str:
    """用 Jinja2 渲染提示词模板（与 smolagents 的 populate_template 等价）。"""
    try:
        return Template(template, undefined=StrictUndefined).render(**variables)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"提示词模板渲染失败: {type(exc).__name__}: {exc}") from exc


def remove_content_after_stop_sequences(content: str | None, stop_sequences: list[str] | None) -> str | None:
    """服务端不支持 stop 参数时，本地裁掉 stop 序列之后的内容。"""
    if content is None or not stop_sequences:
        return content
    positions = [content.find(seq) for seq in stop_sequences if content.find(seq) != -1]
    if positions:
        return content[: min(positions)]
    return content
