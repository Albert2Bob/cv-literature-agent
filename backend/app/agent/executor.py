"""
受限 Python 执行器（CodeAgent 的动作引擎）
=========================================

对应 smolagents 的 `local_python_executor.py`。**这里做了主动简化**，
原因和取舍必须讲清楚，否则后面维护会踩坑。

### smolagents 的做法

它实现了一个**完整的 Python AST 解释器**（约 1800 行）：自己遍历 `ast` 节点，
自己实现赋值、循环、推导式、函数定义、异常处理，只允许白名单内的内置函数与
模块导入。优点是可控性极强（能在 AST 层面拦掉一切危险写法），缺点是：
  - 代码量大，任何 Python 新语法都要手动补；
  - 与真实 CPython 语义有细微差异（比如某些内建方法的行为）。

### 本项目的做法（简化版，约 330 行）

用 **`ast` 静态检查 + `exec`** 的组合：

    1. `ast.parse` 后遍历整棵树，拦掉四类危险写法：
       - 导入非白名单模块（os / sys / subprocess / socket / shutil ...）
       - 访问 dunder 属性（`__class__` / `__globals__` / `__builtins__` /
         `__subclasses__` ...）——这是最常见的沙箱逃逸路径，堵住收益最大
       - 调用危险内置函数（eval / exec / compile / open / __import__ ...）
       - 使用 `global` / `nonlocal` 改写外层命名空间
    2. 用一个**受限 `__builtins__`** 的独立命名空间 `exec` 代码；
    3. `print` 被替换成写内存缓冲区的函数，输出即 observation；
    4. `final_answer()` 注入成抛 `FinalAnswerException` 的函数，调用即终止；
    5. 每次执行放在工作线程里，带超时（线程无法强杀，超时后放弃等待）。

**这仍然不是安全边界。** 与 smolagents 对 `LocalPythonExecutor` 的声明一致：
它只能防「模型手滑写出危险代码」，防不住「有人刻意构造逃逸」。若要跑不可信
代码，请换容器/子进程隔离（本项目未做）。配置项 `AGENT_CODE_EXEC=0` 可整体关闭。

### 命名空间为什么必须持久化

模型代码里定义过的变量、函数、import 的模块，下一步还要能用（提示词里明确承诺了
「state 会保留」）。因此整个会话只维护**一个** namespace dict 反复复用，而不是每次
新建。新建还会带来一个隐蔽 bug：上一步定义的函数，其 `__globals__` 指向旧 dict，
后续修改变量它看不到。
"""
import ast
import builtins
import importlib
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Callable

from app.agent.errors import FinalAnswerException, InterpreterError
from app.agent.tools import Tool
from app.agent.utils import truncate_content

# ------------------------------------------------------------------
#  执行器常量
# ------------------------------------------------------------------
DEFAULT_MAX_LEN_OUTPUT = 20_000     # print 输出上限
DEFAULT_TIMEOUT_SECONDS = 15        # 单步代码执行超时

# 默认允许导入的模块：全部是「纯计算 / 文本 / 时间」类，无文件与网络能力
BASE_BUILTIN_MODULES = [
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "textwrap",
    "time",
    "typing",
    "unicodedata",
]

# 无论如何都不允许导入的模块（即使被配置进 additional_authorized_imports）
DANGEROUS_MODULES = {
    "builtins", "ctypes", "importlib", "io", "multiprocessing", "os", "pathlib",
    "pickle", "pty", "shutil", "signal", "socket", "sqlite3", "subprocess", "sys",
    "tempfile", "threading", "urllib", "http", "requests",
}

# 禁止直接引用的内置名（既包括函数，也包括能摸到解释器内部的 dunder 变量）
DANGEROUS_NAMES = {
    "eval", "exec", "compile", "open", "input", "breakpoint",
    "globals", "locals", "vars", "__import__", "exit", "quit", "help",
    "memoryview",
    "__builtins__", "__loader__", "__spec__", "__package__",
    "__class__", "__subclasses__", "__globals__",
}

# 禁止访问的属性名：dunder 全拦 + 少量历史逃逸入口
DANGEROUS_ATTRIBUTES = {
    "__class__", "__bases__", "__base__", "__subclasses__", "__mro__",
    "__globals__", "__builtins__", "__import__", "__code__", "__closure__",
    "__getattribute__", "__getattr__", "__setattr__", "__delattr__",
    "__reduce__", "__reduce_ex__", "__dict__", "__loader__", "__spec__",
    "__init_subclass__", "__subclasshook__", "func_globals", "gi_frame", "cr_frame",
}

# 会「用字符串指定属性名」的内置函数：需要单独检查字符串参数
ATTR_ACCESSORS = {"getattr", "hasattr", "setattr", "delattr"}

# 允许暴露给模型代码的内置函数（数学/容器/迭代为主）
SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable",
    "chr", "complex", "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "getattr", "hasattr", "hash", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next", "oct", "ord",
    "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "type", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "AttributeError", "RuntimeError", "StopIteration",
    "ArithmeticError", "AssertionError", "NotImplementedError",
]


@dataclass
class CodeOutput:
    """一次代码执行的产物。"""
    output: Any          # 代码最后一条表达式的值，或 final_answer 的参数
    logs: str            # print 出来的内容
    is_final_answer: bool


class PythonExecutor(ABC):
    """执行器接口（与 smolagents 一致，便于将来换远程执行器）。"""

    @abstractmethod
    def send_tools(self, tools: dict[str, Tool]) -> None: ...

    @abstractmethod
    def send_variables(self, variables: dict[str, Any]) -> None: ...

    @abstractmethod
    def __call__(self, code_action: str) -> CodeOutput: ...


class LocalPythonExecutor(PythonExecutor):
    """
    本地受限执行器。

    参数：
        additional_authorized_imports: 额外允许导入的模块名（如 ["numpy"]）
        max_print_outputs_length:      print 输出上限
        timeout_seconds:               单步超时（None 表示不限）
        additional_functions:          额外注入命名空间的函数
    """

    def __init__(
        self,
        additional_authorized_imports: list[str] | None = None,
        max_print_outputs_length: int | None = None,
        timeout_seconds: int | None = DEFAULT_TIMEOUT_SECONDS,
        additional_functions: dict[str, Callable] | None = None,
    ):
        self.additional_authorized_imports = [
            m for m in (additional_authorized_imports or []) if m not in DANGEROUS_MODULES
        ]
        self.authorized_imports = sorted(set(BASE_BUILTIN_MODULES) | set(self.additional_authorized_imports))
        self.max_print_outputs_length = max_print_outputs_length or DEFAULT_MAX_LEN_OUTPUT
        self.timeout_seconds = timeout_seconds
        self.additional_functions = additional_functions or {}

        # 整个运行期唯一的命名空间（变量跨步持久化的落点）
        self._namespace: dict[str, Any] = {"__name__": "__main__"}
        self.static_tools: dict[str, Callable] = {}

    # ---------------- 依赖注入 ----------------

    def send_tools(self, tools: dict[str, Tool]) -> None:
        """把 Tool 对象变成可调用的 Python 函数放进命名空间。"""
        self.static_tools = {name: tool for name, tool in tools.items()}

    def send_variables(self, variables: dict[str, Any]) -> None:
        self._namespace.update(variables)

    @property
    def state(self) -> dict[str, Any]:
        """只读视图：当前命名空间里的用户变量（调试/测试用）。"""
        return {
            k: v for k, v in self._namespace.items()
            if not (k.startswith("__") and k.endswith("__"))
            and k not in self.static_tools and k != "final_answer"
        }

    # ---------------- 主入口 ----------------

    def __call__(self, code_action: str) -> CodeOutput:
        try:
            tree = ast.parse(code_action)
        except SyntaxError as exc:
            raise InterpreterError(
                f"代码语法错误（第 {exc.lineno} 行）：{type(exc).__name__}: {exc}\n{exc.text or ''}"
            ) from exc

        self._check_ast(tree)

        buffer: list[str] = []
        namespace = self._prepare_namespace(buffer)
        result_holder: dict[str, Any] = {}

        def _execute():
            self._exec_tree(tree, namespace, result_holder)

        # 超时用工作线程实现（与 smolagents 的 timeout 思路一致：线程无法强杀，
        # 超时后只是不再等待，避免主流程被死循环卡住）。
        if self.timeout_seconds:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_execute)
                try:
                    future.result(timeout=self.timeout_seconds)
                except FuturesTimeoutError as exc:
                    raise InterpreterError(
                        f"代码执行超过 {self.timeout_seconds} 秒仍未结束，已中止。"
                        "请检查是否写了死循环，或把计算拆成更小的一步。"
                    ) from exc
        else:
            _execute()

        logs = "".join(buffer)
        return CodeOutput(
            output=result_holder.get("value"),
            logs=truncate_content(logs, max_length=self.max_print_outputs_length),
            is_final_answer=bool(result_holder.get("is_final_answer")),
        )

    # ---------------- 内部实现 ----------------

    def _prepare_namespace(self, buffer: list[str]) -> dict[str, Any]:
        """
        刷新命名空间里的「外部注入项」，用户变量保持原样（这就是跨步记忆）。

        每次都必须重设 `__builtins__`：模型代码有可能 `del __builtins__`，
        一旦缺失，CPython 的 `exec` 会自动补上**真实**的 builtins —— 沙箱当场失效。
        """
        safe_builtins = {
            name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES if hasattr(builtins, name)
        }
        safe_builtins["print"] = _make_print(buffer)
        safe_builtins["__import__"] = self._safe_import
        safe_builtins["getattr"] = _safe_getattr

        self._current_builtins = safe_builtins
        self._namespace["__builtins__"] = safe_builtins
        self._namespace["__name__"] = "__main__"
        self._namespace.update(self.static_tools)
        self._namespace.update(self.additional_functions)

        def _final_answer(answer: Any = None) -> Any:
            """模型代码里调用它即表示给出最终答案（立刻中断执行）。"""
            raise FinalAnswerException(answer)

        self._namespace["final_answer"] = _final_answer
        return self._namespace

    def _exec_tree(self, tree: ast.Module, namespace: dict[str, Any], result_holder: dict[str, Any]):
        """
        执行代码树：逐条执行，并保留**最后一条表达式的值**作为 output。

        `exec` 会丢掉表达式值，所以最后一条若是 `ast.Expr` 就单独 `eval`，
        其余语句 `exec` —— 这等价于交互式解释器的行为。
        """
        body = tree.body
        if not body:
            result_holder["value"] = None
            return

        try:
            for node in body[:-1]:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<agent>", "exec"), namespace)  # noqa: S102

            last = body[-1]
            if isinstance(last, ast.Expr):
                result_holder["value"] = eval(  # noqa: S307 - 已过 AST 预检 + 受限 builtins
                    compile(ast.Expression(body=last.value), "<agent>", "eval"), namespace
                )
            else:
                exec(compile(ast.Module(body=[last], type_ignores=[]), "<agent>", "exec"), namespace)  # noqa: S102
                result_holder["value"] = None
        except FinalAnswerException as exc:
            result_holder["value"] = exc.value
            result_holder["is_final_answer"] = True
        except InterpreterError:
            raise
        except Exception as exc:  # noqa: BLE001 - 统一转成 InterpreterError 给模型看
            raise InterpreterError(_format_runtime_error(exc)) from exc
        finally:
            # 无论成功失败，都把 builtins 复位（防止被 del 或改写）
            namespace["__builtins__"] = getattr(self, "_current_builtins", namespace.get("__builtins__"))

    def _safe_import(self, name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        """受限 import：只允许白名单模块。"""
        base = name.split(".")[0]
        if base in DANGEROUS_MODULES or base not in self.authorized_imports:
            raise InterpreterError(
                f"不允许导入模块 {name!r}。可用模块：{', '.join(self.authorized_imports)}"
            )
        return importlib.import_module(name)

    def _check_ast(self, tree: ast.Module):
        """静态检查：把危险写法挡在执行之前。"""
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._check_module(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    raise InterpreterError("不支持相对导入（from . import ...）")
                self._check_module(node.module or "")
            elif isinstance(node, ast.Attribute):
                if node.attr in DANGEROUS_ATTRIBUTES or _is_dunder(node.attr):
                    raise InterpreterError(
                        f"禁止访问属性 {node.attr!r}（第 {node.lineno} 行）："
                        "双下划线属性会暴露解释器内部对象。"
                    )
            elif isinstance(node, ast.Name):
                if node.id in DANGEROUS_NAMES:
                    raise InterpreterError(f"禁止使用内置名 {node.id!r}（第 {node.lineno} 行）")
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                raise InterpreterError("禁止使用 global / nonlocal 修改外层作用域")
            elif isinstance(node, ast.Call):
                # getattr(obj, "__class__") 这类「字符串绕过」必须单独拦
                func_name = _call_name(node)
                if func_name in ATTR_ACCESSORS:
                    for arg in node.args[1:]:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if _is_dunder(arg.value) or arg.value in DANGEROUS_ATTRIBUTES:
                                raise InterpreterError(
                                    f"禁止通过 {func_name} 访问属性 {arg.value!r}（第 {node.lineno} 行）"
                                )

    def _check_module(self, name: str):
        base = (name or "").split(".")[0]
        if not base:
            raise InterpreterError("导入语句缺少模块名")
        if base in DANGEROUS_MODULES:
            raise InterpreterError(f"模块 {base!r} 属于危险模块，禁止导入")
        if base not in self.authorized_imports:
            raise InterpreterError(
                f"不允许导入模块 {base!r}。可用模块：{', '.join(self.authorized_imports)}"
            )


# ==============================================================
#  辅助函数
# ==============================================================

def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _safe_getattr(obj, name, *default):
    """替换内置 getattr：禁止用字符串摸 dunder。"""
    if not isinstance(name, str):
        raise TypeError("getattr 的属性名必须是字符串")
    if _is_dunder(name) or name in DANGEROUS_ATTRIBUTES:
        raise InterpreterError(f"禁止通过 getattr 访问属性 {name!r}")
    return builtins.getattr(obj, name, *default)


def _make_print(buffer: list[str]) -> Callable[..., None]:
    """
    替换内置 print：写到内存缓冲区，作为 observation 返回。

    不要用 `redirect_stdout`：Flask 是多线程的，全局重定向会串流。
    闭包缓冲区天然线程安全。
    """
    lock = threading.Lock()

    def _print(*args, sep=" ", end="\n", **kwargs):
        text = sep.join(str(a) for a in args) + end
        with lock:
            buffer.append(text)

    return _print


def _format_runtime_error(exc: Exception) -> str:
    """把运行时异常格式化成模型看得懂的报错（尽量带上出错的那行源码）。"""
    import traceback

    location = ""
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    if frames:
        last = frames[-1]
        location = f"（代码第 {last.lineno} 行：{(last.line or '').strip()}）"

    message = f"代码执行出错{location}：{type(exc).__name__}: {exc}"
    if isinstance(exc, NameError):
        message += "\n提示：只能使用你在这段代码里定义过的变量，或提示词中列出的工具。"
    elif isinstance(exc, AttributeError):
        message += "\n提示：你可能访问了不存在的字段，先 print() 看看对象结构。"
    return message
