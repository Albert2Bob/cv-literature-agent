"""
Agent 异常体系
==============

照抄 smolagents 的 `utils.py`（AgentError 一族）与 `local_python_executor.py`
（InterpreterError / FinalAnswerException），只把「构造时顺带打日志」改成
「构造时只存消息」，日志交给上层统一打，避免异常在被打包成 observation 时
重复刷屏。

为什么要分这么细：
  - AgentGenerationError  → 模型调用本身失败（网络/额度），属于**致命**错误，
    重试也没意义，应当直接结束这一轮对话并回报用户。
  - AgentParsingError     → 模型输出格式不对（没写代码块、JSON 坏掉），属于
    **可恢复**错误，写回记忆让模型自己改，循环继续。
  - AgentToolCallError /
    AgentToolExecutionError → 工具参数不对 / 工具执行炸了，同样可恢复。
  - AgentMaxStepsError    → 步数用尽，走「兜底总结」而不是抛给用户。
"""


class AgentError(Exception):
    """所有 Agent 错误的基类。"""

    def __init__(self, message, logger=None):
        super().__init__(message)
        self.message = message
        # 保留 logger 参数只为与 smolagents 的调用签名对齐；本项目统一由 runtime 打日志
        self.logger = logger

    def dict(self) -> dict:
        return {"type": self.__class__.__name__, "message": str(self.message)}


class AgentParsingError(AgentError):
    """解析模型输出失败（可恢复：写回 observation 重试）。"""


class AgentExecutionError(AgentError):
    """动作执行失败（可恢复）。"""


class AgentMaxStepsError(AgentError):
    """达到最大步数仍未收敛。"""


class AgentToolCallError(AgentExecutionError):
    """工具参数不合法。"""


class AgentToolExecutionError(AgentExecutionError):
    """工具执行过程中抛异常。"""


class AgentGenerationError(AgentError):
    """模型生成失败（致命）。"""


class InterpreterError(ValueError):
    """
    代码解释器无法执行某段代码（语法错、用了未授权能力、运行时报错）。

    继承 ValueError 而不是 AgentError：它描述的是「这段代码」的问题，
    不是「这个 Agent」的问题，方便调用方区分。
    """


class FinalAnswerException(BaseException):
    """
    `final_answer(...)` 被调用时抛出，用于**立即终止代码执行**。

    继承 BaseException 而不是 Exception，是为了让模型自己写的
    `try/except Exception` 兜不住它 —— 否则 `final_answer()` 被包在 try 里就会
    被静默吞掉，代码继续往下跑，最终答案丢失。
    （这一点与 smolagents 完全一致，是个很关键的设计。）
    """

    def __init__(self, value):
        self.value = value
