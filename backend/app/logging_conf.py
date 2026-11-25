"""
日志系统
========
统一后端日志输出：分级、带颜色、按天切分文件、支持请求链路追踪。

设计要点
--------
1. **五个业务等级**（在标准四级之上增加 SUCCESS）
     DEBUG   16  检索细节、切分过程、工具入参、SQL 级信息
     INFO    20  正常流程节点（请求完成、会话创建、文档索引）
     SUCCESS 25  成功且值得记录的结果（登录成功、文档入库、检索命中）
     WARNING 30  可恢复的降级（MCP 未启动、Semantic Scholar 限流、重排序不可用）
     ERROR   40  操作失败（鉴权失败、解析失败、LLM 调用异常）
     CRITICAL 50 进程级问题（数据库不可用、配置缺失）

   标准库没有 SUCCESS，这里显式注册，方便把「成功事件」从 INFO 噪音里拎出来。

2. **双通道输出**
     - 控制台：彩色、默认 INFO 及以上，便于开发时肉眼扫
     - 文件：logs/backend.log，按天切分保留 14 天；logs/error.log 只收 WARNING+
     控制台颜色依赖 colorama（Windows 需要），缺失时自动降级为无色。

3. **请求链路追踪**
   每个请求分配短 request_id（如 a3f9c1），写入日志前缀。
   SSE 流式接口特别有用：一次对话会产生十几行日志，靠 request_id 串起来。

4. **敏感信息保护**
   不打印完整 message 正文（截断 + 长度提示），API Key 与 token 做掩码。

5. **不污染业务**
   日志目录不可写时只告警，不影响服务启动；所有接口在写日志失败时都必须能继续跑。

使用方式
--------
    from app.logging_conf import get_logger
    log = get_logger(__name__)
    log.info("普通流程")
    log.success("成功事件")
    log.warning("降级")
    log.error("失败", exc_info=True)

配置：.env 里 LOG_LEVEL / LOG_DIR / LOG_TO_FILE 可调。
"""
import logging
import logging.handlers
import os
import sys
import threading
import uuid
from contextvars import ContextVar
from datetime import datetime

from app.config import Config

# ==============================================================
#  自定义等级：SUCCESS（介于 INFO 与 WARNING 之间）
# ==============================================================

SUCCESS_LEVEL = 25
logging.addLevelName(SUCCESS_LEVEL, "SUCCESS")


def _success(self, message, *args, **kwargs):
    """logger.success(...) 的实现。"""
    if self.isEnabledFor(SUCCESS_LEVEL):
        self._log(SUCCESS_LEVEL, message, args, **kwargs)


logging.Logger.success = _success


# ==============================================================
#  请求上下文（链路追踪）
# ==============================================================

# 用 ContextVar 而非 thread-local：兼容 Flask 的线程模型，也兼容未来可能的 asyncio
_request_id: ContextVar[str] = ContextVar("request_id", default="-")
_request_extra: ContextVar[dict] = ContextVar("request_extra", default=None)

_REQUEST_COUNTER = {"value": 0}
_COUNTER_LOCK = threading.Lock()


def new_request_id() -> str:
    """生成一个短请求 ID（4 位序号 + 4 位随机），例如 a003f9c1。"""
    with _COUNTER_LOCK:
        _REQUEST_COUNTER["value"] = (_REQUEST_COUNTER["value"] + 1) % 1000
        seq = _REQUEST_COUNTER["value"]
    return f"r{seq:03d}{uuid.uuid4().hex[:4]}"


def set_request_context(request_id: str = None, **extra) -> str:
    """
    绑定当前请求的上下文。

    Args:
        request_id: 不传则自动生成
        **extra:    附加字段（如 session=xxx endpoint=xxx），会出现在日志行尾
    Returns:
        本次请求的 request_id
    """
    rid = request_id or new_request_id()
    _request_id.set(rid)
    _request_extra.set(dict(extra) if extra else None)
    return rid


def get_request_id() -> str:
    return _request_id.get()


def update_request_context(**extra) -> None:
    """追加/覆盖当前请求的附加上下文。"""
    current = dict(_request_extra.get() or {})
    current.update(extra)
    _request_extra.set(current)


def clear_request_context() -> None:
    _request_id.set("-")
    _request_extra.set(None)


# ==============================================================
#  格式化
# ==============================================================

_LEVEL_COLORS = {
    "DEBUG": "\033[36m",      # 青
    "INFO": "\033[32m",       # 绿
    "SUCCESS": "\033[1;32m",  # 亮绿
    "WARNING": "\033[33m",    # 黄
    "ERROR": "\033[31m",      # 红
    "CRITICAL": "\033[1;41m",  # 红底
}
_RESET = "\033[0m"
_DIM = "\033[2m"


def _enable_windows_colors() -> bool:
    """
    在 Windows 上启用 ANSI 转义。优先 colorama，其次 Win10 原生 VT。

    可通过 LOG_COLOR 强制开关（auto/1/0）：
      某些终端（IDE 内置终端、重定向到文件）无法识别颜色，
      自动检测可能判错，此时可手工指定。
    """
    override = (os.getenv("LOG_COLOR") or "auto").strip().lower()
    if override in ("0", "false", "off", "no"):
        return False
    force = override in ("1", "true", "on", "yes")

    if os.name != "nt":
        return True
    try:
        import colorama
        colorama.just_fix_windows_console()
        return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        return True
    except Exception:  # noqa: BLE001
        return force


class RequestContextFilter(logging.Filter):
    """把 request_id 与附加上下文注入每条日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        extra = _request_extra.get() or {}
        record.ctx = " ".join(f"{k}={v}" for k, v in extra.items()) if extra else ""
        return True


class ConsoleFormatter(logging.Formatter):
    """控制台格式：时间 | 等级 | 模块 | request_id | 消息。"""

    def __init__(self, use_color: bool = True):
        super().__init__()
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        level = record.levelname
        name = record.name.replace("app.", "")
        rid = getattr(record, "request_id", "-")
        ctx = getattr(record, "ctx", "")

        if self.use_color:
            color = _LEVEL_COLORS.get(level, "")
            head = f"{_DIM}{ts}{_RESET} {color}{level:<8}{_RESET} {_DIM}{rid}{_RESET} {_DIM}{name}{_RESET}"
        else:
            head = f"{ts} {level:<8} {rid} {name}"

        message = record.getMessage()
        if ctx:
            message = f"{message}  ({ctx})"
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        return f"{head} | {message}"


class FileFormatter(logging.Formatter):
    """文件格式：完整时间戳 + 等级 + request_id + 模块 + 行号，便于事后排查。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        rid = getattr(record, "request_id", "-")
        ctx = getattr(record, "ctx", "")
        message = record.getMessage()
        if ctx:
            message = f"{message}  ({ctx})"
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        return (f"{ts} {record.levelname:<8} [{rid}] "
                f"{record.name}:{record.lineno} | {message}")


class SafeTimedRotatingFileHandler(logging.handlers.TimedRotatingFileHandler):
    """
    按天切分的文件 handler，额外做两件事：

    1. **切分失败不刷屏**：Windows 上如果日志文件被另一个进程占用（或权限异常），
       `os.rename` 会抛 PermissionError。基类此时已经把 rolloverAt 往后推的步骤
       跳过了，于是**每写一条日志都会重试一次并打印一段 traceback**，很快把控制台
       刷满。这里捕获异常、只告警一次，并把下一次切分时间往后推一天。
    2. **写失败不影响业务**：任何 IO 异常都吞掉，日志是旁路能力，不能拖垮对话。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rollover_failed = False

    def doRollover(self):  # noqa: N802 - 覆盖标准库方法名
        try:
            super().doRollover()
        except Exception as exc:  # noqa: BLE001
            if not self._rollover_failed:
                self._rollover_failed = True
                sys.stderr.write(
                    f"[logging] 日志切分失败（{type(exc).__name__}: {exc}），"
                    f"本次进程将顺延到明天再试；日志继续写入 {self.baseFilename}\n"
                )
            self.rolloverAt = self.rolloverAt + self.interval

    def emit(self, record):
        try:
            super().emit(record)
        except Exception:  # noqa: BLE001 - 写日志失败绝不能影响主流程
            pass


def _log_file_writable(path: str) -> bool:
    """启动时探一次日志文件是否可写，避免每条日志都报一次错。"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8"):
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


# ==============================================================
#  初始化
# ==============================================================

_configured = False
_configure_lock = threading.Lock()


def setup_logging(
    level: str = None,
    log_dir: str = None,
    to_file: bool = None,
    force: bool = False,
) -> logging.Logger:
    """
    配置根日志器。重复调用安全（幂等）。

    Args:
        level:   日志等级名（DEBUG/INFO/WARNING/ERROR）
        log_dir: 日志目录
        to_file: 是否写文件
        force:   True 时重新配置（测试用）
    Returns:
        根 logger
    """
    global _configured
    with _configure_lock:
        if _configured and not force:
            return logging.getLogger()

        level_name = (level or Config.LOG_LEVEL or "INFO").upper()
        level_value = logging.getLevelName(level_name)
        if not isinstance(level_value, int):
            level_value = logging.INFO

        log_dir = log_dir or Config.LOG_DIR
        if to_file is None:
            to_file = Config.LOG_TO_FILE

        root = logging.getLogger()
        # 清掉已有 handler，避免 Flask 重载/重复调用导致日志翻倍
        for handler in list(root.handlers):
            root.removeHandler(handler)
        root.setLevel(logging.DEBUG)   # 交给各 handler 自己过滤

        ctx_filter = RequestContextFilter()

        # ---------- 控制台 ----------
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level_value)
        console.setFormatter(ConsoleFormatter(use_color=_enable_windows_colors()))
        console.addFilter(ctx_filter)
        root.addHandler(console)

        # ---------- 文件 ----------
        if to_file:
            try:
                os.makedirs(log_dir, exist_ok=True)

                app_log_path = os.path.join(log_dir, "backend.log")
                error_log_path = os.path.join(log_dir, "error.log")

                # 先探一次可写性：目录存在但不可写（权限/被占用）时，
                # 直接跳过文件日志，避免每条记录都抛一次 Logging error。
                writable_paths = [
                    path for path in (app_log_path, error_log_path) if _log_file_writable(path)
                ]
                if not writable_paths:
                    raise PermissionError(f"日志目录不可写: {log_dir}")

                if app_log_path in writable_paths:
                    # 全量日志：按天切分，保留 14 天
                    app_file = SafeTimedRotatingFileHandler(
                        app_log_path,
                        when="midnight", backupCount=14, encoding="utf-8", delay=True,
                    )
                    app_file.suffix = "%Y-%m-%d"
                    app_file.setLevel(logging.DEBUG)   # 文件里留全量，便于事后追细节
                    app_file.setFormatter(FileFormatter())
                    app_file.addFilter(ctx_filter)
                    root.addHandler(app_file)

                if error_log_path in writable_paths:
                    # 错误日志：只收 WARNING 及以上，体量小、便于快速定位
                    error_file = SafeTimedRotatingFileHandler(
                        error_log_path,
                        when="midnight", backupCount=30, encoding="utf-8", delay=True,
                    )
                    error_file.suffix = "%Y-%m-%d"
                    error_file.setLevel(logging.WARNING)
                    error_file.setFormatter(FileFormatter())
                    error_file.addFilter(ctx_filter)
                    root.addHandler(error_file)
            except Exception as exc:  # noqa: BLE001 - 日志写不了不能影响服务
                console.handle(logging.LogRecord(
                    "logging_conf", logging.WARNING, __file__, 0,
                    f"日志文件不可用（{exc}），仅输出到控制台", None, None,
                ))

        # ---------- 第三方库降噪 ----------
        # 这些库默认在 INFO/DEBUG 上非常吵（尤其 httpx 会把每次请求都打出来）
        for noisy, noisy_level in (
            ("httpx", logging.WARNING),
            ("httpcore", logging.WARNING),
            ("urllib3", logging.WARNING),
            ("chromadb", logging.WARNING),
            ("sentence_transformers", logging.WARNING),
            ("transformers", logging.ERROR),
            ("huggingface_hub", logging.ERROR),   # 屏蔽「未认证请求 HF Hub」告警噪音
            # 该子 logger 会绕过父级设置直接打 WARNING，需单独静音
            ("huggingface_hub.utils._http", logging.ERROR),
            ("werkzeug", logging.WARNING),      # 访问日志由我们自己的中间件负责
            ("mcp", logging.WARNING),
            ("asyncio", logging.WARNING),
            ("matplotlib", logging.ERROR),
            ("PIL", logging.ERROR),
            # OpenAI SDK 在 DEBUG 下会把**完整请求体**打出来（含系统提示词与用户提问），
            # 既刷屏又泄露会话内容。这里抬到 WARNING，只保留错误级别信息。
            ("openai", logging.WARNING),
            ("openai._base_client", logging.WARNING),
            ("langchain", logging.WARNING),
            ("langchain_core", logging.WARNING),
        ):
            logging.getLogger(noisy).setLevel(noisy_level)

        _configured = True
        return root


def get_logger(name: str = "app") -> logging.Logger:
    """获取一个业务 logger（首次调用会自动完成初始化）。"""
    if not _configured:
        setup_logging()
    return logging.getLogger(name)


# ==============================================================
#  辅助函数：脱敏与截断
# ==============================================================

def mask_secret(value: str, keep: int = 6) -> str:
    """掩码敏感串：sk-826badae...f4c → sk-826...f4c"""
    if not value:
        return "(未配置)"
    if len(value) <= keep * 2:
        return "***"
    return f"{value[:keep]}...{value[-4:]}"


def shorten(text: str, limit: int = 60) -> str:
    """
    把用户输入/模型输出压成一行短摘要，避免日志被长文本淹没。

    不打印正文是刻意的：知识库内容与用户提问可能很长，也不适合落盘。
    """
    if text is None:
        return ""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return f"{flat[:limit]}…(共 {len(flat)} 字)"


def log_banner(logger: logging.Logger, title: str, lines=None) -> None:
    """打印一段醒目的启动信息块。"""
    logger.info("=" * 62)
    logger.info(f"  {title}")
    for line in (lines or []):
        logger.info(f"  {line}")
    logger.info("=" * 62)
