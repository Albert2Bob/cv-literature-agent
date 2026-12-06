# ============================================================
#  AI 科研问答系统 · 全局配置
#  ------------------------------------------------------------
#  所有敏感信息统一从 .env / 环境变量读取，代码中不硬编码。
#  首次使用请复制 .env.example 为 .env 并填写真实值。
# ============================================================
import os

from dotenv import load_dotenv

# 加载后端根目录下的 .env（不覆盖已存在的系统环境变量）
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_BACKEND_DIR, ".env"))


def _env(key: str, default: str = "") -> str:
    """读取环境变量并去除首尾空白。"""
    value = os.getenv(key)
    if value is None:
        return default
    return value.strip()


def _env_int(key: str, default: int) -> int:
    """读取整数型环境变量，解析失败时回退默认值。"""
    try:
        return int(_env(key, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    """读取浮点型环境变量，解析失败时回退默认值。"""
    try:
        return float(_env(key, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    """读取布尔型环境变量（1/true/yes/on 视为真）。"""
    value = _env(key, "1" if default else "0").strip().lower()
    return value not in ("0", "false", "no", "off", "")


class Config:
    """中央配置：LLM / PostgreSQL / Redis / JWT / 服务端口。"""

    # ---------- LLM（DeepSeek，OpenAI 兼容接口） ----------
    DEEPSEEK_API_KEY = _env("DEEPSEEK_API_KEY", "")
    DEEPSEEK_API_BASE = _env("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
    DEEPSEEK_MODEL = _env("DEEPSEEK_MODEL", "deepseek-chat")

    # ---------- 系统标识 ----------
    SYSTEM_NAME = _env("SYSTEM_NAME", "AI-RESEARCH")
    SYSTEM_TITLE = "AI 科研问答系统"

    # ---------- PostgreSQL ----------
    PG_HOST = _env("PG_HOST", "127.0.0.1")
    PG_PORT = _env_int("PG_PORT", 5432)
    PG_USER = _env("PG_USER", "lsb_agent")
    PG_PASSWORD = _env("PG_PASSWORD", "")
    PG_DB = _env("PG_DB", "lsb_agent_db")
    # prefer：优先 SSL，服务端未开启时自动回退明文（本地开发默认）
    PG_SSLMODE = _env("PG_SSLMODE", "prefer")
    PG_CONNECT_TIMEOUT = _env_int("PG_CONNECT_TIMEOUT", 5)
    # 连接级时区：时间列本身是无时区 timestamp，靠它保证 LOCALTIMESTAMP
    # 与旧 MySQL DATETIME 的本地时间语义一致
    PG_TIMEZONE = _env("PG_TIMEZONE", "Asia/Shanghai")

    # ---------- PostgreSQL 连接池 ----------
    # 进程内连接池：min 预热、max 上限、timeout 为等待借出连接的最长秒数
    PG_POOL_MIN = _env_int("PG_POOL_MIN", 1)
    PG_POOL_MAX = _env_int("PG_POOL_MAX", 10)
    PG_POOL_TIMEOUT = _env_int("PG_POOL_TIMEOUT", 5)
    PG_POOL_MAX_IDLE = _env_int("PG_POOL_MAX_IDLE", 300)
    PG_POOL_MAX_LIFETIME = _env_int("PG_POOL_MAX_LIFETIME", 3600)

    # ---------- Redis（登录会话） ----------
    REDIS_URL = _env("REDIS_URL", "redis://127.0.0.1:6379/0")
    REDIS_TOKEN_PREFIX = _env("REDIS_TOKEN_PREFIX", "lsb:auth:token:")
    REDIS_CONNECT_TIMEOUT = _env_int("REDIS_CONNECT_TIMEOUT", 2)
    REDIS_SOCKET_TIMEOUT = _env_int("REDIS_SOCKET_TIMEOUT", 2)

    # ---------- JWT ----------
    JWT_SECRET = _env("JWT_SECRET", "ai-research-jwt-secret-32-bytes-minimum")
    JWT_EXPIRE_DAYS = _env_int("JWT_EXPIRE_DAYS", 7)
    GUEST_EXPIRE_HOURS = max(1, _env_int("GUEST_EXPIRE_HOURS", 24))
    GUEST_MAX_SESSIONS = max(1, _env_int("GUEST_MAX_SESSIONS", 10))
    GUEST_MAX_REQUESTS = max(1, _env_int("GUEST_MAX_REQUESTS", 30))
    GUEST_CREATIONS_PER_HOUR = max(1, _env_int("GUEST_CREATIONS_PER_HOUR", 10))
    GUEST_CLEANUP_INTERVAL_SECONDS = max(60, _env_int("GUEST_CLEANUP_INTERVAL_SECONDS", 3600))

    # ---------- 服务端口 ----------
    BACKEND_PORT = _env_int("BACKEND_PORT", 8124)
    MCP_SERVER_URL = _env("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp")

    # ---------- RAG 知识库（PostgreSQL + pgvector + BGE 本地模型） ----------
    # 1 = 启用（默认，功能完整）
    # 0 = 关闭：启动时不再 import torch / 不建向量表 / 不装配 cv_rag_search，
    #     也不注册 /api/rag/* 路由。常驻内存从约 2.5 GB 降到 1 GB 以内，
    #     适合 2C2G 这类小内存机器；代价是失去本地知识库检索能力。
    RAG_ENABLED = _env_bool("RAG_ENABLED", True)

    # ---------- MultiStepAgent 引擎（手写引擎，见 app/agent/） ----------
    # 独立温度：Agent 对格式稳定性要求高，低于 Chain 的 0.7
    AGENT_TEMPERATURE = _env_float("AGENT_TEMPERATURE", 0.2)
    # 单次运行最大步数（护栏，防止死循环烧额度）
    AGENT_MAX_STEPS = _env_int("AGENT_MAX_STEPS", 8)
    AGENT_MAX_TOKENS = _env_int("AGENT_MAX_TOKENS", 4096)
    AGENT_TIMEOUT = _env_int("AGENT_TIMEOUT", 120)
    # 每隔几步插入一次计划；0 表示关闭
    AGENT_PLANNING_INTERVAL = _env_int("AGENT_PLANNING_INTERVAL", 0)

    # ---------- 单次 run 的上下文预算 ----------
    # 观测掩码：把「较早的」observation 正文换成占位符（只改渲染，不删步骤）。
    # 这是成本最低、收益最大的一层：每步只重发最近 N 步的完整观测。
    AGENT_OBS_MASKING = _env_bool("AGENT_OBS_MASKING", True)
    # 最近几步的观测保持完整（0 = 除错误/最终答案外全掩码，用于超窗紧急降级）
    AGENT_OBS_KEEP_LAST = _env_int("AGENT_OBS_KEEP_LAST", 2)
    # 单步观测的字符上限（P1）；工具可用 max_observation_chars 单独覆盖
    AGENT_OBS_MAX_CHARS = _env_int("AGENT_OBS_MAX_CHARS", 12000)
    # 模型上下文窗口（token），仅用于「压缩触发」与日志里的占用率估算
    AGENT_CONTEXT_WINDOW = _env_int("AGENT_CONTEXT_WINDOW", 64000)

    # ---------- LLM 压缩（P2，默认关闭） ----------
    # 开启后：当「掩码后的 prompt」仍超过窗口的 TRIGGER 比例时，
    # 把较早的步骤压成一段摘要（一次模型调用），原始步骤仍保留在 memory/trace 里。
    AGENT_COMPACT = _env_bool("AGENT_COMPACT", False)
    AGENT_COMPACT_TRIGGER = _env_float("AGENT_COMPACT_TRIGGER", 0.7)
    # 连续失败几次后彻底放弃压缩（断路器，避免每步都白烧一次调用）
    AGENT_COMPACT_MAX_FAILURES = _env_int("AGENT_COMPACT_MAX_FAILURES", 2)

    # ---------- managed agents（深度=1 的子 Agent 委派） ----------
    # 是否允许主 Agent 把任务委派给子 Agent（关闭后所有工具都留在主 Agent）
    AGENT_MANAGED_AGENTS = _env_bool("AGENT_MANAGED_AGENTS", True)
    # 一次运行最多委派几次 / 每个子 Agent 最多几步 / 整轮委派的总墙钟（秒）
    AGENT_DELEGATION_MAX = _env_int("AGENT_DELEGATION_MAX", 2)
    AGENT_DELEGATION_STEPS = _env_int("AGENT_DELEGATION_STEPS", 3)
    AGENT_DELEGATION_TIMEOUT = _env_int("AGENT_DELEGATION_TIMEOUT", 90)

    # ---------- CodeAgent 的代码执行 ----------
    # 是否允许 code 引擎运行（关闭后 /api/ai/engine/chat?engine=code 会返回 403）
    AGENT_CODE_EXEC = _env_bool("AGENT_CODE_EXEC", True)
    # 单步代码执行超时（秒）
    AGENT_CODE_TIMEOUT = _env_int("AGENT_CODE_TIMEOUT", 15)
    # 额外允许 import 的模块（逗号分隔，例如 numpy,pandas；危险模块会被强制过滤）
    AGENT_CODE_IMPORTS = [
        module.strip()
        for module in _env("AGENT_CODE_IMPORTS", "").split(",")
        if module.strip()
    ]

    # ---------- 工具并发（仅 tool_calling 引擎与它的检索子 Agent） ----------
    # 同一轮里模型给出多个 tool_calls 时是否并行执行。
    # 默认关闭：并发会改变 [STEP] 事件的到达顺序（按完成顺序而不是调用顺序），
    # 先按开关灰度，验证收益与稳定性后再默认打开。
    AGENT_PARALLEL_TOOLS = _env_bool("AGENT_PARALLEL_TOOLS", False)
    # 单轮最多同时跑几个工具（上限，防止「请求数 × 工具数」把线程打爆）
    AGENT_PARALLEL_MAX = _env_int("AGENT_PARALLEL_MAX", 3)

    # ---------- 日志 ----------
    # 控制台等级：DEBUG / INFO / SUCCESS / WARNING / ERROR / CRITICAL
    LOG_LEVEL = _env("LOG_LEVEL", "INFO")
    # 是否写文件（logs/backend.log 全量 + logs/error.log 仅 WARNING 以上）
    LOG_TO_FILE = _env("LOG_TO_FILE", "1") not in ("0", "false", "False", "")
    # 日志目录，默认 backend/logs
    LOG_DIR = _env("LOG_DIR", "") or os.path.join(_BACKEND_DIR, "logs")
    # 是否打印请求/响应体摘要（生产建议关闭；只影响摘要打印，不影响正文脱敏逻辑）
    LOG_REQUEST_BODY = _env("LOG_REQUEST_BODY", "1") not in ("0", "false", "False", "")

    # ---------- 路径 ----------
    BACKEND_DIR = _BACKEND_DIR
    DOCUMENTS_DIR = os.path.join(_BACKEND_DIR, "documents")
    SKILLS_DIR = os.path.join(_BACKEND_DIR, "skills")

    @classmethod
    def pg_kwargs(cls) -> dict:
        """供 psycopg.connect(**kwargs) 直接展开使用的连接参数。"""
        return {
            "host": cls.PG_HOST,
            "port": cls.PG_PORT,
            "user": cls.PG_USER,
            "password": cls.PG_PASSWORD,
            "dbname": cls.PG_DB,
            "sslmode": cls.PG_SSLMODE,
            "connect_timeout": cls.PG_CONNECT_TIMEOUT,
            "application_name": "lsb-agent",
            "options": f"-c TimeZone={cls.PG_TIMEZONE}",
        }

    @classmethod
    def pg_conninfo(cls) -> str:
        """把 pg_kwargs 转成 libpq DSN，供 psycopg_pool.ConnectionPool 使用。"""
        from psycopg.conninfo import make_conninfo

        return make_conninfo(**cls.pg_kwargs())

    @classmethod
    def check(cls) -> list:
        """启动前自检，返回配置问题列表（空列表表示配置完整）。"""
        problems = []
        if not cls.DEEPSEEK_API_KEY:
            problems.append("DEEPSEEK_API_KEY 未配置，LLM 调用会失败（请在 .env 中填写）")
        if not cls.PG_PASSWORD:
            problems.append("PG_PASSWORD 为空，若数据库已设密码请检查 .env")
        if cls.PG_POOL_MIN < 0 or cls.PG_POOL_MAX < cls.PG_POOL_MIN:
            problems.append("PG_POOL_MIN / PG_POOL_MAX 配置不合法")
        if not cls.RAG_ENABLED:
            problems.append(
                "RAG_ENABLED=0：本地知识库已关闭（不加载向量模型，"
                "cv_rag_search 与 /api/rag/* 不可用）。这是小内存部署的预期行为。"
            )
        return problems
