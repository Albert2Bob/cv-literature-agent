"""
PostgreSQL 连接层（连接池）
===========================
所有持久化模块统一从这里拿连接：

  auth.py / chat_history.py / rag_store.py
        ↓
  app.db.get_db()  → psycopg_pool.ConnectionPool
        ↓
  PostgreSQL 17 + pgvector

设计要点：
  - 连接池使用 psycopg_pool；业务代码仍然写 `conn.close()`，
    实际是“回滚未提交事务 + 归还连接”，不是断开；
    现有 40+ 个调用点无需改写。
  - 为什么用轻量 wrapper 而不是 close_returns：
    close_returns 会对每个只读事务打印 “rolling back returned connection”
    WARNING；wrapper 在归还前显式 rollback，既保持事务干净，又不刷日志。
  - 事务语义保持不变：业务代码显式 commit / rollback；
    归还时 rollback 只清理未提交的只读事务或异常事务。
  - row_factory=dict_row，业务代码继续使用 row["col"] / row.get("col")。
  - 连接级设置 TimeZone（默认 Asia/Shanghai）。时间列使用无时区
    timestamp(0)，配合 LOCALTIMESTAMP(0)，与旧 MySQL DATETIME 的
    「本地墙钟时间 + 秒级精度」保持一致。
"""
from __future__ import annotations

import atexit
import logging
import threading

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Config

log = logging.getLogger("app.db")

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()


class PooledConnection:
    """
    连接池借出连接的轻量代理。

    只代理业务代码需要的属性（cursor / commit / rollback / info / ...）；
    `close()` 先回滚未提交事务，再把连接还给池，保证下一个请求拿到干净连接。
    """

    def __init__(self, conn, pool: ConnectionPool):
        self._conn = conn
        self._pool = pool
        self._returned = False

    def close(self) -> None:
        if self._returned:
            return
        self._returned = True

        # 只读查询也会让 psycopg 进入 INTRANS；先 rollback 再归还，
        # 避免池子对每个只读请求打 WARNING。
        try:
            if not self._conn.closed:
                self._conn.rollback()
        except Exception:  # noqa: BLE001 - 连接已坏时交给池子丢弃
            pass

        try:
            self._pool.putconn(self._conn)
        except Exception:  # noqa: BLE001 - close 不应掩盖业务异常
            log.exception("归还 PostgreSQL 连接失败")

    @property
    def closed(self) -> bool:
        return self._returned or self._conn.closed

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _get_pool() -> ConnectionPool:
    """懒加载进程内连接池；首次请求时创建，避免 import 阶段连库。"""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                pool = ConnectionPool(
                    conninfo=Config.pg_conninfo(),
                    min_size=Config.PG_POOL_MIN,
                    max_size=Config.PG_POOL_MAX,
                    timeout=Config.PG_POOL_TIMEOUT,
                    max_idle=Config.PG_POOL_MAX_IDLE,
                    max_lifetime=Config.PG_POOL_MAX_LIFETIME,
                    kwargs={"row_factory": dict_row},
                    name="lsb-agent",
                    open=False,
                )
                pool.open(wait=False)
                atexit.register(_close_pool)
                _pool = pool
    return _pool


def _close_pool() -> None:
    """进程退出 / 测试结束时关闭连接池。"""
    global _pool
    if _pool is not None:
        try:
            _pool.close(timeout=5)
        except Exception:  # noqa: BLE001 - 退出阶段不再抛异常
            pass
        finally:
            _pool = None


def get_db(**overrides):
    """
    获取一个 PostgreSQL 连接（池化）。

    默认从连接池借出，调用方仍然用 `conn.close()` 归还。
    `overrides` 仅给迁移 / 验收脚本一次性使用，走独立连接、真正关闭。
    """
    if overrides:
        kwargs = Config.pg_kwargs()
        kwargs.update(overrides)
        return psycopg.connect(**kwargs, row_factory=dict_row)

    pool = _get_pool()
    conn = pool.getconn(timeout=Config.PG_POOL_TIMEOUT)
    return PooledConnection(conn, pool)


def get_pool_stats() -> dict:
    """测试 / 运维用：查看连接池大小、空闲数、等待数。"""
    return _get_pool().get_stats()


def ensure_updated_at_function(cur) -> None:
    """
    确保 set_updated_at() 触发器函数存在（幂等）。

    与 MySQL 的 ON UPDATE CURRENT_TIMESTAMP 对齐：
    只有行内容实际变化时才刷新 updated_at；值没变就不动时间戳。
    """
    cur.execute("""
        CREATE OR REPLACE FUNCTION set_updated_at()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            IF NEW IS DISTINCT FROM OLD THEN
                NEW.updated_at := LOCALTIMESTAMP(0);
            END IF;
            RETURN NEW;
        END;
        $$;
    """)


def ensure_updated_at_trigger(cur, table: str, trigger: str) -> None:
    """
    为指定表挂上 BEFORE UPDATE 触发器（幂等）。

    注意：table / trigger 只传本模块内部的固定常量，不接受外部输入，
    避免标识符拼接风险。
    """
    cur.execute(f"DROP TRIGGER IF EXISTS {trigger} ON {table}")
    cur.execute(
        f"CREATE TRIGGER {trigger} BEFORE UPDATE ON {table} "
        f"FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
    )
