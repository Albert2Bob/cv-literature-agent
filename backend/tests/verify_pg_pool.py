"""
psycopg_pool 连接池验收
=======================
验证：
  1. 池参数（min/max）与连接复用：连续请求复用同一 backend PID
  2. 顺序借还 100 次不泄漏
  3. 20 线程并发查询不超池上限、无等待堆积
  4. 未提交事务在 close() 时自动回滚
  5. 正常 commit 的数据可见

用法（项目根目录）：
    python backend/tests/verify_pg_pool.py
"""
from __future__ import annotations

import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.db import get_db, get_pool_stats  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def query_one(sql="SELECT 1 AS n", params=()):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()
    finally:
        conn.close()


def backend_pid():
    return query_one("SELECT pg_backend_pid() AS pid")["pid"]


def test_reuse_and_stats():
    print("\n[1] 池参数与连接复用")
    stats = get_pool_stats()
    check("pool_min=1", stats["pool_min"] == 1, str(stats["pool_min"]))
    check("pool_max=10", stats["pool_max"] == 10, str(stats["pool_max"]))
    check("pool_size <= max", stats["pool_size"] <= stats["pool_max"],
          f"{stats['pool_size']}/{stats['pool_max']}")

    # 预热后连续请求应复用同一 backend PID
    query_one()
    pids = [backend_pid() for _ in range(5)]
    check("连续请求复用连接", len(set(pids)) == 1, f"pids={sorted(set(pids))}")


def test_sequential():
    print("\n[2] 顺序借还 100 次")
    for i in range(100):
        row = query_one("SELECT %s::int AS n", (i,))
        if row["n"] != i:
            check("顺序请求结果正确", False, f"i={i} got={row['n']}")
            return
    stats = get_pool_stats()
    check("顺序请求结果正确", True)
    check("无连接泄漏", stats["pool_available"] >= 1,
          f"available={stats['pool_available']}")
    check("无请求等待", stats["requests_waiting"] == 0,
          str(stats["requests_waiting"]))


def test_concurrent():
    print("\n[3] 20 线程并发查询")
    errors = []
    lock = threading.Lock()

    def worker(_):
        try:
            for _ in range(10):
                query_one("SELECT pg_sleep(0.002), pg_backend_pid() AS pid")
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(repr(exc))

    with ThreadPoolExecutor(max_workers=20) as executor:
        list(executor.map(worker, range(20)))

    check("并发查询无异常", not errors, f"{len(errors)} 个异常")
    stats = get_pool_stats()
    check("并发后池未超上限", stats["pool_size"] <= stats["pool_max"],
          f"{stats['pool_size']}/{stats['pool_max']}")
    check("并发后无等待请求", stats["requests_waiting"] == 0,
          str(stats["requests_waiting"]))


def test_rollback():
    print("\n[4] 未提交事务自动回滚")
    username = f"PoolRollback_{uuid.uuid4().hex[:8]}"
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, nickname, password) "
                "VALUES (%s, '连接池回滚', 'x')",
                (username,),
            )
        # 故意不 commit，直接 close
    finally:
        conn.close()

    found = query_one(
        "SELECT id FROM users WHERE username=%s", (username,)
    )
    check("未提交数据不可见", found is None)

    # 正常提交 + 清理
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, nickname, password) "
                "VALUES (%s, '连接池提交', 'x') RETURNING id",
                (username,),
            )
            uid = cur.fetchone()["id"]
        conn.commit()
    finally:
        conn.close()

    found = query_one("SELECT id FROM users WHERE id=%s", (uid,))
    check("commit 后数据可见", bool(found) and found["id"] == uid)

    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE id=%s", (uid,))
        conn.commit()
    finally:
        conn.close()
    check("测试数据已清理", query_one("SELECT id FROM users WHERE id=%s", (uid,)) is None)


def main():
    print("=" * 62)
    print("psycopg_pool 连接池验收")
    print("=" * 62)
    test_reuse_and_stats()
    test_sequential()
    test_concurrent()
    test_rollback()

    print("\n" + "=" * 62)
    if FAILS:
        print(f"验收失败：{len(FAILS)} 项")
        for item in FAILS:
            print(f"  - {item}")
        return 1
    print("验收通过：全部检查项 OK")
    print("最终池状态:", get_pool_stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
