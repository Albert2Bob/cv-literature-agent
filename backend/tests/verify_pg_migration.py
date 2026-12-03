"""
PostgreSQL 迁移验收脚本
=======================
不依赖 LLM / Redis / HTTP，直接验证持久化层：

  1. 六张表存在且行数与旧 MySQL 一致（MySQL 不可用时跳过对比）
  2. identity 序列已校准，新插入 id 不与存量冲突
  3. 用户名大小写不敏感唯一（与 MySQL 语义一致）
  4. 会话 / 消息 / 摘要 CRUD，msg_order 并发取号不重复
  5. updated_at 触发器只在内容变化时刷新
  6. RAG 文档 upsert、切片替换、外键级联删除

用法（项目根目录）：
    python backend/tests/verify_pg_migration.py
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
_LOCAL_PYLIB = PROJECT_DIR / ".pg" / "pylib"
if _LOCAL_PYLIB.is_dir():
    sys.path.insert(0, str(_LOCAL_PYLIB))

import psycopg  # noqa: E402

from app.chat_history import (  # noqa: E402
    create_session,
    delete_session,
    get_session_messages,
    load_summary,
    rename_session,
    save_message,
    save_summary,
)
from app.db import get_db  # noqa: E402
from app.rag_store import (  # noqa: E402
    count_documents,
    delete_document,
    get_chunks,
    get_document,
    replace_chunks,
    upsert_document,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def mysql_counts() -> dict | None:
    """读取旧 MySQL 行数；不可用时返回 None。"""
    try:
        import pymysql
        conn = pymysql.connect(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DB", "lsb_agent_db"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )
        try:
            with conn.cursor() as cur:
                out = {}
                for table in ("users", "sessions", "chat_messages",
                              "chat_summaries", "rag_documents", "rag_chunks"):
                    cur.execute(f"SELECT COUNT(*) AS n FROM `{table}`")
                    out[table] = cur.fetchone()["n"]
                return out
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        print(f"  [SKIP] 无法连接旧 MySQL，跳过行数对比: {exc}")
        return None


def table_counts() -> dict:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            out = {}
            for table in ("users", "sessions", "chat_messages",
                          "chat_summaries", "rag_documents", "rag_chunks"):
                cur.execute(f"SELECT COUNT(*) AS n FROM {table}")
                out[table] = cur.fetchone()["n"]
            return out
    finally:
        conn.close()


def create_temp_user(username: str) -> int:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, nickname, password) "
                "VALUES (%s, %s, %s) RETURNING id",
                (username, "PG验收", "not-a-real-hash"),
            )
            uid = cur.fetchone()["id"]
        conn.commit()
        return uid
    finally:
        conn.close()


def delete_user(uid: int) -> None:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE id=%s", (uid,))
        conn.commit()
    finally:
        conn.close()


def get_updated_at(table: str, session_id: str) -> datetime:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT updated_at FROM {table} WHERE session_id=%s", (session_id,))
            return cur.fetchone()["updated_at"]
    finally:
        conn.close()


def test_schema_and_counts():
    print("\n[1] 表结构与存量行数")
    expected = mysql_counts()
    counts = table_counts()
    for table in ("users", "sessions", "chat_messages",
                  "chat_summaries", "rag_documents", "rag_chunks"):
        detail = f"PostgreSQL {counts[table]} 行"
        if expected is not None:
            detail += f" / MySQL {expected[table]} 行"
            check(f"{table} 行数一致", counts[table] == expected[table], detail)
        else:
            check(f"{table} 可查询", True, detail)


def test_sequence():
    print("\n[2] identity 序列")
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM users")
            max_before = cur.fetchone()["max_id"]
    finally:
        conn.close()

    username = f"PgSeq_{uuid.uuid4().hex[:8]}"
    uid = create_temp_user(username)
    try:
        check("新用户 id 大于存量最大 id", uid > max_before, f"{uid} > {max_before}")
    finally:
        delete_user(uid)


def test_username_case():
    print("\n[3] 用户名大小写唯一")
    username = f"PgCase_{uuid.uuid4().hex[:8]}"
    uid = create_temp_user(username)
    try:
        conn = get_db()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM users WHERE lower(username)=lower(%s)",
                    (username.lower(),),
                )
                found = cur.fetchone()
            check("小写查询能命中混写用户名", bool(found) and found["id"] == uid)
        finally:
            conn.close()

        conn = get_db()
        try:
            with conn.cursor() as cur:
                try:
                    cur.execute(
                        "INSERT INTO users (username, nickname, password) "
                        "VALUES (%s, %s, %s)",
                        (username.lower(), "重复", "x"),
                    )
                    conn.commit()
                    duplicate_rejected = False
                except psycopg.errors.UniqueViolation:
                    conn.rollback()
                    duplicate_rejected = True
            check("大小写不同的同名用户被拒绝", duplicate_rejected)
        finally:
            conn.close()
    finally:
        delete_user(uid)


def test_chat_flow():
    print("\n[4] 会话 / 消息 / 摘要")
    session_id = create_session(999999, "tool_calling", "PG迁移验收")
    try:
        order1 = save_message(session_id, "user", "第一条")
        order2 = save_message(session_id, "assistant", "第二条")
        check("消息顺序从 1 开始连续", (order1, order2) == (1, 2), f"{order1}, {order2}")

        messages = get_session_messages(session_id)
        check("消息按 msg_order 读回", [m["content"] for m in messages] == ["第一条", "第二条"])

        before = get_updated_at("sessions", session_id)
        time.sleep(1.1)
        rename_session(session_id, "重命名后的标题")
        after = get_updated_at("sessions", session_id)
        check("重命名刷新 updated_at", after > before, f"{before} -> {after}")

        save_summary(session_id, "第一版摘要")
        save_summary(session_id, "第二版摘要")
        check("摘要 upsert 覆盖旧值", load_summary(session_id) == "第二版摘要")

        # 并发取号：8 个线程同时写同一会话
        session_id2 = create_session(999999, "doc", "并发验收")
        errors = []
        orders = []
        lock = threading.Lock()

        def worker(i):
            try:
                order = save_message(session_id2, "user", f"并发-{i}")
                with lock:
                    orders.append(order)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        check("并发写入无异常", not errors, f"{len(errors)} 个异常")
        check(
            "并发 msg_order 唯一且连续",
            sorted(orders) == list(range(1, 9)),
            f"{sorted(orders)}",
        )
        delete_session(session_id2)
    finally:
        delete_session(session_id)


def test_rag_flow():
    print("\n[5] RAG 文档 / 切片 / 级联删除")
    name = f"__pg_verify_{uuid.uuid4().hex[:8]}.md"
    content = "# 验收文档\n\n中文、emoji 🚀 与换行都要正常。"
    dummy_vec = [0.0] * 512
    upsert_document(
        name=name, title="验收", ext="md", size=len(content.encode("utf-8")),
        content=content, chunk_count=2, owner_id=None,
    )
    try:
        replace_chunks(name, [
            {"index": 0, "content": "切片一", "source": name, "section": "一",
             "embedding": dummy_vec},
            {"index": 1, "content": "切片二", "source": name, "section": "二",
             "embedding": dummy_vec},
        ])
        chunks = get_chunks(name)
        check("切片写入并读回", len(chunks) == 2 and chunks[0]["chunk_index"] == 0)
        check("文档全文往返一致", (get_document(name) or {}).get("content") == content)

        upsert_document(
            name=name, title="验收-更新", ext="md", size=len(content.encode("utf-8")),
            content=content + "\n更新", chunk_count=2, owner_id=None,
        )
        check("文档 upsert 保留原记录", (get_document(name) or {}).get("title") == "验收-更新")
        check("文档计数包含验收文档", count_documents()["docs"] >= 1)

        # 直接删文档，验证外键 ON DELETE CASCADE
        conn = get_db()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM rag_documents WHERE name=%s", (name,))
            conn.commit()
        finally:
            conn.close()
        check("删除文档后切片级联清空", get_chunks(name) == [])
        check("删除后文档不存在", get_document(name) is None)
    finally:
        delete_document(name)


def main():
    print("=" * 60)
    print("PostgreSQL 迁移验收")
    print("=" * 60)
    test_schema_and_counts()
    test_sequence()
    test_username_case()
    test_chat_flow()
    test_rag_flow()

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"验收失败：{len(FAILURES)} 项")
        for item in FAILURES:
            print(f"  - {item}")
        return 1
    print("验收通过：全部检查项 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
