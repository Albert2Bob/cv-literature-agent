"""
MySQL → PostgreSQL 一次性数据迁移脚本
====================================
把旧 MySQL 的 6 张业务表完整搬到 PostgreSQL：

  users → sessions → chat_messages → chat_summaries
        → rag_documents → rag_chunks

特性：
  - 源库只读：REPEATABLE READ + CONSISTENT SNAPSHOT，迁移期间后端应停机
  - 保留原 id：插入时显式带上 id，随后按源表 AUTO_INCREMENT 校准 identity 序列
  - 单事务写入：任一行失败整体回滚，不会留下半套数据
  - 迁移前后校验：行数、内容 SHA-256、外键、大小写唯一键、NUL 字符
  - 默认拒绝写入非空目标库；--truncate 才清空重来

用法（在项目根目录执行）：
    python backend/scripts/migrate_mysql_to_pg.py --dry-run
    python backend/scripts/migrate_mysql_to_pg.py
    python backend/scripts/migrate_mysql_to_pg.py --truncate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
# 本机沙箱/受限环境可能把依赖装在 .pg/pylib，存在则优先使用
_LOCAL_PYLIB = PROJECT_DIR / ".pg" / "pylib"
if _LOCAL_PYLIB.is_dir():
    sys.path.insert(0, str(_LOCAL_PYLIB))

import pymysql  # noqa: E402
import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from app.auth import init_db  # noqa: E402
from app.chat_history import init_tables  # noqa: E402
from app.config import Config  # noqa: E402
from app.rag_store import init_rag_tables  # noqa: E402


# ── 表定义（列顺序即插入顺序） ────────────────────────────────────────
TABLES = [
    ("users", ["id", "username", "nickname", "password", "created_at"]),
    ("sessions", ["id", "user_id", "session_id", "chat_type", "title",
                  "created_at", "updated_at"]),
    ("chat_messages", ["id", "session_id", "role", "content", "msg_order",
                       "created_at"]),
    ("chat_summaries", ["id", "session_id", "summary", "updated_at"]),
    ("rag_documents", ["id", "name", "title", "extension", "size", "chunk_count",
                       "content", "content_hash", "status", "error_msg",
                       "owner_id", "created_at", "updated_at"]),
    ("rag_chunks", ["id", "doc_name", "chunk_index", "content", "source",
                    "section", "char_count", "created_at"]),
]

# 这些列需要做 NUL 字符检查（PostgreSQL text 不接受 \x00）
TEXT_COLUMNS = {
    "users": ["username", "nickname", "password"],
    "sessions": ["session_id", "chat_type", "title"],
    "chat_messages": ["session_id", "role", "content"],
    "chat_summaries": ["session_id", "summary"],
    "rag_documents": ["name", "title", "extension", "content", "content_hash",
                      "status", "error_msg"],
    "rag_chunks": ["doc_name", "content", "source", "section"],
}


# ── 连接 ──────────────────────────────────────────────────────────────

def mysql_connect():
    """连接旧 MySQL（只读使用）。"""
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DB", "lsb_agent_db"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
    )


def pg_connect():
    """连接目标 PostgreSQL。"""
    return psycopg.connect(**Config.pg_kwargs(), row_factory=dict_row)


# ── 读源库 ────────────────────────────────────────────────────────────

def read_mysql_snapshot(conn):
    """
    在一个一致性快照里读出全部表。

    数据量很小（本次约 400 行），直接读进内存；这样能保证源库在迁移
    过程中即使还有零星写入，也不会出现跨表引用不一致。
    """
    data = {}
    auto_increment = {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT TABLE_NAME AS table_name, AUTO_INCREMENT AS auto_increment "
            "FROM information_schema.tables WHERE table_schema=%s",
            (os.getenv("MYSQL_DB", "lsb_agent_db"),),
        )
        for row in cur.fetchall():
            auto_increment[row["table_name"]] = int(row["auto_increment"] or 0)

        cur.execute("SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cur.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
        for table, columns in TABLES:
            cols = ", ".join(f"`{c}`" for c in columns)
            cur.execute(f"SELECT {cols} FROM `{table}` ORDER BY `id`")
            data[table] = cur.fetchall()
    conn.rollback()
    return data, auto_increment


# ── 校验 ──────────────────────────────────────────────────────────────

def _normalize(value):
    """把 datetime / Decimal 转成可稳定序列化的形式。"""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, Decimal)):
        return str(value)
    return value


def digest_rows(rows, columns):
    """对按 id 排序的行做内容哈希。"""
    hasher = hashlib.sha256()
    for row in rows:
        payload = [_normalize(row.get(c)) for c in columns]
        hasher.update(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        hasher.update(b"\n")
    return hasher.hexdigest()


def check_source_data(data):
    """迁移前的数据质量检查，返回问题列表。"""
    problems = []

    # 1) PostgreSQL text 不接受 NUL 字符
    for table, columns in TEXT_COLUMNS.items():
        for row in data[table]:
            for col in columns:
                value = row.get(col)
                if isinstance(value, str) and "\x00" in value:
                    problems.append(f"{table}.{col} id={row.get('id')} 含 NUL 字符")

    # 2) 外键孤儿
    session_ids = {row["session_id"] for row in data["sessions"]}
    for row in data["chat_messages"]:
        if row["session_id"] not in session_ids:
            problems.append(f"chat_messages id={row['id']} 的 session_id 不存在")
    doc_names = {row["name"] for row in data["rag_documents"]}
    for row in data["rag_chunks"]:
        if row["doc_name"] not in doc_names:
            problems.append(f"rag_chunks id={row['id']} 的 doc_name 不存在")

    # 3) 同一会话内 msg_order 不可重复（目标库有唯一索引）
    seen = set()
    for row in data["chat_messages"]:
        key = (row["session_id"], row["msg_order"])
        if key in seen:
            problems.append(f"chat_messages 重复 msg_order: {key}")
        seen.add(key)

    # 4) 用户名 / 文档名在 MySQL 里是大小写不敏感唯一
    for table, column in (("users", "username"), ("rag_documents", "name")):
        seen_lower = {}
        for row in data[table]:
            key = (row[column] or "").lower()
            if key in seen_lower:
                problems.append(
                    f"{table}.{column} 大小写冲突: "
                    f"{seen_lower[key]!r} / {row[column]!r}"
                )
            seen_lower[key] = row[column]

    return problems


def check_target_empty(pg_conn):
    """返回目标库各表行数。"""
    counts = {}
    with pg_conn.cursor() as cur:
        for table, _ in TABLES:
            cur.execute(f"SELECT COUNT(*) AS n FROM {table}")
            counts[table] = cur.fetchone()["n"]
    return counts


# ── 写入 ──────────────────────────────────────────────────────────────

def load_into_pg(pg_conn, data, auto_increment, truncate=False):
    """在单事务内按外键顺序写入，并校准 identity 序列。"""
    counts = check_target_empty(pg_conn)
    non_empty = {k: v for k, v in counts.items() if v}
    if non_empty and not truncate:
        raise RuntimeError(
            "目标库非空，拒绝重复写入：" + ", ".join(f"{k}={v}" for k, v in non_empty.items())
            + "；如需清空重来请加 --truncate"
        )

    if truncate:
        with pg_conn.cursor() as cur:
            cur.execute(
                "TRUNCATE TABLE rag_chunks, rag_documents, chat_summaries, "
                "chat_messages, sessions, users RESTART IDENTITY CASCADE"
            )
        print("  已清空目标库 6 张表（与后续写入同一事务，失败会整体回滚）")

    try:
        with pg_conn.cursor() as cur:
            for table, columns in TABLES:
                rows = data[table]
                if not rows:
                    print(f"  {table:<16} 0 行")
                    continue
                col_sql = ", ".join(columns)
                placeholders = ", ".join(["%s"] * len(columns))
                values = [tuple(row[c] for c in columns) for row in rows]
                cur.executemany(
                    f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders})",
                    values,
                )
                print(f"  {table:<16} {len(rows)} 行")

            # 序列校准：优先沿用 MySQL 的 AUTO_INCREMENT，避免新数据主键撞车
            for table, _ in TABLES:
                cur.execute("SELECT pg_get_serial_sequence(%s, 'id') AS seq", (table,))
                seq = cur.fetchone()["seq"]
                max_id = max((row["id"] for row in data[table]), default=0)
                source_next = auto_increment.get(table) or 0
                next_id = max(max_id + 1, source_next, 1)
                cur.execute("SELECT setval(%s::regclass, %s, false)", (seq, next_id))
                print(f"  {table:<16} 序列下一个 id = {next_id}")

        pg_conn.commit()
    except Exception:
        pg_conn.rollback()
        raise


# ── 迁移后校验 ────────────────────────────────────────────────────────

def read_pg_tables(pg_conn):
    """按 id 顺序读回目标库。"""
    data = {}
    with pg_conn.cursor() as cur:
        for table, columns in TABLES:
            cols = ", ".join(columns)
            cur.execute(f"SELECT {cols} FROM {table} ORDER BY id")
            data[table] = cur.fetchall()
    return data


def verify(source, target):
    """对比行数与内容哈希，并做外键检查。返回问题列表。"""
    problems = []
    report = []
    for table, columns in TABLES:
        source_rows = source[table]
        target_rows = target[table]
        source_digest = digest_rows(source_rows, columns)
        target_digest = digest_rows(target_rows, columns)
        ok = len(source_rows) == len(target_rows) and source_digest == target_digest
        report.append({
            "table": table,
            "source_rows": len(source_rows),
            "target_rows": len(target_rows),
            "source_digest": source_digest,
            "target_digest": target_digest,
            "ok": ok,
        })
        if not ok:
            problems.append(
                f"{table} 不一致：源 {len(source_rows)} 行 / 目标 {len(target_rows)} 行"
            )
    return problems, report


# ── 主流程 ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MySQL → PostgreSQL 数据迁移")
    parser.add_argument("--dry-run", action="store_true", help="只读取源库并检查，不写目标库")
    parser.add_argument("--truncate", action="store_true", help="清空目标库 6 张表后重迁")
    parser.add_argument(
        "--report",
        default=str(PROJECT_DIR / ".pg" / "migration_report.json"),
        help="校验报告输出路径",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("MySQL → PostgreSQL 数据迁移")
    print(f"源库  : {os.getenv('MYSQL_USER', 'root')}@"
          f"{os.getenv('MYSQL_HOST', '127.0.0.1')}:{os.getenv('MYSQL_PORT', '3306')}/"
          f"{os.getenv('MYSQL_DB', 'lsb_agent_db')}")
    print(f"目标库: {Config.PG_USER}@{Config.PG_HOST}:{Config.PG_PORT}/{Config.PG_DB}")
    print("=" * 60)

    print("[1/5] 读取 MySQL 一致性快照 ...")
    source_conn = mysql_connect()
    try:
        data, auto_increment = read_mysql_snapshot(source_conn)
    finally:
        source_conn.close()
    for table, _ in TABLES:
        print(f"  {table:<16} {len(data[table])} 行")

    print("[2/5] 源数据质量检查 ...")
    problems = check_source_data(data)
    if problems:
        print("  [FAIL] 发现以下问题，已中止：")
        for item in problems:
            print(f"    - {item}")
        return 1
    print("  OK：无 NUL / 无孤儿 / 无重复 msg_order / 无大小写冲突")

    if args.dry_run:
        print("[dry-run] 已完成源库检查与行数统计，未写入 PostgreSQL")
        return 0

    print("[3/5] 确保目标库 Schema ...")
    init_db()
    init_tables()
    init_rag_tables()
    print("  OK")

    print("[4/5] 单事务写入 PostgreSQL ...")
    target_conn = pg_connect()
    try:
        load_into_pg(target_conn, data, auto_increment, truncate=args.truncate)

        print("[5/5] 迁移后校验 ...")
        target = read_pg_tables(target_conn)
        problems, report = verify(data, target)
        for item in report:
            flag = "OK" if item["ok"] else "FAIL"
            print(
                f"  [{flag}] {item['table']:<16} "
                f"源 {item['source_rows']:>4} / 目标 {item['target_rows']:>4}  "
                f"{item['target_digest'][:12]}"
            )

        with target_conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) AS n
                FROM rag_chunks c
                LEFT JOIN rag_documents d ON d.name = c.doc_name
                WHERE d.id IS NULL
            """)
            orphan_chunks = cur.fetchone()["n"]
        if orphan_chunks:
            problems.append(f"rag_chunks 有 {orphan_chunks} 条孤儿记录")
        print(f"  外键孤儿切片: {orphan_chunks}")

        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "source": "mysql",
                    "target": "postgresql",
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "tables": report,
                    "orphan_chunks": orphan_chunks,
                    "ok": not problems,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  报告: {report_path}")
    finally:
        target_conn.close()

    if problems:
        print("[FAIL] 迁移校验未通过：")
        for item in problems:
            print(f"  - {item}")
        return 1

    print("=" * 60)
    print("迁移完成：6 张表行数与内容哈希全部一致")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
