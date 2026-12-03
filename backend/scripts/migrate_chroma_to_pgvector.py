"""
Chroma → PostgreSQL pgvector 向量迁移脚本
=========================================
把 Chroma 里的切片向量迁到 `rag_chunks.embedding vector(512)`。

两种模式：
  - 默认：从 PostgreSQL 的切片正文重新生成 embedding（推荐，验证文本与向量对齐）
  - --copy：直接复制 Chroma 中的原始向量（最快，需确认模型/正文一致）

流程：
  1. 校验 pgvector 扩展与 rag_chunks 数据
  2. 生成 / 读取 99 条 512 维向量
  3. 单事务回填 embedding 列
  4. 设置 NOT NULL、建 HNSW 余弦索引、写 rag_index_meta
  5. 输出数量、维度、与 Chroma 的余弦一致性报告

用法（项目根目录）：
    python backend/scripts/migrate_chroma_to_pgvector.py --dry-run
    python backend/scripts/migrate_chroma_to_pgvector.py
    python backend/scripts/migrate_chroma_to_pgvector.py --copy
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
_LOCAL_PYLIB = PROJECT_DIR / ".pg" / "pylib"
if _LOCAL_PYLIB.is_dir():
    sys.path.insert(0, str(_LOCAL_PYLIB))

import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from app.config import Config  # noqa: E402

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
VECTOR_DIM = 512


def pg_connect():
    return psycopg.connect(**Config.pg_kwargs(), row_factory=dict_row)


def vector_literal(values) -> str:
    """把向量转成 pgvector 文本字面量。"""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def cosine(a, b) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    return dot / (na * nb) if na and nb else 0.0


def load_chunks(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT doc_name, chunk_index, content
            FROM rag_chunks
            ORDER BY doc_name, chunk_index
        """)
        rows = cur.fetchall()
    return rows


def load_chroma(chroma_dir: Path, expected: dict):
    """
    读取 Chroma 集合，返回 {(doc_name, chunk_index): vector}。
    读不到时返回 None（只影响一致性报告，不影响 re-embed 迁移）。
    """
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        col = client.get_collection("lsb_rag_documents")
        data = col.get(include=["embeddings", "documents"])
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] 无法读取 Chroma，跳过向量对比: {exc}")
        return None

    vectors = {}
    for cid, emb, doc in zip(data["ids"], data["embeddings"], data["documents"]):
        if cid == "__index_meta__::0":
            continue
        name, _, idx = cid.rpartition("::")
        key = (name, int(idx))
        if key in expected:
            vectors[key] = ([float(x) for x in emb], doc or "")
    return vectors


def main():
    parser = argparse.ArgumentParser(description="Chroma → pgvector 向量迁移")
    parser.add_argument("--dry-run", action="store_true", help="只检查，不写数据库")
    parser.add_argument("--copy", action="store_true", help="复制 Chroma 原始向量，不重新 embedding")
    parser.add_argument(
        "--chroma-dir",
        default=str(PROJECT_DIR / ".pg" / "chroma_db"),
        help="Chroma 持久化目录（默认 .pg/chroma_db）",
    )
    parser.add_argument(
        "--report",
        default=str(PROJECT_DIR / ".pg" / "pgvector_migration_report.json"),
    )
    args = parser.parse_args()

    print("=" * 62)
    print("Chroma → PostgreSQL pgvector 迁移")
    print(f"目标库: {Config.PG_USER}@{Config.PG_HOST}:{Config.PG_PORT}/{Config.PG_DB}")
    print(f"模式  : {'复制 Chroma 向量' if args.copy else '从正文重新 embedding'}")
    print("=" * 62)

    conn = pg_connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            row = cur.fetchone()
            if not row:
                print("[FAIL] 未安装 pgvector 扩展，请先执行 CREATE EXTENSION vector")
                return 1
            print(f"[1/5] pgvector 版本: {row['extversion']}")

        chunks = load_chunks(conn)
        print(f"[2/5] rag_chunks: {len(chunks)} 条")
        if not chunks:
            print("[FAIL] rag_chunks 为空，无法迁移")
            return 1

        keys = [(r["doc_name"], r["chunk_index"]) for r in chunks]
        if len(keys) != len(set(keys)):
            print("[FAIL] rag_chunks 存在重复 (doc_name, chunk_index)")
            return 1
        if any(not (r["content"] or "").strip() for r in chunks):
            print("[FAIL] 存在空切片正文")
            return 1

        expected = {(r["doc_name"], r["chunk_index"]): r["content"] for r in chunks}
        chroma = load_chroma(Path(args.chroma_dir), expected)
        if chroma is not None:
            missing = set(expected) - set(chroma)
            extra = set(chroma) - set(expected)
            mismatch = [k for k in set(expected) & set(chroma)
                        if (expected[k] or "") != (chroma[k][1] or "")]
            print(f"      Chroma: {len(chroma)} 条 / 缺失 {len(missing)} / 多余 {len(extra)} / 正文不一致 {len(mismatch)}")
            if missing or extra or mismatch:
                print("[FAIL] Chroma 与 rag_chunks 无法一一对应")
                return 1

        if args.dry_run:
            print("[dry-run] 检查通过，未写数据库")
            return 0

        # ---- 生成或复制向量 ----
        if args.copy:
            if chroma is None:
                print("[FAIL] --copy 需要可读的 Chroma 数据")
                return 1
            vectors = [chroma[(r["doc_name"], r["chunk_index"])][0] for r in chunks]
        else:
            print(f"[3/5] 加载 embedding 模型 {EMBEDDING_MODEL} ...")
            from langchain_huggingface import HuggingFaceEmbeddings

            embedder = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            print(f"      正在为 {len(chunks)} 条切片生成向量 ...")
            vectors = embedder.embed_documents([r["content"] for r in chunks])
            vectors = [[float(x) for x in v] for v in vectors]
            print(f"[3/5] 向量生成完成: {len(vectors)} 条")

        for v in vectors:
            if len(v) != VECTOR_DIM:
                print(f"[FAIL] 向量维度 {len(v)} != {VECTOR_DIM}")
                return 1

        # ---- 与 Chroma 的一致性报告 ----
        similarities = []
        if chroma is not None:
            for row, v in zip(chunks, vectors):
                key = (row["doc_name"], row["chunk_index"])
                similarities.append(cosine(v, chroma[key][0]))
            if similarities:
                print(f"      与 Chroma 余弦: min={min(similarities):.6f} "
                      f"mean={sum(similarities)/len(similarities):.6f}")

        # ---- 回填 ----
        print("[4/5] 回填 embedding ...")
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE rag_chunks SET embedding=%s::vector "
                "WHERE doc_name=%s AND chunk_index=%s",
                [
                    (vector_literal(v), row["doc_name"], row["chunk_index"])
                    for row, v in zip(chunks, vectors)
                ],
            )
            cur.execute(
                "ALTER TABLE rag_chunks ALTER COLUMN embedding SET NOT NULL"
            )
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
                ON rag_chunks USING hnsw (embedding vector_cosine_ops)
            """)
            cur.execute("""
                INSERT INTO rag_index_meta
                    (id, embedding_model, dimension, chunk_count, updated_at)
                VALUES (1, %s, %s, %s, LOCALTIMESTAMP(0))
                ON CONFLICT (id) DO UPDATE SET
                    embedding_model = EXCLUDED.embedding_model,
                    dimension = EXCLUDED.dimension,
                    chunk_count = EXCLUDED.chunk_count,
                    updated_at = LOCALTIMESTAMP(0)
            """, (EMBEDDING_MODEL, VECTOR_DIM, len(chunks)))
        conn.commit()
        print("      写入完成")

        # ---- 校验 ----
        print("[5/5] 迁移后校验 ...")
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) AS total,
                       COUNT(embedding) AS embedded,
                       MIN(vector_dims(embedding)) AS min_dim,
                       MAX(vector_dims(embedding)) AS max_dim
                FROM rag_chunks
            """)
            stats = cur.fetchone()
            cur.execute("SELECT * FROM rag_index_meta WHERE id=1")
            meta = cur.fetchone()

        print(f"      总量={stats['total']} 非空={stats['embedded']} "
              f"维度={stats['min_dim']}~{stats['max_dim']}")
        print(f"      标记: model={meta['embedding_model']} dim={meta['dimension']} "
              f"chunks={meta['chunk_count']}")

        report = {
            "mode": "copy" if args.copy else "reembed",
            "embedding_model": EMBEDDING_MODEL,
            "dimension": VECTOR_DIM,
            "chunks": len(chunks),
            "embedded": stats["embedded"],
            "chroma_compared": len(similarities),
            "cosine_min": min(similarities) if similarities else None,
            "cosine_mean": (sum(similarities) / len(similarities)) if similarities else None,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"      报告: {args.report}")

        ok = (
            stats["total"] == len(chunks)
            and stats["embedded"] == stats["total"]
            and stats["min_dim"] == VECTOR_DIM
            and stats["max_dim"] == VECTOR_DIM
            and meta["chunk_count"] == len(chunks)
        )
        if not ok:
            print("[FAIL] 校验未通过")
            return 1

        print("=" * 62)
        print("迁移完成：rag_chunks.embedding 已全部就绪")
        print("=" * 62)
        return 0
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
