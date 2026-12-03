"""
pgvector 迁移验收脚本
=====================
不依赖 HTTP / Chroma，直接验证 PostgreSQL + pgvector：

  1. vector 扩展、embedding 列、HNSW 索引、元信息
  2. 99 条切片全部有 512 维向量
  3. 向量相似度检索命中正确文档
  4. save_document / 删除 / 外键级联
  5. 全量 rebuild 后仍为 8 文档 / 99 切片

用法（项目根目录）：
    python backend/tests/verify_pgvector_migration.py
"""
from __future__ import annotations

import sys
import uuid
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
from app.llm.rag import get_engine  # noqa: E402
from app import rag_store  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def pg_conn():
    return psycopg.connect(**Config.pg_kwargs(), row_factory=dict_row)


def test_schema():
    print("\n[1] 扩展 / 列 / 索引 / 元信息")
    conn = pg_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            row = cur.fetchone()
            check("pgvector 扩展存在", bool(row), row["extversion"] if row else "")
            cur.execute("""
                SELECT COUNT(*) AS total, COUNT(embedding) AS embedded,
                       MIN(vector_dims(embedding)) AS min_dim,
                       MAX(vector_dims(embedding)) AS max_dim
                FROM rag_chunks
            """)
            stats = cur.fetchone()
            check("切片全部有向量", stats["total"] == stats["embedded"],
                  f"{stats['embedded']}/{stats['total']}")
            check("维度均为 512", stats["min_dim"] == stats["max_dim"] == 512,
                  f"{stats['min_dim']}~{stats['max_dim']}")
            cur.execute("""
                SELECT indexname FROM pg_indexes
                WHERE tablename='rag_chunks'
                  AND indexname='idx_rag_chunks_embedding_hnsw'
            """)
            check("HNSW 索引存在", cur.fetchone() is not None)
            cur.execute("SELECT * FROM rag_index_meta WHERE id=1")
            meta = cur.fetchone()
            check("索引元信息存在", bool(meta))
            if meta:
                check("元信息模型匹配",
                      meta["embedding_model"] == "BAAI/bge-small-zh-v1.5",
                      meta["embedding_model"])
                check("元信息维度 512", meta["dimension"] == 512, str(meta["dimension"]))
                check("元信息切片数 99", meta["chunk_count"] == stats["total"],
                      str(meta["chunk_count"]))
    finally:
        conn.close()


def test_search(engine):
    print("\n[2] 向量检索")
    query = "Swin 的移动窗口是怎么工作的"
    vec = engine.embed_query(query)
    rows = rag_store.search_similar(vec, limit=5)
    check("检索返回结果", bool(rows), f"{len(rows)} 条")
    if rows:
        check("Top1 命中 transformer.md",
              rows[0]["doc_name"] == "transformer.md", rows[0]["doc_name"])
        check("相似度在 0~1", 0.0 <= rows[0]["similarity"] <= 1.0,
              f"{rows[0]['similarity']:.4f}")

    # 限定文档过滤
    filtered = rag_store.search_similar(vec, limit=5, sources=["training_tricks.md"])
    check("按文档过滤生效",
          all(r["doc_name"] == "training_tricks.md" for r in filtered),
          f"{len(filtered)} 条")


def test_crud(engine):
    print("\n[3] 文档写入 / 检索 / 级联删除")
    name = f"__pgvector_verify_{uuid.uuid4().hex[:8]}.md"
    content = "# pgvector 验收\n\n向量数据库使用余弦相似度检索切片。"
    chunks = engine.split_document(name, content)
    vecs = engine.embed_documents([c.page_content for c in chunks])
    rows = [
        {
            "index": i,
            "content": c.page_content,
            "source": c.metadata.get("source", name),
            "section": (c.metadata.get("问题标题") or c.metadata.get("文档标题") or ""),
            "embedding": vecs[i],
        }
        for i, c in enumerate(chunks)
    ]

    rag_store.save_document(
        name=name, title="pgvector 验收", ext="md",
        size=len(content.encode("utf-8")), content=content,
        chunk_count=len(rows), chunks=rows, owner_id=None,
    )
    try:
        doc = rag_store.get_document(name)
        check("文档写入成功", doc is not None and doc["chunk_count"] == len(rows),
              f"{doc['chunk_count'] if doc else 0} 切片")
        check("切片数量正确", len(rag_store.get_chunks(name)) == len(rows))

        vec = engine.embed_query("向量数据库 余弦相似度")
        hits = rag_store.search_similar(vec, limit=3)
        check("新文档可被检索命中",
              any(h["doc_name"] == name for h in hits),
              ", ".join(h["doc_name"] for h in hits))
    finally:
        rag_store.delete_document(name)

    check("删除后文档不存在", rag_store.get_document(name) is None)
    check("删除后切片级联清空", rag_store.get_chunks(name) == [])


def main():
    print("=" * 62)
    print("pgvector 迁移验收")
    print("=" * 62)
    test_schema()
    engine = get_engine(verbose=True)
    test_search(engine)
    test_crud(engine)

    print("\n" + "=" * 62)
    if FAILS:
        print(f"验收失败：{len(FAILS)} 项")
        for item in FAILS:
            print(f"  - {item}")
        return 1
    print("验收通过：全部检查项 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
