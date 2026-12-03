"""
RAG 检索管道 —— PostgreSQL + pgvector + BM25 + Cross-Encoder 重排序
==================================================================
检索架构：

    用户查询
      → [向量检索 (pgvector + BGE) + BM25 关键词检索]   双路召回
      → 动态加权 RRF 融合
      → Cross-Encoder 重排序
      → 输出 Top-K 参考片段

  1. **文本与向量同库**：切片正文与 `embedding vector(512)` 都在
     `rag_chunks`，由 `app/rag_store.py` 统一读写，不再维护外部向量库。
  2. **per-document 增删**：只动某个文档的切片与向量，不做全量重建。
  3. **切分函数支持内存文本**：`split_text()` 可直接切分上传内容，
     不必先落盘成文件。

本文件只负责「文本 → 切片 → embedding → 相似度检索」，
持久化细节（事务、向量列、索引）由 app/rag_store.py 负责。
"""
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

# HuggingFace 镜像加速（模型已缓存在本地时不会触发下载）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from langchain.tools import tool
from langchain.text_splitter import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LCDocument
from langchain_huggingface import HuggingFaceEmbeddings

from app import rag_store
from app.config import Config
from app.logging_conf import get_logger, shorten

log = get_logger("llm.rag")

# ==============================
#  路径与常量配置
# ==============================
BACKEND_DIR = Config.BACKEND_DIR
DOCUMENTS_DIR = Config.DOCUMENTS_DIR                             # 兜底用的 Markdown 目录

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
VECTOR_DIM = rag_store.VECTOR_DIM
RERANKER_MODEL = "BAAI/bge-reranker-base"

CHUNK_SIZE = 200        # 二次切分的块大小
CHUNK_OVERLAP = 20      # 块间重叠
LONG_CHUNK_THRESHOLD = 200   # 超过此长度才做二次切分

VECTOR_TOP_K = 10       # 向量检索召回数量
BM25_TOP_K = 10         # BM25 召回数量
FUSION_TOP_K = 5        # RRF 融合后候选数量
RERANK_TOP_K = 3        # 最终重排序后返回数量
RRF_K = 60              # RRF 平滑常数


# ==============================
#  中文友好分词（BM25 用）
# ==============================

def tokenize(text: str) -> List[str]:
    """
    中英混合分词：
      - 连续的英文字母/数字作为一个词（保持术语与缩写完整：ResNet、mAP50）
      - 连续的 CJK 汉字切成 bigram（"感受野" → ["感受", "受野"]），
        因为中文没有空格，直接 split() 会让整句变成单个 token，BM25 失效
    """
    tokens: List[str] = []
    buf = ""

    def flush():
        nonlocal buf
        if buf:
            tokens.append(buf.lower())
            buf = ""

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":   # CJK 统一汉字
            flush()
            tokens.append(ch)
        elif ch.isalnum():
            buf += ch
        else:
            flush()

    flush()

    cjk = [t for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    word_tokens = [t for t in tokens if not (len(t) == 1 and "\u4e00" <= t <= "\u9fff")]

    return cjk + bigrams + word_tokens


# ==============================
#  文档切分
# ==============================

_MARKDOWN_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "文档标题"), ("##", "问题标题")],
    strip_headers=False,
)
_CHAR_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)


def split_text(text: str, source: str = "") -> List[LCDocument]:
    """
    把一段文本切成带元数据的 LangChain Document 列表。

    策略：先按 Markdown 标题（# / ##）切，过长的块再用递归字符切分。
    对 .txt / .pdf / .docx 提取出来的纯文本同样适用（没有标题时自然退化为整段切分）。
    """
    if not (text or "").strip():
        return []

    try:
        header_chunks = _MARKDOWN_SPLITTER.split_text(text)
    except Exception:  # noqa: BLE001 - 文本不规范时退化为纯字符切分
        header_chunks = [LCDocument(page_content=text)]

    docs: List[LCDocument] = []
    for chunk in header_chunks:
        meta = {"source": source}
        if getattr(chunk, "metadata", None):
            meta.update({k: v for k, v in chunk.metadata.items() if v})

        if len(chunk.page_content) < LONG_CHUNK_THRESHOLD:
            docs.append(LCDocument(page_content=chunk.page_content, metadata=meta))
        else:
            for sub in _CHAR_SPLITTER.split_documents([chunk]):
                sub_meta = dict(meta)
                if getattr(sub, "metadata", None):
                    sub_meta.update({k: v for k, v in sub.metadata.items() if v})
                docs.append(LCDocument(page_content=sub.page_content, metadata=sub_meta))

    # 丢掉纯空白切片
    return [d for d in docs if d.page_content.strip()]


def list_disk_documents() -> List[dict]:
    """
    读取 documents/ 目录下的 Markdown 文件（兜底数据源）。

    仅用于「向量库为空且 PostgreSQL 也没有记录」时的首次初始化。
    """
    from pathlib import Path

    result = []
    for path in sorted(Path(DOCUMENTS_DIR).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = ""
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        result.append({
            "name": path.name,
            "title": title or path.stem,
            "extension": "md",
            "size": path.stat().st_size,
            "content": text,
        })
    return result


# ── 兼容旧接口（早期版本用「文档目录指纹」判断是否重建索引） ──────────


def compute_documents_fingerprint(doc_dir: str = DOCUMENTS_DIR) -> str:
    """
    计算 documents/ 目录的指纹（文件名+大小+修改时间）。

    保留此函数仅为兼容早期验证脚本；现行方案以 PostgreSQL 记录为准，
    不再依赖目录指纹判断是否重建。
    """
    from pathlib import Path

    parts = []
    for md_path in sorted(Path(doc_dir).glob("*.md")):
        stat = md_path.stat()
        parts.append(f"{md_path.name}:{stat.st_size}:{int(stat.st_mtime)}")
    return "|".join(parts)


def load_and_split_documents(doc_dir: str = DOCUMENTS_DIR, verbose: bool = True) -> List[LCDocument]:
    """
    读取并切分 documents/ 目录下的全部 Markdown（兼容旧接口）。

    Returns:
        LangChain Document 列表（已带 source 元数据）
    """
    from pathlib import Path

    docs: List[LCDocument] = []
    paths = sorted(Path(doc_dir).glob("*.md"))
    for path in paths:
        docs.extend(split_text(path.read_text(encoding="utf-8"), source=path.name))

    if verbose:
        log.info("已加载 %d 个 Markdown 文件，切分为 %d 个片段", len(paths), len(docs))
    return docs


# ==============================
#  RAG 引擎
# ==============================

class RAGEngine:
    """
    RAG 引擎（单例）：
      - PostgreSQL + pgvector 向量检索（BGE 中文小模型）
      - BM25 关键词检索（中文友好分词）
      - 加权 RRF 融合
      - Cross-Encoder 重排序（懒加载）
      - 支持按文档增量新增 / 删除

    线程安全：所有会改动内存索引或 BM25 的操作都在 _write_lock 内串行执行。
    """

    _instance = None
    _lock = threading.Lock()

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._write_lock = threading.RLock()

        # 文件名 → 该文档的切片（自己维护，删除时才能精确摘除）
        self._docs_by_source: Dict[str, List[LCDocument]] = {}
        self._bm25_retriever = None
        self._embed_model = None
        self._reranker = None

        if verbose:
            log.info("初始化 RAG 引擎: 向量存储=PostgreSQL/pgvector 嵌入模型=%s",
                     EMBEDDING_MODEL)

    # ---------- 懒加载 ----------

    def _get_embed_model(self):
        if self._embed_model is None:
            log.info("加载 Embedding 模型 %s（首次较慢，之后走本地缓存）...", EMBEDDING_MODEL)
            started = time.perf_counter()
            self._embed_model = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},   # 有 GPU 时可改为 "cuda"
                encode_kwargs={"normalize_embeddings": True},
            )
            log.success("Embedding 模型就绪，耗时 %.1fs", time.perf_counter() - started)
        return self._embed_model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档向量（归一化，供 pgvector 余弦检索）。"""
        return self._get_embed_model().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        """生成查询向量。"""
        return self._get_embed_model().embed_query(text)

    def split_document(self, name: str, text: str) -> List[LCDocument]:
        """切分文档（纯函数，不写库）。"""
        return split_text(text, source=name)

    def register_document(self, name: str, chunks: List[LCDocument]) -> None:
        """把已写入 PostgreSQL 的切片登记到内存与 BM25。"""
        with self._write_lock:
            self._docs_by_source[name] = chunks
            self._rebuild_bm25()

    def forget_document(self, name: str) -> int:
        """从内存与 BM25 移除文档，返回原切片数。"""
        with self._write_lock:
            removed = len(self._docs_by_source.pop(name, []))
            self._rebuild_bm25()
            return removed

    def _get_reranker(self):
        """懒加载 Cross-Encoder 重排序模型。"""
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                log.info("加载重排序模型 %s ...", RERANKER_MODEL)
                started = time.perf_counter()
                self._reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
                log.success("重排序模型就绪，耗时 %.1fs", time.perf_counter() - started)
            except Exception as exc:  # noqa: BLE001
                log.warning("重排序不可用（%s），本次检索将跳过精排（精度可能下降）", exc)
                self._reranker = False   # False = 已尝试且失败，避免反复重试
        return self._reranker or None

    # ---------- 索引维护 ----------

    def _rebuild_bm25(self):
        """用当前全部切片重建 BM25 索引。"""
        all_docs = self.all_documents()
        if all_docs:
            self._bm25_retriever = BM25Retriever.from_documents(all_docs, preprocess_func=tokenize)
            self._bm25_retriever.k = BM25_TOP_K
        else:
            self._bm25_retriever = None

    # ---------- 索引元信息标记 ----------

    def read_marker(self) -> Optional[dict]:
        """读取 rag_index_meta；不存在或查询失败时返回 None。"""
        try:
            return rag_store.get_index_meta()
        except Exception as exc:  # noqa: BLE001
            log.warning("读取索引元信息失败: %s", exc)
            return None

    def write_marker(self, chunk_count: int) -> None:
        """写入/更新索引元信息（模型、维度、切片数）。"""
        rag_store.upsert_index_meta(EMBEDDING_MODEL, VECTOR_DIM, chunk_count)

    def is_ready(self) -> bool:
        """索引元信息匹配当前模型/维度，且所有切片都有向量。"""
        marker = self.read_marker()
        if not marker:
            return False
        if marker.get("embedding_model") != EMBEDDING_MODEL:
            return False
        if marker.get("dimension") != VECTOR_DIM:
            return False
        try:
            stats = rag_store.chunk_stats()
        except Exception as exc:  # noqa: BLE001
            log.warning("检查向量完整性失败: %s", exc)
            return False
        return stats["total"] > 0 and stats["embedded"] == stats["total"]

    def load_from_pairs(self, pairs) -> int:
        """
        直接用「文档名 + 切片原文」填充内存索引与 BM25，**不重算 embedding**。

        用途：进程重启时，向量已经在磁盘上，只需把 BM25 与文件→切片映射
        恢复到内存即可。避免每次重启都重新向量化整个知识库。

        Args:
            pairs: [(name, [chunk_text, ...]), ...]
        Returns:
            载入的切片总数
        """
        with self._write_lock:
            self._docs_by_source = {}
            total = 0
            for name, texts in pairs:
                docs = [LCDocument(page_content=t, metadata={"source": name}) for t in texts]
                self._docs_by_source[name] = docs
                total += len(docs)
            self._rebuild_bm25()
            if self.verbose:
                log.info("从已有向量库载入内存索引: %d 个文档 / %d 个切片",
                         len(self._docs_by_source), total)
            return total

    # ---------- 查询 ----------

    def all_documents(self) -> List[LCDocument]:
        """当前全部切片（扁平列表）。"""
        result = []
        for chunks in self._docs_by_source.values():
            result.extend(chunks)
        return result

    def source_names(self) -> List[str]:
        return sorted(self._docs_by_source.keys())

    def chunk_count(self, name: str = None) -> int:
        if name is None:
            return len(self.all_documents())
        return len(self._docs_by_source.get(name, []))

    @staticmethod
    def _compute_weights(query: str) -> Tuple[float, float]:
        """
        按查询长度动态调整权重：
          短查询更依赖 BM25 关键词匹配，长查询更依赖向量语义匹配。
        返回 (向量权重, BM25 权重)
        """
        if len(query) < 20:
            return 0.4, 0.6
        return 0.7, 0.3

    def query(self, query_text: str, top_k: int = RERANK_TOP_K,
              sources: Optional[List[str]] = None) -> str:
        """
        多路召回 → 加权 RRF 融合 → Cross-Encoder 重排 → 格式化输出。

        Args:
            query_text: 用户查询
            top_k:      最终返回条数
            sources:    限定只在这些文档内检索（None 表示全部）
        """
        log.debug("RAG 检索开始: %r (限定文档=%s)", shorten(query_text, 60),
                  sources if sources else "全部")

        # ---- 1. pgvector 向量检索 ----
        try:
            query_vector = self.embed_query(query_text)
            rows = rag_store.search_similar(
                query_vector,
                limit=VECTOR_TOP_K,
                sources=list(sources) if sources else None,
            )
            vector_docs = [
                LCDocument(
                    page_content=row["content"],
                    metadata={
                        "source": row.get("source") or row["doc_name"],
                        "问题标题": row.get("section") or "",
                        "doc_name": row["doc_name"],
                        "chunk_index": row["chunk_index"],
                        "similarity": float(row.get("similarity") or 0.0),
                    },
                )
                for row in rows
            ]
        except Exception as exc:  # noqa: BLE001
            log.error("向量检索失败，本次将仅依赖 BM25: %s", exc, exc_info=True)
            vector_docs = []

        # ---- 2. BM25 检索 ----
        bm25_docs: List[LCDocument] = []
        if self._bm25_retriever is not None:
            try:
                bm25_docs = self._bm25_retriever.invoke(query_text)
                if sources:
                    bm25_docs = [d for d in bm25_docs if d.metadata.get("source") in sources]
            except Exception as exc:  # noqa: BLE001
                log.error("BM25 检索失败，本次将仅依赖向量检索: %s", exc, exc_info=True)
        else:
            log.warning("BM25 索引为空（知识库可能还没有文档），仅使用向量检索")

        # ---- 3. 加权 RRF 融合 ----
        w_vec, w_bm25 = self._compute_weights(query_text)
        score_map: Dict[str, float] = {}
        doc_map: Dict[str, LCDocument] = {}

        for rank, doc in enumerate(vector_docs):
            key = doc.page_content[:200]
            score_map[key] = score_map.get(key, 0.0) + w_vec / (RRF_K + rank + 1)
            doc_map.setdefault(key, doc)

        for rank, doc in enumerate(bm25_docs):
            key = doc.page_content[:200]
            score_map[key] = score_map.get(key, 0.0) + w_bm25 / (RRF_K + rank + 1)
            doc_map.setdefault(key, doc)

        fused_keys = sorted(score_map, key=score_map.get, reverse=True)[:FUSION_TOP_K]
        candidates = [doc_map[k] for k in fused_keys if k in doc_map]

        if not candidates:
            log.info("RAG 检索无结果: %r（向量 %d 条 / BM25 %d 条召回，均未命中）",
                     shorten(query_text, 50), len(vector_docs), len(bm25_docs))
            return "未在 CV/DL 知识库中找到相关信息。"

        log.debug("双路召回: 向量 %d 条 | BM25 %d 条 | 融合权重 向量=%.1f BM25=%.1f | 候选 %d 条",
                  len(vector_docs), len(bm25_docs), w_vec, w_bm25, len(candidates))

        # ---- 4. Cross-Encoder 重排 ----
        reranker = self._get_reranker()
        if reranker is not None:
            pairs = [[query_text, c.page_content] for c in candidates]
            scores = reranker.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: -float(x[1]))
        else:
            log.warning("跳过 Cross-Encoder 精排，使用融合顺序（结果相关性可能偏低）")
            ranked = [(c, 1.0 - i * 0.05) for i, c in enumerate(candidates)]

        # ---- 5. 格式化输出 ----
        parts = []
        hits = []
        for i, (doc, score) in enumerate(ranked[:top_k], 1):
            source = doc.metadata.get("source", "未知来源")
            section = doc.metadata.get("问题标题") or doc.metadata.get("文档标题") or ""
            header = f"[参考 {i}] 相关度 {float(score):.3f} | 来源 {source}"
            if section:
                header += f" | {section.strip()}"
            parts.append(f"{header}\n{doc.page_content}")
            hits.append(f"{source}({float(score):.3f})")

        log.success("RAG 检索命中 %d 条: %s <- %r",
                    len(hits), " ".join(hits), shorten(query_text, 40))
        return "\n\n".join(parts)


# ==============================
#  全局单例
# ==============================

_engine: Optional[RAGEngine] = None


def get_engine(verbose: bool = True) -> RAGEngine:
    """获取或创建全局 RAG 引擎（线程安全，双检锁）。"""
    global _engine
    if _engine is None:
        with RAGEngine._lock:
            if _engine is None:
                _engine = RAGEngine(verbose=verbose)
    return _engine


# ==============================
#  LangChain 工具包装
# ==============================

@tool
def cv_rag_search(query: str) -> str:
    """
    检索计算机视觉与深度学习知识库。

    适用于：CNN 与卷积原理、Transformer/ViT/Swin、目标检测（Faster R-CNN/YOLO/DETR/NMS/mAP）、
    图像分割（U-Net/Mask R-CNN/SAM/mIoU/Dice）、训练技巧（优化器/学习率/数据增强/显存优化/消融实验设计）。

    输入：用户的问题或关键词。
    """
    # 延迟触发「首次启动同步」，避免仅导入模块就做重活
    try:
        from app.rag_manager import ensure_knowledge_base
        ensure_knowledge_base()
    except Exception:  # noqa: BLE001 - 同步失败不应让检索直接不可用
        pass
    return get_engine().query(query)


RAG_TOOLS = [cv_rag_search]

__all__ = [
    "cv_rag_search", "RAG_TOOLS", "get_engine", "RAGEngine",
    "tokenize", "split_text", "list_disk_documents",
    "load_and_split_documents", "compute_documents_fingerprint",
    "EMBEDDING_MODEL", "VECTOR_DIM", "DOCUMENTS_DIR",
]


# ==============================
#  命令行入口
# ==============================

if __name__ == "__main__":
    import sys

    from app.logging_conf import setup_logging
    from app.utils.console import use_utf8_console

    use_utf8_console()
    setup_logging(level="DEBUG")   # 命令行自检时把检索细节打全

    queries = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not queries:
        queries = ["YOLO 和 Faster R-CNN 的区别", "训练不收敛怎么办", "Swin 的移动窗口是怎么工作的"]

    from app.rag_manager import ensure_knowledge_base
    ensure_knowledge_base(verbose=True)

    engine = get_engine(verbose=True)
    print(f"\n当前知识库文档: {engine.source_names()}")
    print(f"切片总数: {engine.chunk_count()}")

    for q in queries:
        print("\n" + "=" * 70)
        print(f"查询: {q}")
        print("=" * 70)
        print(engine.query(q))
