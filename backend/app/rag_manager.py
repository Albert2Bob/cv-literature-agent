"""
RAG 文档管理器（编排层）
======================
把「文件 → 文本 → 切片 → embedding → 入库」收口到一个地方，供路由层调用。

  ┌─────────────┐   解析    ┌────────┐   切分    ┌────────┐   embedding  ┌──────────────┐
  │ 上传/新建文件 │ ───────▶ │ 纯文本  │ ───────▶ │ 切片列表 │ ──────────▶ │ BGE 向量(512) │
  └─────────────┘           └────────┘           └────────┘              └──────┬───────┘
                                                                                 │
                                                                    单事务写入 PostgreSQL
                                                                                 │
                                                          ┌──────────────────────▼──────────────────────┐
                                                          │ rag_documents（元信息）                      │
                                                          │ rag_chunks（正文 + embedding vector(512)）   │
                                                          │ rag_index_meta（模型/维度/切片数）           │
                                                          └─────────────────────────────────────────────┘

删除文档时数据库级联删除切片与向量；Chroma 不再参与运行时。

支持格式（v2 解析器层）：
    .md / .markdown / .txt  → Markdown / 文本解析器
    .pdf                    → pypdf 逐页提取（扫描版明确拒绝）
    .docx                   → python-docx（段落 + GFM 表格）
    .doc                    → LibreOffice 转换后按 docx 解析（可选）
    .xlsx / .xlsm           → openpyxl（多 Sheet + 合并单元格 + 格式）
    .xls                    → LibreOffice 转换后按 xlsx 解析（可选）
"""
import io
import os
import threading
import time

from app import rag_store
from app.llm.rag import (
    RAGEngine,
    get_engine,
    list_disk_documents,
    split_text,
)
from app.logging_conf import get_logger, shorten

log = get_logger("rag_manager")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024      # 单文件上限 20MB
MAX_TEXT_CHARS = 2_000_000               # 提取文本上限，防止超长文档拖垮切分

TEXT_EXTENSIONS = {"md", "markdown", "txt"}
PDF_EXTENSIONS = {"pdf"}
DOCX_EXTENSIONS = {"docx", "doc"}

# 首次启动同步只需做一次
_bootstrap_lock = threading.Lock()
_bootstrapped = False


class RAGError(Exception):
    """带用户可读信息的业务异常。"""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


# ==============================================================
#  文本提取
# ==============================================================

def _decode_text(raw: bytes) -> str:
    """字节流 → 文本，优先 UTF-8，失败后依次尝试 gbk / latin-1。"""
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text_from_pdf(raw: bytes) -> str:
    """用 pypdf 提取 PDF 文本。"""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RAGError("服务器缺少 pypdf 依赖，无法解析 PDF，请改用 .md/.txt 或先安装 pypdf", 500) from exc

    try:
        reader = PdfReader(io.BytesIO(raw))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001
                raise RAGError("PDF 已加密，无法解析")
        pages = []
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"## 第 {i} 页\n\n{text}")
        return "\n\n".join(pages)
    except RAGError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RAGError(f"PDF 解析失败：{exc}") from exc


def extract_text_from_docx(raw: bytes) -> str:
    """用 python-docx 提取 Word 段落与表格文本。"""
    try:
        import docx
    except ImportError as exc:
        raise RAGError("服务器缺少 python-docx 依赖，无法解析 Word，请改用 .md/.txt 或先安装 python-docx", 500) from exc

    try:
        document = docx.Document(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise RAGError(f"Word 解析失败：{exc}") from exc

    parts = []
    for para in document.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style = (getattr(getattr(para, "style", None), "name", "") or "").lower()
        # 标题样式转成 Markdown 标题，让后续按标题切分也能生效
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            parts.append("#" * min(int(level), 6) + " " + text)
        else:
            parts.append(text)

    for table in getattr(document, "tables", []) or []:
        rows = []
        for row in table.rows:
            cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        if rows:
            parts.append("\n".join(rows))

    return "\n\n".join(parts)


def extract_text(filename: str, raw: bytes) -> str:
    """
    兼容旧接口：按扩展名解析并返回 Markdown 文本。

    新代码应直接使用 app.services.import_service.import_file()；
    这个函数保留给旧脚本/测试，不再做大小与魔数校验。
    """
    from app.parsers import ParseError
    from app.parsers.normalize import normalize_markdown
    from app.parsers.registry import registry

    ext = rag_store.get_extension(filename)
    if ext not in rag_store.SUPPORTED_EXTENSIONS:
        raise RAGError(
            f"不支持的文件格式 .{ext}；支持：{', '.join(sorted(rag_store.SUPPORTED_EXTENSIONS))}"
        )

    parser = registry.get(ext)
    if parser is None:
        raise RAGError(f"暂不支持解析 .{ext}")

    try:
        parsed = parser.parse(filename, raw)
    except ParseError as exc:
        raise RAGError(exc.message, exc.status_code) from exc

    text = normalize_markdown(
        parsed.markdown,
        mode="convert" if parser.converted else "safe",
    ).strip()
    if not text:
        raise RAGError("文档解析后内容为空，可能是扫描版 PDF（图片型）或空文件")
    return text[:MAX_TEXT_CHARS]


def _derive_title(content: str, filename: str) -> str:
    """从内容的一级标题推断文档标题，取不到就用文件名（去扩展名）。"""
    for line in (content or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:255]
    return filename.rsplit(".", 1)[0][:255]


# ==============================================================
#  核心：一次解析 → 两次保存
# ==============================================================

def _write_to_stores(name, title, ext, size, content, owner_id,
                     parser="", parser_version="", parse_meta=None):
    """
    把一份文档切分、embedding，并原子写入 PostgreSQL。

    文本与向量在同一个事务里落库；写完后再更新内存索引与 BM25。

    Returns:
        (chunk_count, engine)
    """
    engine = get_engine()

    chunks = split_text(content, source=name)
    vectors = engine.embed_documents([c.page_content for c in chunks]) if chunks else []
    if len(vectors) != len(chunks):
        raise RAGError(
            f"embedding 数量与切片数量不一致: {len(vectors)} != {len(chunks)}",
            500,
        )

    chunk_rows = [
        {
            "index": i,
            "content": c.page_content,
            "source": c.metadata.get("source", name),
            "section": (c.metadata.get("问题标题") or c.metadata.get("文档标题") or "").strip(),
            "embedding": vectors[i],
        }
        for i, c in enumerate(chunks)
    ]

    rag_store.save_document(
        name=name,
        title=title or _derive_title(content, name),
        ext=ext,
        size=size,
        content=content,
        chunk_count=len(chunks),
        chunks=chunk_rows,
        status=rag_store.STATUS_READY,
        owner_id=owner_id,
        parser=parser,
        parser_version=parser_version,
        parse_meta=parse_meta,
    )
    engine.register_document(name, chunks)

    log.debug("写入完成: %s -> %d 个切片（含 %d 维向量）",
              name, len(chunks), rag_store.VECTOR_DIM)
    return len(chunks), engine


def index_parsed_document(name, title, ext, size, content, owner_id=None,
                          parser="", parser_version="", parse_meta=None):
    """供 import_service 调用：解析后的 Markdown 走现有切分/入库链路。"""
    return _write_to_stores(
        name=name,
        title=title,
        ext=ext,
        size=size,
        content=content,
        owner_id=owner_id,
        parser=parser,
        parser_version=parser_version,
        parse_meta=parse_meta,
    )


def save_document(name, content, title=None, size=None, owner_id=None):
    """
    新建/覆盖一份文档（按文件名）。已存在则覆盖并重新索引。

    Returns:
        dict: 该文档的 API 视图（含 chunk_count）
    """
    name = rag_store.normalize_name(name)
    if not name:
        raise RAGError("文档名称不能为空")
    if not re_has_valid_extension(name):
        raise RAGError("文档名称需要包含扩展名，例如 notes.md")

    ext = rag_store.get_extension(name)
    if ext not in rag_store.SUPPORTED_EXTENSIONS:
        raise RAGError(f"不支持的文件格式 .{ext}")

    content = (content or "").strip()
    if not content:
        raise RAGError("文档内容不能为空")

    existed = rag_store.get_document(name) is not None

    try:
        chunk_count, _ = _write_to_stores(
            name=name,
            title=(title or "").strip() or _derive_title(content, name),
            ext=ext,
            size=size if size is not None else len(content.encode("utf-8")),
            content=content,
            owner_id=owner_id,
        )
    except RAGError:
        raise
    except Exception as exc:  # noqa: BLE001
        _record_failure(name, title, ext, size, content, owner_id, exc)
        log.error("文档索引失败: %s -> %s", name, exc, exc_info=True)
        raise RAGError(f"文档索引失败：{exc}", 500) from exc

    log.success("%s文档: %s（%d 个切片，%d 字）",
                "覆盖" if existed else "新建", name, chunk_count, len(content))
    row = rag_store.get_document(name)
    result = rag_store.to_api_dict(row)
    result["replaced"] = existed
    result["chunk_count"] = chunk_count
    return result


def save_uploaded_file(filename, raw, owner_id=None, title=None):
    """
    保存上传的文件：解析 → 切分 → Embedding → 入库。

    具体编排在 app/services/import_service.py；保留此函数是为了兼容旧调用方。
    """
    from app.services.import_service import import_file

    return import_file(filename, raw, owner_id=owner_id, title=title)


def delete_document(name):
    """
    删除文档：数据库切片/向量由外键级联删除，随后清理内存索引。

    Returns:
        dict: {"name":..., "removed_chunks": N}
    """
    name = rag_store.normalize_name(name)
    row = rag_store.get_document(name)
    if row is None:
        raise RAGError(f"文档不存在：{name}", 404)

    removed = len(rag_store.get_chunks(name))
    rag_store.delete_document(name)
    get_engine().forget_document(name)

    log.success("文档已删除: %s（移除 %d 个切片及其向量，PostgreSQL 记录已清除）",
                name, removed)
    return {"name": name, "removed_chunks": removed}


def refresh_document(name):
    """
    用 PostgreSQL 里存的原文重新索引单个文档。

    用途：向量库与 PostgreSQL 不一致时修复某个文档，无需全量重建。
    """
    name = rag_store.normalize_name(name)
    row = rag_store.get_document(name)
    if row is None:
        raise RAGError(f"文档不存在：{name}", 404)
    if not row.get("content"):
        raise RAGError(f"文档 {name} 没有保存原文，无法重建索引", 400)

    chunk_count, _ = _write_to_stores(
        name=name,
        title=row.get("title") or "",
        ext=row.get("extension") or rag_store.get_extension(name),
        size=row.get("size") or 0,
        content=row["content"],
        owner_id=row.get("owner_id"),
        parser=row.get("parser") or "",
        parser_version=row.get("parser_version") or "",
        parse_meta=row.get("parse_meta") or {},
    )
    result = rag_store.to_api_dict(rag_store.get_document(name))
    result["chunk_count"] = chunk_count
    return result


def rebuild_all():
    """
    全量重建：以 PostgreSQL 的文档原文为准，重新切分、embedding、写回向量。

    适用场景：更换 embedding 模型、向量损坏、维护页面上的「重建索引」按钮。
    """
    rows = rag_store.list_documents()
    payload = []
    for row in rows:
        full = rag_store.get_document(row["name"])
        if full and full.get("content"):
            payload.append(full)

    engine = get_engine()
    engine.load_from_pairs([])          # 清空内存索引与 BM25
    total = 0
    processed = set()
    for full in payload:
        chunk_count, _ = _write_to_stores(
            name=full["name"],
            title=full.get("title") or "",
            ext=full.get("extension") or rag_store.get_extension(full["name"]),
            size=full.get("size") or len(full["content"].encode("utf-8")),
            content=full["content"],
            owner_id=full.get("owner_id"),
            parser=full.get("parser") or "",
            parser_version=full.get("parser_version") or "",
            parse_meta=full.get("parse_meta") or {},
        )
        total += chunk_count
        processed.add(full["name"])

    # 没有原文的文档不能保留旧向量，避免「列表里有、检索里还有」
    for row in rows:
        if row["name"] not in processed:
            rag_store.replace_chunks(row["name"], [])

    engine.write_marker(total)
    log.success("向量库全量重建完成: %d 个文档 / %d 个切片", len(payload), total)
    return {
        "documents": len(payload),
        "chunks": total,
        "skipped": len(rows) - len(payload),
    }


def _record_failure(name, title, ext, size, content, owner_id, exc):
    """
    索引失败时把失败原因记到已有文档上，方便前端看到 status=failed 与原因。

    注意：**只在文档本来就有记录时才写**。如果是一份全新的、被拒绝的文件
    （格式不支持、解析失败），不应该留下一条「幽灵记录」——否则它会出现在
    文档列表里但永远没有切片，也会让「PostgreSQL 与向量库一致性」检查永远失败。
    """
    try:
        existing = rag_store.get_document(name)
        if existing is None:
            return
        rag_store.upsert_document(
            name=name,
            title=title or name,
            ext=ext,
            size=size or 0,
            content=content or "",
            chunk_count=0,
            status=rag_store.STATUS_FAILED,
            error_msg=str(exc)[:500],
            owner_id=owner_id,
            parser=existing.get("parser") or "",
            parser_version=existing.get("parser_version") or "",
            parse_meta=existing.get("parse_meta") or {},
        )
    except Exception:  # noqa: BLE001 - 记录失败不应掩盖原始异常
        pass


# ==============================================================
#  启动同步
# ==============================================================

def ensure_knowledge_base(verbose=False) -> dict:
    """
    保证 PostgreSQL 里的文档、切片、向量三者一致。进程内只执行一次。

    三种情况：
      A. 索引元信息有效且所有切片都有向量
         → 只把切片正文载回内存，重建 BM25 与「文件→切片」映射。
           **不重算 embedding，也不加载 embedding 模型**，启动很快。
      B. PostgreSQL 有记录但索引缺失 / 模型不匹配 / 向量不完整
         → 从 rag_documents.content 全量重建一次。
      C. PostgreSQL 空但 documents/ 目录有 md
         → 首次初始化：导入 PostgreSQL 并生成向量。
    """
    global _bootstrapped
    if _bootstrapped:
        return {"skipped": True}

    with _bootstrap_lock:
        if _bootstrapped:
            return {"skipped": True}

        engine = get_engine(verbose=verbose)
        rows = rag_store.list_documents()
        names = [r["name"] for r in rows]

        # ---- 情况 A：索引有效 → 只恢复内存索引 ----
        if rows and engine.is_ready():
            pairs = []
            for name in names:
                chunks = rag_store.get_chunks(name)
                if chunks:
                    pairs.append((name, [c["content"] for c in chunks]))
            total = engine.load_from_pairs(pairs)
            _bootstrapped = True
            if verbose:
                log.info("复用已有向量索引（无需重算 embedding）: %d 个文档 / %d 个切片",
                         len(pairs), total)
            return {"documents": len(pairs), "chunks": total, "source": "reuse"}

        # ---- 准备文档正文 ----
        payload = []
        for name in names:
            full = rag_store.get_document(name)
            if full and full.get("content"):
                payload.append(full)

        source = "postgres"
        if not payload:
            # ---- 情况 C：首次初始化，从 documents/ 导入 ----
            disk_docs = list_disk_documents()
            if disk_docs:
                source = "documents_dir"
                payload = [
                    {
                        "name": d["name"],
                        "title": d["title"],
                        "extension": d["extension"],
                        "size": d["size"],
                        "content": d["content"],
                        "owner_id": None,
                        "parser": "markdown",
                        "parser_version": "1",
                        "parse_meta": {},
                    }
                    for d in disk_docs
                ]

        if not payload:
            _bootstrapped = True
            log.info("知识库为空：PostgreSQL 无记录，documents/ 目录也没有 md 文件")
            return {"documents": 0, "chunks": 0, "source": "empty"}

        # ---- 情况 B：全量重建 ----
        log.warning("向量索引不可用或不完整，开始重建（%d 个文档，需重算 embedding，请稍候）",
                    len(payload))
        started = time.perf_counter()
        engine.load_from_pairs([])
        total = 0
        processed = set()
        for item in payload:
            chunk_count, _ = _write_to_stores(
                name=item["name"],
                title=item.get("title") or "",
                ext=item.get("extension") or rag_store.get_extension(item["name"]),
                size=item.get("size") or len(item["content"].encode("utf-8")),
                content=item["content"],
                owner_id=item.get("owner_id"),
                parser=item.get("parser") or "",
                parser_version=item.get("parser_version") or "",
                parse_meta=item.get("parse_meta") or {},
            )
            total += chunk_count
            processed.add(item["name"])

        # 没有原文的文档不应保留旧切片/向量
        for row in rows:
            if row["name"] not in processed:
                rag_store.replace_chunks(row["name"], [])

        engine.write_marker(total)
        _bootstrapped = True

        log.success("知识库构建完成（来源=%s）: %d 个文档 / %d 个切片，耗时 %.1fs",
                    source, len(payload), total, time.perf_counter() - started)
        return {"documents": len(payload), "chunks": total, "source": source}


def reset_bootstrap():
    """测试用：允许重新执行一次启动同步。"""
    global _bootstrapped
    _bootstrapped = False


def re_has_valid_extension(name: str) -> bool:
    """新建文档时要求带扩展名。"""
    return "." in name and len(name.rsplit(".", 1)[-1]) > 0
