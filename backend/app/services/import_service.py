"""
文档导入编排层
==============
职责：把「上传字节」变成「已切分、已向量化、已写入 PostgreSQL 的文档」。

流程：
  1. 文件名/大小/扩展名/魔数/zip 安全
  2. ParserRegistry 选解析器
  3. parser.parse() → ParsedDocument（Markdown + 元信息 + 警告）
  4. normalize_markdown()（md/txt 用 safe，其它用 convert）
  5. 内容哈希幂等判断
  6. 交给 rag_manager.index_parsed_document() 完成切片/Embedding/事务写库
  7. 返回文档 API 视图 + skipped/replaced/parse_meta

设计要点：
  - 解析失败不改旧文档状态，只记录 last_import_error；
  - 相同内容 + 相同解析器版本 → 跳过 Embedding；
  - 全局导入锁串行化 CPU 密集的解析与向量化，避免并发把机器打满。
"""
from __future__ import annotations

import hashlib
import threading
import time

from app import rag_store
from app.logging_conf import get_logger
from app.parsers import ParseError, normalize_markdown
from app.parsers import guards
from app.parsers.base import derive_title
from app.parsers.normalize import truncate_text
from app.parsers.registry import registry

log = get_logger("rag.import")

MAX_UPLOAD_BYTES = guards.MAX_UPLOAD_BYTES
MAX_FILES = 10
MAX_TEXT_CHARS = 2_000_000

_IMPORT_LOCK = threading.Lock()


def _can_skip(existing: dict | None, content_hash: str, parser) -> bool:
    if not existing:
        return False
    if existing.get("status") != rag_store.STATUS_READY:
        return False
    if existing.get("content_hash") != content_hash:
        return False
    if (existing.get("parser") or "") != parser.name:
        return False
    return (existing.get("parser_version") or "") == parser.version


def _mark_error(name: str, message: str) -> None:
    """同名覆盖失败时只记录最近错误，不把旧文档标成 failed。"""
    try:
        if rag_store.get_document(name) is not None:
            rag_store.set_last_import_error(name, message[:500])
    except Exception:  # noqa: BLE001 - 记录错误不应掩盖原始异常
        pass


def import_file(
    filename: str,
    raw: bytes,
    owner_id: int | None = None,
    title: str | None = None,
) -> dict:
    """导入单个文件，返回前端可直接刷新的文档视图。

    Raises:
        ParseError: 文件级错误（格式/大小/解析/索引）
    """
    name = rag_store.normalize_name(guards.normalize_filename(filename))
    if not name:
        raise ParseError("empty_filename", "文件名不能为空", 400)

    ext = guards.get_extension(name)
    if ext not in rag_store.SUPPORTED_EXTENSIONS:
        supported = " / ".join(sorted(rag_store.SUPPORTED_EXTENSIONS))
        raise ParseError(
            "unsupported_type",
            f"暂不支持 .{ext or '未知'}；当前支持 {supported}",
            415,
        )

    parser = registry.get(ext)
    if parser is None:
        raise ParseError("unsupported_type", f"暂不支持 .{ext}", 415)

    existing = rag_store.get_document(name)
    try:
        guards.check_size(raw)
        guards.check_magic(ext, raw)
        guards.check_zip_safety(ext, raw)
    except ParseError as exc:
        _mark_error(name, exc.message)
        raise

    try:
        with _IMPORT_LOCK:
            started = time.perf_counter()
            parsed = parser.parse(name, raw)
            mode = "convert" if parser.converted else "safe"
            markdown = normalize_markdown(parsed.markdown, mode=mode)
            markdown, truncated = truncate_text(markdown, MAX_TEXT_CHARS)
            if not markdown.strip():
                raise ParseError("no_text", "未能从文件中提取到文本")

            # 先确认现有切分策略至少能产出 1 个切片，避免写入 0 切片文档
            from app.llm.rag import split_text

            if not split_text(markdown, source=name):
                raise ParseError("no_text", "解析后的文本无法切分出有效片段")

            warnings = list(parsed.warnings or [])
            if truncated:
                warnings.append(f"文档超过 {MAX_TEXT_CHARS} 字符，仅索引前 {MAX_TEXT_CHARS} 字符")

            meta = dict(parsed.meta or {})
            meta.update(
                {
                    "warnings": warnings,
                    "parser": parsed.parser or parser.name,
                    "parser_version": parsed.parser_version or parser.version,
                    "elapsed_parse_ms": int((time.perf_counter() - started) * 1000),
                }
            )

            content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
            if _can_skip(existing, content_hash, parser):
                result = rag_store.to_api_dict(existing)
                result.update(
                    {
                        "skipped": True,
                        "replaced": False,
                        "chunk_count": existing.get("chunk_count") or 0,
                    }
                )
                log.info("导入跳过（内容与解析器版本未变化）: %s", name)
                return result

            final_title = (title or parsed.title or derive_title(markdown, name)).strip()[:255]
            from app.rag_manager import index_parsed_document

            chunk_count, _ = index_parsed_document(
                name=name,
                title=final_title,
                ext=ext,
                size=len(raw),
                content=markdown,
                owner_id=owner_id,
                parser=parsed.parser or parser.name,
                parser_version=parsed.parser_version or parser.version,
                parse_meta=meta,
            )

            row = rag_store.get_document(name)
            if row is None:  # pragma: no cover - 写入成功后不应发生
                raise ParseError("index_failed", "文档已写入但读取失败", 500)
            result = rag_store.to_api_dict(row)
            result.update(
                {
                    "replaced": existing is not None,
                    "skipped": False,
                    "chunk_count": chunk_count,
                }
            )
            log.success(
                "%s文档: %s（.%s，%d 字节 → %d 个切片，解析 %dms）",
                "覆盖" if existing else "导入",
                name,
                ext,
                len(raw),
                chunk_count,
                meta["elapsed_parse_ms"],
            )
            return result
    except ParseError as exc:
        _mark_error(name, exc.message)
        log.warning("导入失败: %s [%s] %s", name, exc.code, exc.message)
        raise
    except Exception as exc:  # noqa: BLE001
        _mark_error(name, str(exc))
        from app.rag_manager import RAGError

        if isinstance(exc, RAGError):
            # 切分/向量化失败：保留原始业务异常，路由层会映射状态码
            log.error("导入索引失败: %s -> %s", name, exc)
            raise
        log.error("导入异常: %s -> %s", name, exc, exc_info=True)
        raise ParseError("index_failed", f"文档索引失败：{exc}", 500) from exc
