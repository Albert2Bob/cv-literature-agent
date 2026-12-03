"""PDF 解析器：pypdf 逐页提取，扫描页只检测不 OCR。"""
from __future__ import annotations

from io import BytesIO

from .base import BaseParser, ParsedDocument, ParseError, derive_title
from .normalize import normalize_pdf_text

MAX_PAGES = 500
SCAN_EMPTY_RATIO = 0.5
MAX_WARN_PAGES = 8


class PdfParser(BaseParser):
    name = "pdf.pypdf"
    version = "1"
    extensions = frozenset({"pdf"})
    label = "PDF"

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - 部署依赖问题
            raise ParseError(
                "dependency_missing",
                "服务器缺少 pypdf 依赖，无法解析 PDF",
                500,
            ) from exc

        try:
            reader = PdfReader(BytesIO(raw))
            if getattr(reader, "is_encrypted", False):
                try:
                    reader.decrypt("")
                except Exception:  # noqa: BLE001 - 统一转成可读错误
                    raise ParseError("encrypted", "PDF 已加密，请先解除密码", 422)
                if getattr(reader, "is_encrypted", False):
                    raise ParseError("encrypted", "PDF 已加密，请先解除密码", 422)

            total_pages = len(reader.pages)
            pages: list[str] = []
            empty_pages: list[int] = []
            page_errors = 0
            truncated = False

            for index, page in enumerate(reader.pages, 1):
                if index > MAX_PAGES:
                    truncated = True
                    break
                try:
                    text = page.extract_text() or ""
                except Exception:  # noqa: BLE001 - 单页失败不应拖垮整篇
                    page_errors += 1
                    text = ""
                text = normalize_pdf_text(text)
                if text:
                    pages.append(f"## 第 {index} 页\n\n{text}")
                else:
                    empty_pages.append(index)

        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f"PDF 解析失败：{exc}", 422) from exc

        if not pages:
            raise ParseError(
                "scanned_pdf",
                "该 PDF 没有可提取文本，可能是扫描版；当前版本暂不支持 OCR",
                422,
                {"pages": total_pages, "empty_pages": len(empty_pages)},
            )

        warnings: list[str] = []
        if empty_pages:
            sample = "、".join(str(p) for p in empty_pages[:MAX_WARN_PAGES])
            more = " 等" if len(empty_pages) > MAX_WARN_PAGES else ""
            warnings.append(f"第 {sample} 页未提取到文本{more}，可能是扫描页；当前未启用 OCR")
        if page_errors:
            warnings.append(f"{page_errors} 页解析失败，已跳过")
        if truncated:
            warnings.append(f"PDF 超过 {MAX_PAGES} 页，仅索引前 {MAX_PAGES} 页")
        if len(empty_pages) / max(total_pages, 1) >= SCAN_EMPTY_RATIO:
            warnings.append("超过一半页面没有文本层，文档可能是扫描版")

        markdown = "\n\n".join(pages)
        title = ""
        title_from_meta = False
        try:
            metadata = reader.metadata
            title = (getattr(metadata, "title", "") or "").strip()
            title_from_meta = bool(title)
        except Exception:  # noqa: BLE001
            title = ""
        if not title:
            title = derive_title(markdown, filename)

        return ParsedDocument(
            markdown=markdown,
            title=title[:255],
            parser=self.name,
            parser_version=self.version,
            warnings=warnings,
            meta={
                "pages": total_pages,
                "indexed_pages": len(pages),
                "empty_pages": len(empty_pages),
                "page_errors": page_errors,
                "truncated": truncated,
                "title_source": "pdf_metadata" if title_from_meta else "content",
            },
        )
