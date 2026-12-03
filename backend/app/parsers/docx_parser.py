"""Word（.docx）解析器：按文档顺序输出标题/段落/列表/GFM 表格。"""
from __future__ import annotations

import re
from io import BytesIO

from .base import BaseParser, ParsedDocument, ParseError, derive_title

TABLE_BLOCK_ROWS = 40
MAX_TABLE_ROWS = 2000
MAX_TABLE_COLS = 30

_HEADING_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)
_LIST_BULLET_RE = re.compile(r"^list bullet(?:\s+(\d+))?$", re.IGNORECASE)
_LIST_NUMBER_RE = re.compile(r"^list number(?:\s+(\d+))?$", re.IGNORECASE)


def _style_name(paragraph) -> str:
    try:
        return (paragraph.style.name or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _heading_level(style: str) -> int:
    lower = style.lower()
    if lower == "title":
        return 1
    if lower == "subtitle":
        return 2
    match = _HEADING_RE.match(style)
    if match:
        return min(int(match.group(1)), 6)
    return 0


def _clean_inline(text: str) -> str:
    return re.sub(r"[ \t]+", " ", (text or "").replace("\u00a0", " ")).strip()


def _gfm_cell_text(text: str) -> str:
    """单元格压成一行，转义竖线，保证不破坏 GFM 列。"""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text.replace("|", "\\|")


def _cell_text(cell) -> str:
    """保留单元格内段落与嵌套表格的文本。"""
    parts: list[str] = []
    for paragraph in cell.paragraphs:
        text = _clean_inline(paragraph.text)
        if text:
            parts.append(text)
    for table in cell.tables:
        for row in table.rows:
            parts.append(" / ".join(_cell_text(c) for c in row.cells))
    return "\n".join(parts)


def _table_rows(table) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [_gfm_cell_text(_cell_text(cell)) for cell in row.cells]
        if not cells:
            continue
        # row.cells 会把合并区域展开成重复 Cell；用 grid 前后的空位补齐列
        before = getattr(row, "grid_cols_before", 0) or 0
        after = getattr(row, "grid_cols_after", 0) or 0
        cells = [""] * before + cells + [""] * after
        rows.append(cells[:MAX_TABLE_COLS])
        if len(rows) >= MAX_TABLE_ROWS:
            break

    if not rows:
        return []
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows]


def _render_table(rows: list[list[str]], warnings: list[str]) -> str:
    if not rows:
        return ""
    header = rows[0]
    data = rows[1:]
    blocks: list[str] = []
    chunks = [data[i:i + TABLE_BLOCK_ROWS] for i in range(0, len(data), TABLE_BLOCK_ROWS)] or [[]]
    for chunk in chunks:
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in chunk)
        blocks.append("\n".join(lines))
    if len(data) > TABLE_BLOCK_ROWS:
        warnings.append(f"表格超过 {TABLE_BLOCK_ROWS} 行，已按块拆分并重复表头")
    return "\n\n".join(blocks)


def _iter_blocks(document):
    """按文档顺序遍历段落与表格；兼容旧版 python-docx。"""
    iterator = getattr(document, "iter_inner_content", None)
    if callable(iterator):
        yield from iterator()
        return

    # 旧版回退：直接遍历 body 的 w:p / w:tbl
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


class DocxParser(BaseParser):
    name = "docx.python-docx"
    version = "1"
    extensions = frozenset({"docx"})
    label = "Word"

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        try:
            import docx
            from docx.table import Table
        except ImportError as exc:  # pragma: no cover
            raise ParseError(
                "dependency_missing",
                "服务器缺少 python-docx 依赖，无法解析 Word",
                500,
            ) from exc

        try:
            document = docx.Document(BytesIO(raw))
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f"Word 解析失败：{exc}", 422) from exc

        parts: list[str] = []
        warnings: list[str] = []
        paragraph_count = 0
        table_count = 0
        table_rows = 0

        try:
            for block in _iter_blocks(document):
                if isinstance(block, Table):
                    table_count += 1
                    rows = _table_rows(block)
                    table_rows += len(rows)
                    rendered = _render_table(rows, warnings)
                    if rendered:
                        parts.append(rendered)
                    continue

                paragraph_count += 1
                text = _clean_inline(block.text)
                if not text:
                    continue

                style = _style_name(block)
                level = _heading_level(style)
                if level:
                    parts.append(f"{'#' * level} {text}")
                    continue

                bullet = _LIST_BULLET_RE.match(style)
                if bullet:
                    indent = "  " * max(0, int(bullet.group(1) or 1) - 1)
                    parts.append(f"{indent}- {text}")
                    continue

                numbered = _LIST_NUMBER_RE.match(style)
                if numbered:
                    indent = "  " * max(0, int(numbered.group(1) or 1) - 1)
                    parts.append(f"{indent}1. {text}")
                    continue

                if "quote" in style.lower():
                    parts.append(f"> {text}")
                    continue

                parts.append(text)
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f"Word 内容读取失败：{exc}", 422) from exc

        markdown = "\n\n".join(part for part in parts if part.strip())
        if not markdown.strip():
            raise ParseError("no_text", "Word 文档没有可索引的文本")

        images = 0
        try:
            images = len(document.inline_shapes)
        except Exception:  # noqa: BLE001
            images = 0
        if images:
            warnings.append(f"检测到 {images} 张图片，当前版本仅索引文字内容")

        return ParsedDocument(
            markdown=markdown,
            title=derive_title(markdown, filename),
            parser=self.name,
            parser_version=self.version,
            warnings=warnings,
            meta={
                "paragraphs": paragraph_count,
                "tables": table_count,
                "table_rows": table_rows,
                "images": images,
            },
        )
