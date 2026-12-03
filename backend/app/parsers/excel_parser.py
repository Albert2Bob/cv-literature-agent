"""Excel（.xlsx/.xlsm）解析器：多工作表 → Markdown 表格。"""
from __future__ import annotations

import re
from datetime import date, datetime, time
from io import BytesIO

from .base import BaseParser, ParsedDocument, ParseError, derive_title

MAX_SHEETS = 20
MAX_ROWS_PER_SHEET = 2000
MAX_COLS = 30
MAX_CELL_CHARS = 500
TABLE_BLOCK_ROWS = 40

_IMAGE_FORMULA = re.compile(r"^=?(_xlfn\.)?(DISPIMG|IMAGE)\(", re.IGNORECASE)
_PERCENT_FORMAT = re.compile(r"%")


def _format_number(value) -> str:
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.10g}"
    return str(value)


def _format_cell(cell) -> str:
    value = getattr(cell, "value", None)
    if value is None:
        return ""

    if isinstance(value, str) and _IMAGE_FORMULA.match(value.strip()):
        return ""

    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.isoformat(timespec="seconds")

    number_format = str(getattr(cell, "number_format", "") or "")
    if isinstance(value, (int, float)) and _PERCENT_FORMAT.search(number_format):
        try:
            return f"{float(value) * 100:.2f}%"
        except (TypeError, ValueError):
            return str(value)

    if isinstance(value, (int, float)):
        return _format_number(value)

    text = re.sub(r"\s+", " ", str(value)).strip()
    return text[:MAX_CELL_CHARS]


def _escape_md_cell(text: str) -> str:
    return (text or "").replace("|", "\\|")


def _column_label(index: int) -> str:
    label = ""
    value = index
    while value > 0:
        value, rem = divmod(value - 1, 26)
        label = chr(65 + rem) + label
    return label


def _looks_numeric(text: str) -> bool:
    try:
        float(text.replace(",", "").strip())
        return True
    except (TypeError, ValueError):
        return False


def _pick_header(rows: list[list[str]]) -> tuple[list[str], int]:
    """返回 (表头, 数据起始下标)。"""
    first = next((i for i, row in enumerate(rows) if any(row)), None)
    if first is None:
        return [], 0

    row = rows[first]
    non_empty = [cell for cell in row if cell]
    width = max(len(row), 1)
    has_next = first + 1 < len(rows)

    if has_next and len(non_empty) >= 2 and all(not _looks_numeric(cell) for cell in non_empty):
        header = [cell or _column_label(i + 1) for i, cell in enumerate(row)]
    else:
        header = [_column_label(i + 1) for i in range(width)]
        return header, first

    # 表头去重
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in header:
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique.append(name if count == 1 else f"{name}_{count}")
    return unique, first + 1


def _apply_merged_cells(ws, rows: list[list[str]]) -> int:
    """把合并区域左上角的值补到整个区域；返回补全的单元格数。"""
    filled = 0
    try:
        ranges = list(ws.merged_cells.ranges)
    except Exception:  # noqa: BLE001 - read_only 模式可能不支持
        return 0

    for merged in ranges[:500]:
        try:
            top = ws.cell(row=merged.min_row, column=merged.min_col).value
            if top is None:
                continue
            text = _format_cell(ws.cell(row=merged.min_row, column=merged.min_col))
            if not text:
                continue
        except Exception:  # noqa: BLE001
            continue

        for row_idx in range(merged.min_row, min(merged.max_row, len(rows)) + 1):
            for col_idx in range(merged.min_col, min(merged.max_col, MAX_COLS) + 1):
                try:
                    if not rows[row_idx - 1][col_idx - 1]:
                        rows[row_idx - 1][col_idx - 1] = text
                        filled += 1
                except IndexError:
                    break
    return filled


def _render_table(header: list[str], data: list[list[str]], warnings: list[str]) -> str:
    width = len(header)
    chunks = [data[i:i + TABLE_BLOCK_ROWS] for i in range(0, len(data), TABLE_BLOCK_ROWS)] or [[]]
    blocks: list[str] = []
    for chunk in chunks:
        lines = [
            "| " + " | ".join(_escape_md_cell(c) for c in header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        for row in chunk:
            padded = row + [""] * (width - len(row))
            lines.append("| " + " | ".join(_escape_md_cell(c) for c in padded[:width]) + " |")
        blocks.append("\n".join(lines))
    if len(data) > TABLE_BLOCK_ROWS:
        warnings.append(f"表格超过 {TABLE_BLOCK_ROWS} 行，已按块拆分并重复表头")
    return "\n\n".join(blocks)


class ExcelParser(BaseParser):
    name = "xlsx.openpyxl"
    version = "1"
    extensions = frozenset({"xlsx", "xlsm"})
    label = "Excel"

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover
            raise ParseError(
                "dependency_missing",
                "服务器缺少 openpyxl 依赖，无法解析 Excel",
                500,
            ) from exc

        # 小于 5MB 的普通模式可以可靠读取合并单元格；大文件用只读模式控制内存，
        # 此时如果拿不到合并区域，会在 warnings 里说明。
        read_only = len(raw) > 5 * 1024 * 1024
        try:
            workbook = load_workbook(
                BytesIO(raw),
                read_only=read_only,
                data_only=True,
                keep_links=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f"Excel 解析失败：{exc}", 422) from exc

        parts: list[str] = []
        warnings: list[str] = []
        sheet_count = 0
        skipped_hidden = 0
        total_rows = 0
        total_cols = 0
        truncated = False

        try:
            for sheet in workbook.worksheets:
                if sheet.sheet_state != "visible":
                    skipped_hidden += 1
                    continue
                if sheet_count >= MAX_SHEETS:
                    truncated = True
                    break
                sheet_count += 1

                rows: list[list[str]] = []
                max_row = min(getattr(sheet, "max_row", 0) or 0, MAX_ROWS_PER_SHEET)
                max_col = min(getattr(sheet, "max_column", 0) or 0, MAX_COLS)
                if max_row <= 0 or max_col <= 0:
                    continue

                for row in sheet.iter_rows(min_row=1, max_row=max_row, max_col=max_col):
                    values = [_format_cell(cell) for cell in row]
                    rows.append(values)
                    if len(rows) >= MAX_ROWS_PER_SHEET:
                        truncated = True
                        break

                if not rows:
                    continue
                if not read_only:
                    _apply_merged_cells(sheet, rows)
                rows = [row for row in rows if any(row)]
                if not rows:
                    continue

                header, data_start = _pick_header(rows)
                data = rows[data_start:]
                width = max(len(header), max((len(r) for r in data), default=0))
                header = header + [""] * (width - len(header))
                data = [r + [""] * (width - len(r)) for r in data]
                total_rows += len(data)
                total_cols = max(total_cols, width)

                rendered = _render_table(header, data, warnings)
                if rendered:
                    parts.append(f"## Sheet: {sheet.title}\n\n{rendered}")
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f"Excel 内容读取失败：{exc}", 422) from exc
        finally:
            try:
                workbook.close()
            except Exception:  # noqa: BLE001
                pass

        if not parts:
            raise ParseError("no_text", "Excel 没有可索引的内容")

        if skipped_hidden:
            warnings.append(f"跳过 {skipped_hidden} 个隐藏工作表")
        if truncated:
            warnings.append(f"Excel 超过 {MAX_SHEETS} 个工作表或 {MAX_ROWS_PER_SHEET} 行，超出部分未索引")
        if read_only:
            warnings.append("大文件使用只读模式，合并单元格可能未补全")

        return ParsedDocument(
            markdown="\n\n".join(parts),
            title=derive_title("\n\n".join(parts), filename),
            parser=self.name,
            parser_version=self.version,
            warnings=warnings,
            meta={
                "sheets": sheet_count,
                "skipped_hidden": skipped_hidden,
                "rows": total_rows,
                "cols": total_cols,
                "truncated": truncated,
                "read_only": read_only,
            },
        )
