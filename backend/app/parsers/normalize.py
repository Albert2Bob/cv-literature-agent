"""
文本解码与 Markdown 规范化
==========================
这一层不依赖 Flask / 数据库，全部是纯函数，方便单测。

两种模式：
  - safe：只做字符级清洗（BOM、CRLF、零宽字符、控制字符、行尾空白）。
          用户上传的 .md/.txt 走这里，尽量不改动原有结构。
  - convert：在 safe 基础上，把 DOCX/PDF/XLSX 生成的 Markdown 规范成
          标题、表格、代码围栏都可被现有 split_text 识别的形态。
"""
from __future__ import annotations

import re

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")

_INVISIBLE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u200b-\u200f\u2060\ufeff\u202a-\u202e]"
)
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK = re.compile(r"\n{3,}")
_HEADING = re.compile(r"^( {0,3})(#{1,})([^#\s].*)$")
_LIST_STAR = re.compile(r"^(\s*)[*+](\s+)")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")
_ESCAPE_OR_PIPE = re.compile(r"\\.|\|", re.DOTALL)

_PDF_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """字节流 → (文本, 实际使用的编码)。"""
    for encoding in _ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)"


def clean_text(text: str, *, strip_trailing: bool = True) -> str:
    """字符级清洗，safe/convert 共用。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    # 大多数文档没有零宽/控制字符：先 search，避免对 1MB 文本做两次无谓替换
    if _INVISIBLE.search(text):
        text = _INVISIBLE.sub("", text)
    if strip_trailing:
        text = _TRAILING_SPACE.sub("", text)
    return text


def _is_fence(line: str) -> tuple[str, str] | None:
    match = _FENCE.match(line)
    if not match:
        return None
    return match.group(1), match.group(2)


def _split_table_row(line: str) -> list[str]:
    """按未转义的竖线切分单元格，保留 ``\\|``。"""
    inner = line.strip()
    if not inner.startswith("|"):
        return []
    parts: list[str] = []
    start = 0
    for match in _ESCAPE_OR_PIPE.finditer(inner):
        if match.group() == "|":
            parts.append(inner[start:match.start()])
            start = match.end()
    parts.append(inner[start:])
    if parts and parts[0].strip() == "":
        parts = parts[1:]
    if parts and parts[-1].strip() == "":
        parts = parts[:-1]
    return [part.strip() for part in parts]


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1


def _is_separator(row: list[str]) -> bool:
    return bool(row) and all(_SEPARATOR_CELL.match(cell) for cell in row)


def _format_table_block(block: list[str]) -> list[str]:
    rows = [_split_table_row(line) for line in block]
    rows = [row for row in rows if row]
    if not rows:
        return block

    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]

    if len(rows) >= 2 and _is_separator(rows[1]):
        pass
    elif _is_separator(rows[0]):
        # MarkItDown 有时会输出「空表头 + 分隔行」，去掉空表头
        rows = rows[1:]
        if not rows:
            return []
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        rows.insert(1, ["---"] * width)
    else:
        rows.insert(1, ["---"] * width)

    return ["| " + " | ".join(cell for cell in row) + " |" for row in rows]


def _format_tables(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    fence: str | None = None

    while i < len(lines):
        line = lines[i]
        marker = _is_fence(line)
        if fence is not None:
            out.append(line)
            if marker and marker[0][0] == fence[0] and len(marker[0]) >= len(fence) and not marker[1].strip():
                fence = None
            i += 1
            continue
        if marker is not None:
            fence = marker[0]
            out.append(line)
            i += 1
            continue

        if _is_table_row(line):
            block = []
            while i < len(lines) and _is_table_row(lines[i]):
                block.append(lines[i])
                i += 1
            out.extend(_format_table_block(block))
            continue

        out.append(line)
        i += 1

    return "\n".join(out)


def _normalize_headings(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        match = _HEADING.match(line)
        if match:
            level = min(len(match.group(2)), 6)
            lines.append(f"{match.group(1)}{'#' * level} {match.group(3).strip()}")
        else:
            lines.append(line)
    return "\n".join(lines)


def _normalize_lists(text: str) -> str:
    return "\n".join(_LIST_STAR.sub(r"\1-\2", line) for line in text.split("\n"))


def _ensure_block_spacing(text: str) -> str:
    """标题/表格前后补空行，避免 Markdown 渲染与切分错位。"""
    lines = text.split("\n")
    out: list[str] = []
    fence: str | None = None
    after_fence = False

    for line in lines:
        stripped = line.strip()
        marker = _is_fence(line)

        if fence is not None:
            out.append(line)
            if marker and marker[0][0] == fence[0] and len(marker[0]) >= len(fence) and not marker[1].strip():
                fence = None
                after_fence = True
            continue

        if marker is not None:
            if out and out[-1].strip():
                out.append("")
            fence = marker[0]
            after_fence = False
            out.append(line)
            continue

        if stripped == "":
            out.append("")
            after_fence = False
            continue

        if after_fence:
            if out and out[-1].strip():
                out.append("")
            after_fence = False

        is_heading = bool(re.match(r"^#{1,6}\s", stripped))
        is_table = _is_table_row(line)
        prev = out[-1] if out else ""
        prev_stripped = prev.strip()
        prev_heading = bool(re.match(r"^#{1,6}\s", prev_stripped))
        prev_table = _is_table_row(prev)

        if is_heading:
            if prev_stripped and not prev_heading:
                out.append("")
        elif is_table:
            if prev_stripped and not prev_table:
                out.append("")
        else:
            if prev_heading or prev_table:
                out.append("")

        out.append(line)

    return "\n".join(out)


def normalize_markdown(text: str, mode: str = "safe") -> str:
    """规范化 Markdown。

    Args:
        mode: "safe"（默认，只清洗）或 "convert"（转换格式使用）
    """
    text = clean_text(text, strip_trailing=(mode == "convert"))
    if mode == "convert":
        text = _format_tables(text)
        text = _normalize_headings(text)
        text = _normalize_lists(text)
        text = _ensure_block_spacing(text)
        text = _MULTI_BLANK.sub("\n\n", text)
        text = text.strip("\n")
    return text.rstrip("\n") + "\n" if text.strip() else ""


def normalize_pdf_text(text: str) -> str:
    """PDF 文本的额外清洗：连字、断词、多余空格。"""
    text = clean_text(text)
    for src, dst in _PDF_LIGATURES.items():
        text = text.replace(src, dst)
    # 行尾连字符断词：state-of-the-\nart → state-of-the-art
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MULTI_BLANK.sub("\n\n", text).strip()


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """按字符数截断；返回 (文本, 是否截断)。"""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True
