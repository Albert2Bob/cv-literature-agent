"""纯文本解析器：编码兜底；无标题时补一个文档级标题。"""
from __future__ import annotations

import re

from .base import BaseParser, ParsedDocument, ParseError
from .normalize import decode_bytes, normalize_markdown

_MIN_TITLE_INJECT_CHARS = 200
_HAS_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)


class TextParser(BaseParser):
    name = "text"
    version = "1"
    extensions = frozenset({"txt"})
    label = "纯文本"
    converted = False

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        text, encoding = decode_bytes(raw)
        markdown = normalize_markdown(text, mode="safe")
        if not markdown.strip():
            raise ParseError("no_text", "文本文件没有可索引的内容")

        title = filename.rsplit(".", 1)[0][:255]
        warnings: list[str] = []
        injected = False
        if len(markdown) >= _MIN_TITLE_INJECT_CHARS and not _HAS_HEADING.search(markdown):
            # 纯文本没有结构，补一个一级标题，让现有 Markdown 标题切分器
            # 至少有一个文档级边界；正文本身不改写。
            markdown = f"# {title}\n\n{markdown}"
            injected = True
            warnings.append("纯文本没有标题，已自动补充文档标题")

        return ParsedDocument(
            markdown=markdown,
            title=title,
            parser=self.name,
            parser_version=self.version,
            warnings=warnings,
            meta={"encoding": encoding, "title_injected": injected},
        )
