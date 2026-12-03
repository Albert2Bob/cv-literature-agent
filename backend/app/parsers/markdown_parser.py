"""Markdown 解析器：用户原始 Markdown 只做安全清洗，不改表格/标题。"""
from __future__ import annotations

from .base import BaseParser, ParsedDocument, ParseError, derive_title
from .normalize import decode_bytes, normalize_markdown


class MarkdownParser(BaseParser):
    name = "markdown"
    version = "1"
    extensions = frozenset({"md", "markdown"})
    label = "Markdown"
    converted = False

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        text, encoding = decode_bytes(raw)
        markdown = normalize_markdown(text, mode="safe")
        if not markdown.strip():
            raise ParseError("no_text", "Markdown 文件没有可索引的文本")

        return ParsedDocument(
            markdown=markdown,
            title=derive_title(markdown, filename),
            parser=self.name,
            parser_version=self.version,
            meta={"encoding": encoding},
        )
