"""解析器注册表：扩展名 → 解析器。"""
from __future__ import annotations

from .base import BaseParser
from .docx_parser import DocxParser
from .excel_parser import ExcelParser
from .legacy_office import LegacyExcelParser, LegacyWordParser
from .markdown_parser import MarkdownParser
from .pdf_parser import PdfParser
from .text_parser import TextParser

# 这些扩展名是别名，不在前端格式列表里重复展示
_HIDDEN_EXTENSIONS = {"markdown"}


class ParserRegistry:
    def __init__(self) -> None:
        self._by_ext: dict[str, BaseParser] = {}

    def register(self, parser: BaseParser) -> None:
        for ext in parser.extensions:
            self._by_ext[ext.lower()] = parser

    def get(self, ext: str) -> BaseParser | None:
        return self._by_ext.get((ext or "").lower())

    def supported_extensions(self) -> list[str]:
        return sorted(self._by_ext)

    def describe(self) -> list[dict]:
        items = []
        for ext, parser in sorted(self._by_ext.items()):
            if ext in _HIDDEN_EXTENSIONS:
                continue
            items.append(
                {
                    "ext": ext,
                    "label": parser.label,
                    "parser": parser.name,
                    "legacy": parser.legacy,
                    "converted": parser.converted,
                    "available": parser.is_available(),
                    "unavailable_reason": parser.unavailable_reason(),
                }
            )
        return items


def build_registry() -> ParserRegistry:
    registry = ParserRegistry()
    registry.register(MarkdownParser())
    registry.register(TextParser())
    registry.register(PdfParser())
    registry.register(DocxParser())
    registry.register(ExcelParser())
    registry.register(LegacyWordParser())
    registry.register(LegacyExcelParser())
    return registry


registry = build_registry()

__all__ = ["ParserRegistry", "registry", "build_registry"]
