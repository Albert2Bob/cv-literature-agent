"""
解析器统一契约
==============
所有格式的解析器都实现同一件事：把原始字节转成「Markdown 正文 + 解析元信息」。

设计约束：
  - 解析器只做格式转换，不碰数据库、不碰切片、不碰 Embedding；
  - 解析失败抛 ParseError，由编排层转成统一 API 错误；
  - 解析器可以返回 warnings（例如扫描页、图片未索引、表格被截断），
    前端会展示这些提示，但不影响文档入库。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# 解析逻辑变化时递增；参与「是否需要重新解析/重新 Embedding」的判断
PARSER_VERSION = "1"

_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass
class ParsedDocument:
    """一次解析的完整结果。"""

    markdown: str
    title: str = ""
    parser: str = ""
    parser_version: str = PARSER_VERSION
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class ParseError(Exception):
    """用户可读的解析错误。

    code 用于前端/日志分支，message 直接展示给用户，status_code 映射 HTTP。
    """

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 422,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail or {}


def derive_title(markdown: str, filename: str) -> str:
    """从第一个一级标题推断标题，取不到就用文件名去扩展名。"""
    match = _TITLE_RE.search(markdown or "")
    if match:
        return match.group(1).strip()[:255]
    return filename.rsplit(".", 1)[0][:255]


class BaseParser:
    """解析器基类。

    子类至少设置 name/extensions，并实现 parse()。
    converted=True 表示输出的是「转换得到的 Markdown」，需要走 convert 规范化；
    Markdown/TXT 这类用户原始文本设置 converted=False，只做安全清洗。
    """

    name: str = "base"
    version: str = PARSER_VERSION
    extensions: frozenset[str] = frozenset()
    label: str = "文件"
    converted: bool = True
    legacy: bool = False

    def is_available(self) -> bool:
        """依赖是否就绪（例如旧版 Office 需要 LibreOffice）。"""
        return True

    def unavailable_reason(self) -> str:
        return ""

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:  # pragma: no cover - 接口
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {
            "ext": sorted(self.extensions),
            "label": self.label,
            "parser": self.name,
            "legacy": self.legacy,
            "available": self.is_available(),
            "unavailable_reason": self.unavailable_reason(),
        }
