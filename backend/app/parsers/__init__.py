"""多格式文档解析层。

对外只暴露三样东西：
  - ``registry``：扩展名 → 解析器
  - ``ParsedDocument`` / ``ParseError``：统一结果与错误
  - ``normalize_markdown``：解析后的统一规范化
"""
from .base import ParsedDocument, ParseError
from .normalize import normalize_markdown
from .registry import registry

__all__ = ["ParsedDocument", "ParseError", "normalize_markdown", "registry"]
