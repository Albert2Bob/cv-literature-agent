"""旧版 Office（.doc/.xls）兼容：检测 LibreOffice，转换成新格式再解析。"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

from .base import BaseParser, ParsedDocument, ParseError
from .docx_parser import DocxParser
from .excel_parser import ExcelParser

_CONVERT_TIMEOUT = 45


def soffice_path() -> str:
    return shutil.which("soffice") or shutil.which("libreoffice") or ""


def _convert(raw: bytes, ext: str, target_ext: str) -> bytes:
    binary = soffice_path()
    if not binary:
        raise ParseError(
            "legacy_format",
            f"旧版 .{ext} 需要 LibreOffice 转换；建议另存为 .{target_ext} 后导入",
            422,
        )

    with tempfile.TemporaryDirectory(prefix="rag-office-") as tmp:
        src = os.path.join(tmp, f"input.{ext}")
        with open(src, "wb") as handle:
            handle.write(raw)
        try:
            subprocess.run(
                [
                    binary,
                    "--headless",
                    "--norestore",
                    "--convert-to",
                    target_ext,
                    "--outdir",
                    tmp,
                    src,
                ],
                check=False,
                timeout=_CONVERT_TIMEOUT,
                capture_output=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise ParseError("corrupt_file", f".{ext} 转换超时，请尝试另存为 .{target_ext}", 422) from exc
        except Exception as exc:  # noqa: BLE001
            raise ParseError("corrupt_file", f".{ext} 转换失败：{exc}", 422) from exc

        out = os.path.join(tmp, f"input.{target_ext}")
        if not os.path.exists(out):
            raise ParseError(
                "legacy_format",
                f"未能把 .{ext} 转换成 .{target_ext}，请尝试另存为 .{target_ext}",
                422,
            )
        with open(out, "rb") as handle:
            return handle.read()


class _LegacyParser(BaseParser):
    source_ext = "doc"
    target_ext = "docx"
    delegate: BaseParser
    legacy = True

    def is_available(self) -> bool:
        return bool(soffice_path())

    def unavailable_reason(self) -> str:
        return "需要安装 LibreOffice（soffice）后才能解析旧版 Office 文件"

    def parse(self, filename: str, raw: bytes) -> ParsedDocument:
        converted = _convert(raw, self.source_ext, self.target_ext)
        parsed = self.delegate.parse(filename, converted)
        parsed.warnings.append(f"已通过 LibreOffice 转换 .{self.source_ext} → .{self.target_ext}")
        parsed.meta["legacy_converted"] = True
        parsed.meta["legacy_from"] = self.source_ext
        return parsed


class LegacyWordParser(_LegacyParser):
    name = "doc.legacy"
    version = "1"
    extensions = frozenset({"doc"})
    label = "Word (旧版)"
    source_ext = "doc"
    target_ext = "docx"
    delegate = DocxParser()


class LegacyExcelParser(_LegacyParser):
    name = "xls.legacy"
    version = "1"
    extensions = frozenset({"xls"})
    label = "Excel (旧版)"
    source_ext = "xls"
    target_ext = "xlsx"
    delegate = ExcelParser()
