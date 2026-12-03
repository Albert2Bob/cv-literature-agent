"""
文件守卫
========
在进入解析器之前做「便宜且确定」的检查，避免把明显不合法的文件送进
python-docx / openpyxl / pypdf：

  - 文件大小
  - 文件名（只取 basename，禁止路径穿越）
  - 扩展名
  - 魔数（扩展名与内容必须一致）
  - docx/xlsx 的 zip 安全（条目数、解压体积、压缩比）

这里不读取文档内容，也不做业务错误码之外的判断。
"""
from __future__ import annotations

import zipfile
from io import BytesIO

from .base import ParseError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024          # 单文件 20MB
MAX_ZIP_UNCOMPRESSED = 200 * 1024 * 1024     # docx/xlsx 解压后上限
MAX_ZIP_ENTRIES = 5000                       # 条目数上限
MAX_ZIP_RATIO = 100                          # 解压/压缩比上限
MAX_FILENAME_CHARS = 200

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"
ZIP_EMPTY_MAGIC = b"PK\x05\x06"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def normalize_filename(filename: str) -> str:
    """只保留文件名，去掉路径与 NUL，限制长度。"""
    safe = (filename or "").strip().replace("\\", "/").split("/")[-1]
    safe = safe.replace("\x00", "").strip()
    return safe[:MAX_FILENAME_CHARS]


def get_extension(filename: str) -> str:
    name = (filename or "").strip()
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def check_size(raw: bytes) -> None:
    if len(raw) == 0:
        raise ParseError("empty_file", "文件为空", 400)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ParseError(
            "too_large",
            f"文件超过上限 {MAX_UPLOAD_BYTES // 1024 // 1024}MB",
            413,
        )


def check_magic(ext: str, raw: bytes) -> None:
    """扩展名与文件头必须匹配；不匹配时不要继续解析。"""
    if ext == "pdf":
        if not raw[:1024].lstrip().startswith(PDF_MAGIC):
            raise ParseError("bad_magic", "文件内容与 .pdf 扩展名不匹配，请确认文件未损坏", 415)
        return

    if ext in {"docx", "xlsx", "xlsm"}:
        if not (raw.startswith(ZIP_MAGIC) or raw.startswith(ZIP_EMPTY_MAGIC)):
            raise ParseError("bad_magic", f"文件内容与 .{ext} 扩展名不匹配", 415)
        return

    if ext in {"doc", "xls"}:
        if not raw.startswith(OLE_MAGIC):
            raise ParseError("bad_magic", f"文件内容与 .{ext} 扩展名不匹配", 415)
        return

    if ext in {"md", "markdown", "txt"}:
        # 纯文本里出现 NUL 基本可以判定是二进制文件被改了扩展名
        if b"\x00" in raw[:8192]:
            raise ParseError("bad_magic", "文件看起来不是纯文本，请确认扩展名", 415)
        if raw[:8] in {PDF_MAGIC, ZIP_MAGIC} or raw.startswith(OLE_MAGIC):
            raise ParseError("bad_magic", "文件看起来是二进制格式，请确认扩展名", 415)
        return


def check_zip_safety(ext: str, raw: bytes) -> None:
    """docx/xlsx 的 zip 安全检查，同时确认内部结构。"""
    if ext not in {"docx", "xlsx", "xlsm"}:
        return

    try:
        with zipfile.ZipFile(BytesIO(raw)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise ParseError("zip_bomb", "文件内部条目过多，已拒绝", 413)

            total = sum(i.file_size for i in infos)
            compressed = sum(i.compress_size for i in infos) or 1
            if total > MAX_ZIP_UNCOMPRESSED or total / compressed > MAX_ZIP_RATIO:
                raise ParseError("zip_bomb", "文件解压后体积异常，已拒绝", 413)

            names = {i.filename for i in infos}
            # 防止 zip 内路径穿越（虽然本项目不落盘解压，仍做显式拒绝）
            if any(n.startswith("/") or ".." in n.replace("\\", "/").split("/") for n in names):
                raise ParseError("bad_magic", "文件内部路径异常，已拒绝", 415)

            if "[Content_Types].xml" not in names:
                raise ParseError("corrupt_file", "文件结构不完整，可能已损坏", 422)

            if ext == "docx" and "word/document.xml" not in names:
                raise ParseError("bad_magic", "文件内容与 .docx 扩展名不匹配", 415)
            if ext in {"xlsx", "xlsm"} and "xl/workbook.xml" not in names:
                raise ParseError("bad_magic", f"文件内容与 .{ext} 扩展名不匹配", 415)
    except ParseError:
        raise
    except zipfile.BadZipFile as exc:
        raise ParseError("corrupt_file", "压缩包结构损坏，无法解析", 422) from exc
    except Exception as exc:  # noqa: BLE001 - 结构异常统一转成可读错误
        raise ParseError("corrupt_file", f"文件结构异常：{exc}", 422) from exc
