"""轻量 PDF 文本提取。

为什么单独一个模块
==================
论文精读的 PDF 上传（`routes/paper_reader.py`）只需要「从 PDF 里读出文字」，
但原先复用的是 `app.rag_manager.extract_text_from_pdf`，而 `rag_manager`
在模块顶层就 `from app.llm.rag import ...` —— 只要导入它，torch 就会被拉进内存
（约 350~450 MB 常驻），在 2C2G 这类小内存机器上这一点很致命。

这里只依赖 pypdf（懒加载），不导入任何向量模型 / torch，
因此 `RAG_ENABLED=0` 时上传 PDF 也不会破坏「不加载 torch」的约束。
"""
import io


class PDFExtractError(Exception):
    """PDF 解析失败，携带用户可读信息与 HTTP 状态码。"""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def extract_text_from_pdf(raw: bytes) -> str:
    """用 pypdf 逐页提取 PDF 文本。

    Args:
        raw: PDF 文件字节流

    Returns:
        以「## 第 N 页」分节的纯文本；无文字层时返回空串（由调用方判定）

    Raises:
        PDFExtractError: 缺少 pypdf、文件加密或解析失败
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise PDFExtractError(
            "服务器缺少 pypdf 依赖，无法解析 PDF，请先安装 pypdf", 500
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(raw))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001
                raise PDFExtractError("PDF 已加密，无法解析")
        pages = []
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"## 第 {i} 页\n\n{text}")
        return "\n\n".join(pages)
    except PDFExtractError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PDFExtractError(f"PDF 解析失败：{exc}") from exc
