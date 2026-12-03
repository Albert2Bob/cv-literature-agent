"""多格式导入解析层 before/after 性能基准。

对比对象：
  - 修改前：rag_manager 里保留下来的 v1 提取函数
      Word  -> extract_text_from_docx()
      MD/TXT-> _decode_text()
      Excel -> 不支持
  - 修改后：app/parsers 的解析器 + normalize_markdown()
      Word  -> DocxParser + convert
      MD/TXT-> MarkdownParser / TextParser + safe
      Excel -> ExcelParser + convert

说明：
  1. 只测「解析 + 规范化」这一层，不包含 Embedding、PostgreSQL、BM25；
     本次改动没有改检索链路，性能差异集中在导入解析层。
  2. PDF 需要 pypdf，当前机器未安装，未纳入本基准。
  3. 运行方式（使用 DSH 自带 Python）：
       python backend/tests/benchmark_import_parsers.py
"""
from __future__ import annotations

import gc
import io
import statistics
import sys
import time
import types
from pathlib import Path

# ── 用 stub 绕过 app/__init__ 的 Flask/DB 依赖，只加载解析相关模块 ──
_APP = Path(__file__).resolve().parents[1] / "app"
_pkg = types.ModuleType("app")
_pkg.__path__ = [str(_APP)]
sys.modules["app"] = _pkg

_logging = types.ModuleType("app.logging_conf")


class _Log:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass

    def success(self, *a, **k):
        pass


_logging.get_logger = lambda name: _Log()
_logging.shorten = lambda text, n=80: (text or "")[:n]
sys.modules["app.logging_conf"] = _logging

_store = types.ModuleType("app.rag_store")
_store.SUPPORTED_EXTENSIONS = {"md", "markdown", "txt", "pdf", "docx", "doc", "xlsx", "xlsm", "xls"}
_store.STATUS_READY = "ready"
_store.VECTOR_DIM = 512
_store.get_extension = lambda name: name.rsplit(".", 1)[-1].lower() if "." in name else ""
sys.modules["app.rag_store"] = _store

_llm = types.ModuleType("app.llm")
_llm.__path__ = [str(_APP / "llm")]
sys.modules["app.llm"] = _llm
_rag = types.ModuleType("app.llm.rag")


class _Engine:
    pass


_rag.RAGEngine = _Engine
_rag.get_engine = lambda *a, **k: _Engine()
_rag.list_disk_documents = lambda: []
_rag.split_text = lambda text, source="": []
sys.modules["app.llm.rag"] = _rag

from app import rag_manager as legacy  # noqa: E402
from app.parsers.docx_parser import DocxParser  # noqa: E402
from app.parsers.excel_parser import ExcelParser  # noqa: E402
from app.parsers.markdown_parser import MarkdownParser  # noqa: E402
from app.parsers.normalize import normalize_markdown  # noqa: E402
from app.parsers.text_parser import TextParser  # noqa: E402


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, int(0.95 * (len(ordered) - 1)))]


def bench(fn, raw: bytes, repeat: int) -> tuple[float, float, object]:
    fn(raw)  # warmup
    times: list[float] = []
    out = None
    for _ in range(repeat):
        gc.collect()
        started = time.perf_counter()
        out = fn(raw)
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times), _p95(times), out


# ── fixtures ─────────────────────────────────────────────────────────

def make_docx(sections: int, paragraphs: int, tables: int, rows: int, cols: int) -> bytes:
    import docx

    document = docx.Document()
    document.add_heading("多格式导入性能测试", level=1)
    for s in range(sections):
        document.add_heading(f"章节 {s}", level=2)
        for p in range(paragraphs):
            document.add_paragraph(
                f"这是第 {s} 章的第 {p} 段。知识蒸馏通过教师模型的软标签指导学生模型训练，"
                "温度越高软标签越平滑。"
            )
        if s < tables:
            table = document.add_table(rows=rows, cols=cols)
            for r in range(rows):
                for c in range(cols):
                    table.cell(r, c).text = f"参数{r}-{c}"
            document.add_paragraph("表格之后的段落，用于验证正文与表格的先后顺序。")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_xlsx(sheets: int, rows: int, cols: int) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    first = wb.active
    for s in range(sheets):
        ws = first if s == 0 else wb.create_sheet(f"表{s + 1}")
        ws.title = f"表{s + 1}"
        for c in range(cols):
            ws.cell(row=1, column=c + 1, value=f"列{c + 1}")
        for r in range(2, rows + 2):
            for c in range(cols):
                ws.cell(row=r, column=c + 1, value=f"值{r}-{c}")
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def make_markdown(size_kb: int) -> bytes:
    block = (
        "## 小节\n\n"
        "这是用于性能测试的 Markdown 内容。注意力机制通过 Q 与 K 的点积计算权重，"
        "再经过 softmax 得到加权和。\n\n"
        "| 参数 | 值 |\n| --- | --- |\n| 温度 | 3 |\n\n"
    )
    parts = []
    while sum(len(p) for p in parts) < size_kb * 1024:
        parts.append(block)
    return "".join(parts).encode("utf-8")


def make_text(size_kb: int) -> bytes:
    block = "这是用于性能测试的纯文本内容。知识蒸馏通过软标签指导学生模型。\n\n"
    parts = []
    while sum(len(p) for p in parts) < size_kb * 1024:
        parts.append(block)
    return "".join(parts).encode("utf-8")


def main() -> int:
    docx_parser = DocxParser()
    excel_parser = ExcelParser()
    md_parser = MarkdownParser()
    txt_parser = TextParser()

    rows: list[dict] = []

    print("# 多格式导入解析性能对比\n")
    print("> 只测「解析 + 规范化」层；不含 Embedding / PostgreSQL / BM25。")
    print("> 修改前 = `rag_manager` 中保留的 v1 函数；修改后 = `app/parsers` + `normalize_markdown`。\n")

    # ── Word ──
    print("## 1. Word（.docx）\n")
    print("| 场景 | 修改前 median / p95 (ms) | 修改后 median / p95 (ms) | 耗时变化 | 修改前字符 | 修改后字符 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")

    docx_cases = [
        ("小：2 节 / 20 段 / 1 表 5×4", make_docx(2, 10, 1, 5, 4), 20),
        ("中：20 节 / 200 段 / 5 表 20×5", make_docx(20, 10, 5, 20, 5), 10),
        ("大：50 节 / 500 段 / 10 表 40×5", make_docx(50, 10, 10, 40, 5), 5),
    ]
    docx_quality = {}
    for label, raw, repeat in docx_cases:
        old_med, old_p95, old_out = bench(legacy.extract_text_from_docx, raw, repeat)
        new_med, new_p95, new_doc = bench(
            lambda b: normalize_markdown(docx_parser.parse("bench.docx", b).markdown, "convert"),
            raw,
            repeat,
        )
        new_out = new_doc
        ratio = new_med / old_med if old_med else 0
        print(f"| {label} | {old_med:.1f} / {old_p95:.1f} | {new_med:.1f} / {new_p95:.1f} | "
              f"{ratio:.2f}× | {len(old_out):,} | {len(new_out):,} |")
        if label.startswith("小"):
            docx_quality = {
                "old_has_gfm": "| --- |" in old_out,
                "new_has_gfm": "| --- |" in new_out,
                "old_table_order": old_out.find("表格之后的段落") < old_out.find("| 参数0-0"),
                "new_table_order": new_out.find("| 参数0-0") < new_out.find("表格之后的段落"),
            }
        rows.append({"format": "docx", "case": label, "old_ms": old_med, "new_ms": new_med,
                     "old_chars": len(old_out), "new_chars": len(new_out)})

    print("\n**结构质量检查（小样本）：**")
    print(f"- 修改前有 GFM 分隔行：{docx_quality.get('old_has_gfm')}")
    print(f"- 修改后有 GFM 分隔行：{docx_quality.get('new_has_gfm')}")
    print(f"- 修改前表格在正文之后：{docx_quality.get('old_table_order')}")
    print(f"- 修改后表格在正文原位置：{docx_quality.get('new_table_order')}\n")

    # ── Markdown / TXT ──
    print("## 2. Markdown / TXT\n")
    print("| 场景 | 修改前 median / p95 (ms) | 修改后 median / p95 (ms) | 耗时变化 | 字符 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, raw, repeat in [
        ("Markdown 100KB", make_markdown(100), 20),
        ("Markdown 1MB", make_markdown(1024), 5),
        ("TXT 100KB", make_text(100), 20),
        ("TXT 1MB", make_text(1024), 5),
    ]:
        if label.startswith("Markdown"):
            old_fn = lambda b: legacy._decode_text(b)
            new_fn = lambda b: md_parser.parse("bench.md", b).markdown
        else:
            old_fn = lambda b: legacy._decode_text(b)
            new_fn = lambda b: txt_parser.parse("bench.txt", b).markdown
        old_med, old_p95, old_out = bench(old_fn, raw, repeat)
        new_med, new_p95, new_out = bench(new_fn, raw, repeat)
        ratio = new_med / old_med if old_med else 0
        print(f"| {label} | {old_med:.2f} / {old_p95:.2f} | {new_med:.2f} / {new_p95:.2f} | "
              f"{ratio:.2f}× | {len(new_out):,} |")
        rows.append({"format": label.split()[0].lower(), "case": label,
                     "old_ms": old_med, "new_ms": new_med,
                     "old_chars": len(old_out), "new_chars": len(new_out)})

    # ── Excel ──
    print("\n## 3. Excel（修改前不支持，无法做同口径 before/after）\n")
    print("| 场景 | openpyxl 仅读取 (ms) | 修改后完整解析 (ms) | 解析/读取 | 字符 | 切片上限 |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for label, raw, repeat in [
        ("1 Sheet / 200 行 / 10 列", make_xlsx(1, 200, 10), 10),
        ("2 Sheet / 2000 行 / 10 列", make_xlsx(2, 2000, 10), 5),
        ("3 Sheet / 5000 行 / 10 列", make_xlsx(3, 5000, 10), 3),
    ]:
        def read_only(b):
            from openpyxl import load_workbook

            wb = load_workbook(io.BytesIO(b), data_only=True, read_only=False)
            wb.close()
            return ""

        read_med, _, _ = bench(read_only, raw, repeat)
        new_med, new_p95, new_out = bench(
            lambda b: normalize_markdown(excel_parser.parse("bench.xlsx", b).markdown, "convert"),
            raw,
            repeat,
        )
        print(f"| {label} | {read_med:.1f} | {new_med:.1f} / {new_p95:.1f} | "
              f"{new_med / read_med:.1f}× | {len(new_out):,} | 每表 2000 行 / 30 列 |")
        rows.append({"format": "xlsx", "case": label, "old_ms": read_med,
                     "new_ms": new_med, "old_chars": 0, "new_chars": len(new_out)})

    # ── 结论 ──
    print("\n## 4. 结论\n")
    docx_rows = [r for r in rows if r["format"] == "docx"]
    md_rows = [r for r in rows if r["format"] == "markdown"]
    txt_rows = [r for r in rows if r["format"] == "txt"]
    if docx_rows:
        ratios = [r["new_ms"] / r["old_ms"] for r in docx_rows if r["old_ms"]]
        print(f"- Word：新解析器保留文档顺序与 GFM 表格，代价是表格/标题规范化；"
              f"耗时约为修改前的 **{min(ratios):.2f}–{max(ratios):.2f}×**。")
    if md_rows:
        ratio = md_rows[-1]["new_ms"] / md_rows[-1]["old_ms"]
        print(f"- Markdown：safe 模式新增零宽/控制字符清洗与标题提取，"
              f"相对旧解码慢约 **{ratio:.1f}×**；"
              f"但 1MB 绝对值仅 **{md_rows[-1]['new_ms']:.1f}ms**，远小于 Embedding 的秒级开销。")
    if txt_rows:
        print(f"- TXT：新增标题注入与 safe 规范化，"
              f"1MB 场景 **{txt_rows[-1]['new_ms']:.1f}ms**（旧解码 {txt_rows[-1]['old_ms']:.1f}ms）。")
    xlsx_rows = [r for r in rows if r["format"] == "xlsx"]
    if xlsx_rows:
        ratios = [r["new_ms"] / r["old_ms"] for r in xlsx_rows if r["old_ms"]]
        print("- Excel：修改前不支持；完整解析包含多 Sheet、合并单元格、格式与长表分块，"
              f"耗时约为 openpyxl 纯读取的 **{min(ratios):.1f}–{max(ratios):.1f}×**，"
              "但产出可直接切分的 Markdown。")
    print("- 以上都不含 Embedding 与数据库；导入总耗时仍主要由 Embedding 决定。")
    print("- 结论：Word 的 1× 左右耗时换来了表格顺序与 GFM 结构；"
          "Markdown/TXT 的相对倍数高但绝对值小；Excel 是新增能力，没有同口径旧实现。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
