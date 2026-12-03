"""解析器单元测试（python -m unittest tests.test_parsers）。"""
from __future__ import annotations

import io
import unittest

from app.parsers import guards
from app.parsers.docx_parser import DocxParser
from app.parsers.excel_parser import ExcelParser
from app.parsers.markdown_parser import MarkdownParser
from app.parsers.normalize import normalize_markdown
from app.parsers.text_parser import TextParser


class NormalizeTest(unittest.TestCase):
    def test_safe_keeps_table(self):
        raw = "# 标题\n\n|a|b|\n|1|2|\n"
        self.assertIn("|a|b|", normalize_markdown(raw, "safe"))

    def test_convert_adds_separator(self):
        raw = "#标题\n\n|a|b|\n|1|2|\n"
        text = normalize_markdown(raw, "convert")
        self.assertIn("# 标题", text)
        self.assertIn("| --- | --- |", text)

    def test_code_fence_untouched(self):
        raw = "# 标题\n\n```python\n|not|table|\n```\n"
        text = normalize_markdown(raw, "convert")
        self.assertIn("```python\n|not|table|\n```", text)


class MarkdownTextTest(unittest.TestCase):
    def test_markdown_title(self):
        parsed = MarkdownParser().parse("a.md", "# 文档标题\n\n正文".encode())
        self.assertEqual(parsed.title, "文档标题")

    def test_gbk_text(self):
        raw = ("这是 GBK 编码的正文。\n" * 30).encode("gbk")
        parsed = TextParser().parse("a.txt", raw)
        self.assertIn("GBK", parsed.markdown)
        self.assertTrue(parsed.meta["title_injected"])


class DocxTest(unittest.TestCase):
    def _docx(self):
        import docx

        document = docx.Document()
        document.add_heading("一级标题", level=1)
        document.add_paragraph("表格之前的段落。")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "参数"
        table.cell(0, 1).text = "值"
        table.cell(1, 0).text = "温度"
        table.cell(1, 1).text = "3 ~ 5"
        document.add_paragraph("表格之后的段落。")
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()

    def test_order_and_gfm_table(self):
        parsed = DocxParser().parse("a.docx", self._docx())
        md = parsed.markdown
        self.assertLess(md.index("表格之前的段落"), md.index("| 参数 | 值 |"))
        self.assertLess(md.index("| 参数 | 值 |"), md.index("表格之后的段落"))
        self.assertIn("| --- | --- |", md)

    def test_zip_guard_accepts_docx(self):
        guards.check_magic("docx", self._docx())
        guards.check_zip_safety("docx", self._docx())


class ExcelTest(unittest.TestCase):
    def _xlsx(self):
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "实验结果"
        ws["A1"], ws["B1"], ws["C1"] = "模型", "mAP", "备注"
        ws["A2"], ws["B2"], ws["C2"] = "YOLO", 53.9, "baseline"
        ws.merge_cells("D1:D2")
        ws["D1"] = "共享"
        ws["E1"], ws["E2"] = "占比", 0.25
        ws["E2"].number_format = "0.00%"
        ws2 = wb.create_sheet("消融")
        ws2["A1"], ws2["B1"] = "模块", "mAP"
        ws2["A2"], ws2["B2"] = "+SAM", 52.8
        buffer = io.BytesIO()
        wb.save(buffer)
        return buffer.getvalue()

    def test_sheets_and_formats(self):
        parsed = ExcelParser().parse("a.xlsx", self._xlsx())
        md = parsed.markdown
        self.assertIn("## Sheet: 实验结果", md)
        self.assertIn("## Sheet: 消融", md)
        self.assertIn("25.00%", md)
        self.assertIn("| 共享 |", md)
        self.assertEqual(parsed.meta["sheets"], 2)


class GuardTest(unittest.TestCase):
    def test_bad_pdf_magic(self):
        with self.assertRaises(Exception) as ctx:
            guards.check_magic("pdf", b"not a pdf")
        self.assertEqual(getattr(ctx.exception, "code", ""), "bad_magic")

    def test_binary_as_text(self):
        with self.assertRaises(Exception) as ctx:
            guards.check_magic("txt", b"\x00\x01\x02")
        self.assertEqual(getattr(ctx.exception, "code", ""), "bad_magic")


if __name__ == "__main__":
    unittest.main()
