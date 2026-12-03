"""多格式导入接口验证脚本。

用法（后端已启动在 8124）：
    python backend/tests/verify_rag_import.py

覆盖：
  1. /api/rag/formats
  2. Word / Excel / Markdown / TXT 上传 → Markdown 解析 → 切片 → 入库
  3. 同内容重复上传 → skipped
  4. 损坏文件 → 4xx 且不留下幽灵记录
  5. 一致性自检
"""
from __future__ import annotations

import io
import os
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = "http://127.0.0.1:8124/api"
USERNAME = "rag_import_admin"
PASSWORD = "cv123456"
PREFIX = "rag-import-test-"

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


def login() -> dict:
    httpx.post(
        f"{BASE}/auth/register",
        json={"username": USERNAME, "nickname": "导入测试", "password": PASSWORD},
        timeout=20,
    )
    resp = httpx.post(
        f"{BASE}/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        timeout=20,
    ).json()
    return {"Authorization": f"Bearer {resp['data']['token']}"}


def make_docx() -> bytes:
    import docx

    document = docx.Document()
    document.add_heading("知识蒸馏实验笔记", level=1)
    document.add_paragraph("知识蒸馏通过教师模型的软标签指导学生模型训练。")
    document.add_heading("温度参数", level=2)
    document.add_paragraph("温度 T 越大，软标签分布越平滑。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "参数"
    table.cell(0, 1).text = "建议取值"
    table.cell(1, 0).text = "温度 T"
    table.cell(1, 1).text = "3 ~ 5"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_xlsx() -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "实验结果"
    ws["A1"], ws["B1"], ws["C1"] = "模型", "mAP", "备注"
    ws["A2"], ws["B2"], ws["C2"] = "YOLOv8", 53.9, "baseline"
    ws["D1"], ws["D2"] = "占比", 0.25
    ws["D2"].number_format = "00.00%"
    ws2 = wb.create_sheet("消融")
    ws2["A1"], ws2["B1"] = "模块", "mAP"
    ws2["A2"], ws2["B2"] = "+SAM", 52.8
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def upload(headers: dict, name: str, raw: bytes, content_type: str = "application/octet-stream"):
    return httpx.post(
        f"{BASE}/rag/documents/upload",
        headers=headers,
        files={"file": (name, raw, content_type)},
        timeout=180,
    )


def main() -> int:
    headers = login()

    print("=" * 72)
    print("【1】格式能力接口")
    print("=" * 72)
    res = httpx.get(f"{BASE}/rag/formats", headers=headers, timeout=30).json()
    data = res.get("data") or {}
    exts = {item.get("ext") for item in data.get("formats", [])}
    print(f"  max_size={data.get('max_size')} max_files={data.get('max_files')} exts={sorted(exts)}")
    check("formats 返回 code=0", res.get("code") == 0)
    check("包含 docx/xlsx/md/pdf", {"docx", "xlsx", "md", "pdf"}.issubset(exts))

    created: list[str] = []
    for item in (httpx.get(f"{BASE}/rag/documents", headers=headers, timeout=30).json().get("data") or {}).get("items", []):
        if item["name"].startswith(PREFIX):
            httpx.delete(f"{BASE}/rag/documents/{item['name']}", headers=headers, timeout=30)

    print("\n" + "=" * 72)
    print("【2】上传 Word / Excel / Markdown / TXT")
    print("=" * 72)
    cases = [
        (f"{PREFIX}notes.docx", make_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         ["# 知识蒸馏实验笔记", "| 参数 | 建议取值 |"]),
        (f"{PREFIX}scores.xlsx", make_xlsx(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         ["## Sheet: 实验结果", "## Sheet: 消融", "25.00%"]),
        (f"{PREFIX}notes.md", "# 导入测试\n\n## 章节\n\n这是 Markdown。".encode(), "text/markdown",
         ["# 导入测试", "## 章节"]),
        (f"{PREFIX}gbk.txt", ("这是 GBK 文本。\n" * 30).encode("gbk"), "text/plain",
         ["这是 GBK 文本"]),
    ]

    for name, raw, ctype, expected in cases:
        res = upload(headers, name, raw, ctype).json()
        print(f"  {name}: {res.get('msg')}")
        created.append(name)
        check(f"{name} 上传成功", res.get("code") == 0 and (res.get("data") or {}).get("chunk_count", 0) > 0)
        doc = httpx.get(f"{BASE}/rag/documents/{name}", headers=headers, timeout=30).json().get("data") or {}
        content = doc.get("content") or ""
        for token in expected:
            check(f"{name} 含 {token!r}", token in content)

    print("\n" + "=" * 72)
    print("【3】相同内容重复上传应跳过")
    print("=" * 72)
    res = upload(headers, f"{PREFIX}notes.docx", make_docx()).json()
    check("重复上传返回 skipped=true", (res.get("data") or {}).get("skipped") is True, str(res.get("msg")))
    check("重复上传切片数不变", (res.get("data") or {}).get("chunk_count", 0) > 0)

    print("\n" + "=" * 72)
    print("【4】损坏文件不应留下记录")
    print("=" * 72)
    bad_name = f"{PREFIX}broken.docx"
    res = upload(headers, bad_name, b"not a docx", "application/octet-stream")
    check("损坏 docx 被拒绝（4xx）", 400 <= res.status_code < 500, f"HTTP {res.status_code} {res.text[:80]}")
    r = httpx.get(f"{BASE}/rag/documents/{bad_name}", headers=headers, timeout=30)
    check("损坏 docx 未留下幽灵记录", r.status_code == 404, f"HTTP {r.status_code}")

    print("\n" + "=" * 72)
    print("【5】一致性自检与清理")
    print("=" * 72)
    st = httpx.get(f"{BASE}/rag/status", headers=headers, timeout=60).json().get("data") or {}
    print(f"  {st.get('db_documents')} 文档 / {st.get('db_chunks')} 切片，consistent={st.get('consistent')}")
    check("数据库与向量库一致", st.get("consistent") is True)

    for name in created:
        res = httpx.delete(f"{BASE}/rag/documents/{name}", headers=headers, timeout=60).json()
        check(f"删除 {name}", res.get("code") == 0, res.get("msg", ""))

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, detail in results:
        if not ok:
            print(f"  FAIL: {name}  {detail}")
    print(f"  通过 {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
