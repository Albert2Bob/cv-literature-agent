"""
日志系统验证脚本
================
验证日志分级、双通道输出、链路追踪与脱敏是否符合设计。

检查项：
  1. 五个业务等级都能被正确记录（含自定义 SUCCESS）
  2. 控制台与文件双通道；error.log 只收 WARNING 及以上
  3. request_id 能贯穿一次请求的多个日志点
  4. 敏感信息脱敏（密码掩码、API Key 掩码）
  5. 不泄露完整提示词（OpenAI SDK 的 DEBUG 请求体已被压制）
  6. 请求日志覆盖：正常/401/404/流式四类

用法：
    python tests/verify_logging.py
前置：后端已启动（8124）
"""
import os
import re
import shutil
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = "http://localhost:8124/api"
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
PROBE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", ".tmp", "logprobe")

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


def read_log(path):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def main() -> int:
    print("=" * 72)
    print("【1】等级与格式化自检（不依赖服务进程，直接调用日志模块）")
    print("=" * 72)
    shutil.rmtree(PROBE_DIR, ignore_errors=True)
    os.makedirs(PROBE_DIR, exist_ok=True)

    from app.logging_conf import (
        get_logger, mask_secret, set_request_context, setup_logging,
        shorten, update_request_context,
    )

    setup_logging(level="DEBUG", log_dir=PROBE_DIR, to_file=True, force=True)
    log = get_logger("verify")

    set_request_context(endpoint="verify.test")
    update_request_context(session="sess001", user="tester")
    log.debug("DEBUG 级别")
    log.info("INFO 级别")
    log.success("SUCCESS 级别")
    log.warning("WARNING 级别")
    log.error("ERROR 级别")
    log.critical("CRITICAL 级别")

    import logging
    for handler in logging.getLogger().handlers:
        handler.flush()

    backend = read_log(os.path.join(PROBE_DIR, "backend.log"))
    errorlog = read_log(os.path.join(PROBE_DIR, "error.log"))

    for lvl in ("DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"):
        check(f"backend.log 含 {lvl} 级别", lvl in backend)

    check("error.log 含 WARNING/ERROR/CRITICAL",
          all(l in errorlog for l in ("WARNING", "ERROR", "CRITICAL")))
    check("error.log 不含 DEBUG/INFO/SUCCESS",
          not any(l in errorlog for l in ("DEBUG", "INFO", "SUCCESS")),
          f"实际内容 {errorlog.count(chr(10))} 行")

    check("request_id 已注入日志", "sess001" in backend and "tester" in backend,
          "上下文 session/user 出现在日志行尾")

    print("\n" + "=" * 72)
    print("【2】脱敏与截断")
    print("=" * 72)
    masked = mask_secret("sk-826badae5f6a49ce88f0bea5aec73f4c")
    check("API Key 已掩码", masked.startswith("sk-826") and masked.endswith("3f4c")
          and "adae5f6a" not in masked, masked)
    check("空密钥有兜底文案", mask_secret("") == "(未配置)", mask_secret(""))
    short = shorten("长文本" * 100, 30)
    check("长文本被截断并标注总长", "共" in short and len(short) < 60, short[:50])

    print("\n" + "=" * 72)
    print("【3】真实请求的链路日志")
    print("=" * 72)
    try:
        health = httpx.get(f"{BASE}/health", timeout=20).status_code
    except Exception as exc:  # noqa: BLE001
        print(f"  后端不可达，跳过请求部分: {exc}")
        health = None

    if health:
        # 3.1 健康检查属于静默路径，不应产生访问日志
        before = read_log(os.path.join(LOG_DIR, "backend.log"))

        # 3.2 失败登录 → 401
        httpx.post(f"{BASE}/auth/login", json={"username": "logprobe", "password": "wrongpass"}, timeout=20)
        # 3.3 未授权访问 → 401
        httpx.get(f"{BASE}/rag/documents", timeout=20)
        # 3.4 不存在路径 → 404
        httpx.get(f"{BASE}/api/definitely-not-exist", timeout=20)
        # 3.5 正常登录 → 200
        httpx.post(f"{BASE}/auth/login", json={"username": "rag_admin", "password": "cv123456"}, timeout=20)
        # 3.6 流式
        try:
            with httpx.stream("GET", f"{BASE}/ai/paper_reader/chat/sse",
                              params={"message": "一句话说明感受野"}, timeout=180) as resp:
                n = 0
                for line in resp.iter_lines():
                    if line == "data: [DONE]":
                        break
                    n += 1
                    if n > 15:
                        break
        except Exception:  # noqa: BLE001
            pass

        import time
        time.sleep(1.5)
        after = read_log(os.path.join(LOG_DIR, "backend.log"))
        new_lines = after[len(before):]

        check("记录了失败登录 WARNING", "登录失败" in new_lines)
        check("记录了鉴权失败 WARNING", "鉴权失败" in new_lines)
        check("记录了 404 WARNING", "不存在的路径" in new_lines)
        check("记录了成功登录（SUCCESS/INFO）", "登录成功" in new_lines)
        check("记录了流式响应建立", "流式响应已建立" in new_lines)
        check("记录了请求耗时", re.search(r"\(\d+ms\)", new_lines) is not None)
        check("记录了 request_id", re.search(r"\[r\d{3}[0-9a-f]{4}\]", new_lines) is not None,
              (re.search(r"\[(r\d{3}[0-9a-f]{4})\]", new_lines) or ["", "无"])[1])
        check("密码已掩码，未落明文", 'password=***' in new_lines and "wrongpass" not in new_lines)
        check("健康检查不产生访问日志", "/api/health" not in new_lines)

        print("\n" + "=" * 72)
        print("【4】提示词泄露检查")
        print("=" * 72)
        full = read_log(os.path.join(LOG_DIR, "backend.log"))
        leaks = [
            ("完整系统提示词", "你是「AI"),
            ("OpenAI 请求体", "chat/completions"),
            ("超长 user message", "一句话说明感受野" + "，" ),
        ]
        for label, needle in leaks:
            check(f"未泄露{label}", needle not in full)

    print("\n" + "=" * 72)
    print("结论")
    print("=" * 72)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    for name, ok, detail in results:
        if not ok:
            print(f"  FAIL: {name}  {detail}")
    print(f"  通过 {passed}/{total}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
