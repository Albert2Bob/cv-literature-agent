"""
引擎路由（统一入口）
===================

提供两条接口：

    GET /api/ai/engines
        返回四条引擎的元数据。前端「引擎实验室」与路由切换全部由它驱动，
        新增引擎时只改 `app/agent/runtime.py::ENGINE_CATALOG`，不用动前端。

    GET /api/ai/engine/chat?engine=code&message=...&session_id=...
        SSE 流式对话。engine 缺省为 react（与旧行为一致）。

为什么保留老路由：
    `/api/ai/paper_reader/chat/sse` 与 `/api/ai/cv_agent/chat` 是已上线的契约，
    前端旧页面、`backend/tests/verify_stage*.py` 都在用。新路由只是**并行新增**，
    老路由一行不动，出问题时可随时回退。
"""
from flask import Blueprint, jsonify, request

from app.agent.runtime import ENGINE_CATALOG, ENGINE_KEYS, stream_engine
from app.config import Config
from app.logging_conf import get_logger, shorten
from app.utils.sse import sse_response
from app.auth import login_required, authorize_chat, is_guest

engine_bp = Blueprint("engine", __name__)

log = get_logger("routes.engine")

# 默认引擎：与旧版「CV 科研问答智能体」行为一致
DEFAULT_ENGINE = "react"


# ==============================================================
#  引擎目录
# ==============================================================

@engine_bp.route("/api/ai/engines", methods=["GET"])
@login_required
def list_engines():
    """返回全部引擎元数据（前端渲染引擎卡片/切换器用）。"""
    data = []
    for item in ENGINE_CATALOG:
        entry = dict(item)
        # code 引擎被配置关闭时，前端仍展示卡片，但禁用「进入」并说明原因
        if item["key"] == "code" and (is_guest() or not Config.AGENT_CODE_EXEC):
            entry["available"] = False
            entry["unavailable_reason"] = "访客暂不能使用 CodeAgent" if is_guest() else "代码执行已在服务端关闭（AGENT_CODE_EXEC=0）"
        else:
            entry["available"] = True
        data.append(entry)

    return jsonify({
        "code": 0,
        "data": data,
        "default": DEFAULT_ENGINE,
        "model": Config.DEEPSEEK_MODEL,
    })


# ==============================================================
#  对话
# ==============================================================

@engine_bp.route("/api/ai/engine/chat", methods=["GET"])
@login_required
def chat():
    engine = (request.args.get("engine") or DEFAULT_ENGINE).strip()
    message = (request.args.get("message") or "").strip()
    session_id = (request.args.get("session_id") or "").strip()

    if not message:
        log.warning("引擎对话请求缺少 message 参数，已拒绝")
        return {"error": "message is required"}, 400

    if engine not in ENGINE_KEYS:
        log.warning("未知引擎请求: %r（可用: %s）", engine, ENGINE_KEYS)
        return {
            "error": f"未知引擎 {engine!r}",
            "available": ENGINE_KEYS,
        }, 400

    if engine == "code" and (is_guest() or not Config.AGENT_CODE_EXEC):
        log.warning("code 引擎已被配置关闭，拒绝请求")
        return {"error": "代码执行引擎已在服务端关闭（AGENT_CODE_EXEC=0）"}, 403

    denied = authorize_chat(session_id)
    if denied is not None:
        return denied

    context = ""
    if session_id:
        from app.chat_history import build_context, maybe_auto_title, save_message

        context = build_context(session_id)
        save_message(session_id, "user", message)
        maybe_auto_title(session_id, message)
        log.info("引擎对话（多轮）: engine=%s session=%s 上下文=%d 字 问题=%r",
                 engine, session_id, len(context), shorten(message, 40))
    else:
        log.info("引擎对话（单轮）: engine=%s 问题=%r", engine, shorten(message, 40))

    return sse_response(stream_engine, engine, message, context, session_id, guest=is_guest())
