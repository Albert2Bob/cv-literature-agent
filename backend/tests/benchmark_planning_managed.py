"""
planning / managed_agents 性能实验
=================================

目的：给「加入 planning 与 managed_agents 之后，到底改善了什么」一个可复现的答案。

两组对照：

  D（委派 / 上下文隔离）
    同一道「检索三年 3DGS 论文并汇总」的任务：
      baseline  ：主 Agent 自己连续调用 3 次检索，长结果全部堆进主记忆；
      delegate  ：检索交给 literature_scout，主 Agent 只收一份报告。
    关注：主 Agent 的 prompt 峰值 / 总量、步数、工具调用次数；子 Agent 的额外开销。

  P（计划 / 复杂任务收敛）
    同一道「多约束实验方案」的任务：
      baseline  ：直接开做；
      plan      ：planning_interval=2，首步计划 + 第 3 步更新计划。
    关注：总 token、步数、约束覆盖率（显存 / 消融 / 复现）、有效工具调用。

两种模式：

  python tests/benchmark_planning_managed.py            # 离线、确定性、不耗 API
  python tests/benchmark_planning_managed.py --live     # 真实 DeepSeek（需要 .env 的 Key）

离线模式用 ScriptedModel 固定动作序列，衡量的是**引擎结构造成的上下文/步数差异**；
在线模式用 urllib 直连 OpenAI 兼容端点（不依赖 openai SDK），拿到真实的 usage token。

结果写入 `output/planning_managed_bench/`（已 gitignore），同时打印 Markdown 表格。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
sys.path.insert(0, BACKEND_DIR)

from app.agent.agents import ToolCallingAgent  # noqa: E402
from app.agent.managed import DelegationLimits  # noqa: E402
from app.agent.models import Model, ScriptedModel  # noqa: E402
from app.agent.prompts import RESEARCH_INSTRUCTIONS  # noqa: E402
from app.agent.runtime import SCOUT_INSTRUCTIONS  # noqa: E402
from app.agent.tools import Tool  # noqa: E402
from app.agent.types import (  # noqa: E402
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    TokenUsage,
)


# ==============================================================
#  测试工具
# ==============================================================

PAPERS_BY_YEAR = {
    "2023": [
        {
            "title": "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
            "venue": "SIGGRAPH 2023",
            "contribution": "用各向异性 3D 高斯显式表达场景，配合可微光栅化，实现实时新视角合成。",
            "limitation": "显存随高斯数量线性增长；无界场景需要额外密化与剪枝策略。",
        },
        {
            "title": "3DGS-Accel: Faster Training for Gaussian Splatting",
            "venue": "arXiv 2023",
            "contribution": "通过分块光栅化与更紧的密度控制减少训练迭代与显存占用。",
            "limitation": "加速依赖自定义 CUDA kernel；跨平台部署成本高。",
        },
        {
            "title": "Sparse-View 3DGS with Depth Priors",
            "venue": "arXiv 2023",
            "contribution": "引入单目深度先验缓解稀疏视角下的几何塌陷。",
            "limitation": "深度先验误差会直接传导到高斯位置，纹理弱区域仍不稳定。",
        },
    ],
    "2024": [
        {
            "title": "SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction",
            "venue": "CVPR 2024",
            "contribution": "在高斯上施加表面对齐正则，使 3DGS 能抽取高质量网格。",
            "limitation": "依赖较密的初始化点云；薄结构与大平面重建仍不稳定。",
        },
        {
            "title": "2D Gaussian Splatting for Geometrically Accurate Radiance Fields",
            "venue": "SIGGRAPH 2024",
            "contribution": "用 2D 高斯面元替代 3D 椭球，提升表面几何精度与渲染一致性。",
            "limitation": "训练时间与实现复杂度高于原始 3DGS；动态场景支持有限。",
        },
        {
            "title": "Dynamic 3DGS: Deformable Gaussians for Dynamic Scenes",
            "venue": "arXiv 2024",
            "contribution": "用变形场驱动高斯随时间运动，支持单目视频重建动态场景。",
            "limitation": "拓扑变化与遮挡区域容易产生拖影；训练需要较长视频。",
        },
    ],
    "2025": [
        {
            "title": "Recent Advances in 3D Gaussian Splatting: A Survey",
            "venue": "arXiv 2025",
            "contribution": "系统梳理 3DGS 的表示、加速、动态场景与下游应用，并给出统一评测口径。",
            "limitation": "综述本身不提出新方法；不同工作的评测设置差异较大，横向比较需谨慎。",
        },
        {
            "title": "Compact 3DGS: Pruning and Quantization for Edge Devices",
            "venue": "arXiv 2025",
            "contribution": "结合剪枝与量化把 3DGS 模型压缩到可在边缘设备实时渲染。",
            "limitation": "压缩会损失高频细节；量化对球谐系数较敏感。",
        },
        {
            "title": "3DGS-SLAM: Gaussian Splatting for Dense SLAM",
            "venue": "arXiv 2025",
            "contribution": "把高斯地图嵌入 SLAM 后端，联合优化位姿与场景表示。",
            "limitation": "回环检测仍依赖传统视觉前端；大尺度场景漂移明显。",
        },
    ],
}
PAPERS = [paper for items in PAPERS_BY_YEAR.values() for paper in items]


def papers_for_year(year: str) -> list[dict]:
    return PAPERS_BY_YEAR.get(year, PAPERS)


def paper_text(cursor: str) -> str:
    """模拟一次按游标检索：返回该年 3 条长结果 + 下一次游标（强制串行）。"""
    year = str(cursor).strip()
    items = papers_for_year(year)
    next_cursor = {"2023": "2024", "2024": "2025"}.get(year, "done")
    lines = [f"检索游标：{year}", f"共 {len(items)} 条结果（来自 arXiv / Semantic Scholar）："]
    for index, paper in enumerate(items, 1):
        lines.append(
            f"\n[{index}] {paper['title']}\n"
            f"    年份：{year}    发表：{paper['venue']}\n"
            f"    摘要：{paper['contribution']}\n"
            f"    方法细节：输入为多视角图像与稀疏 SfM 点云；使用各向异性高斯/面元表示场景，"
            f"通过可微光栅化与自适应密度控制优化位置、协方差、不透明度与球谐颜色；"
            f"损失由 L1 重建项与 D-SSIM 项组成；训练采用 Adam，学习率按位置/颜色分组衰减。\n"
            f"    实验：在 NeRF Synthetic、Mip-NeRF 360、Tanks & Temples、Deep Blending 上评测；"
            f"报告 PSNR / SSIM / LPIPS / 训练时长 / 显存占用，并与 Instant-NGP、Plenoxels、"
            f"Mip-NeRF 360、Point-NeRF 对比；给出消融实验与失败案例分析。\n"
            f"    局限：{paper['limitation']}\n"
            f"    备注：本条结果包含较长的实验细节，用于模拟真实检索 API 的冗长返回。"
        )
    lines.append(f"\nNEXT_CURSOR: {next_cursor}")
    return "\n".join(lines)


class PaperSearchTool(Tool):
    name = "search_papers"
    description = "按游标检索 3DGS 论文：参数 cursor 从 2023 开始，返回值末尾的 NEXT_CURSOR 是下一次游标，done 表示结束。"
    inputs = {"cursor": {"type": "string", "description": "检索游标：2023 / 2024 / 2025"}}
    output_type = "string"

    def __init__(self):
        self.calls: list[str] = []
        super().__init__()

    def forward(self, cursor: str) -> str:
        self.calls.append(cursor)
        return paper_text(cursor)


class CalcTool(Tool):
    name = "calc"
    description = "计算一个算术表达式，支持 + - * / ** 与括号。用于显存/参数量估算。"
    inputs = {"expr": {"type": "string", "description": "算术表达式，例如 24*1024"}}
    output_type = "number"

    def __init__(self):
        self.calls: list[str] = []
        super().__init__()

    def forward(self, expr: str) -> float:
        self.calls.append(expr)
        return _safe_eval(expr)


class GpuStatusTool(Tool):
    name = "gpu_status"
    description = "查询本机 GPU 型号与显存。返回型号、总显存、当前占用。"
    inputs: dict[str, dict[str, Any]] = {}
    output_type = "string"

    def forward(self) -> str:
        return "RTX 4090, 总显存 24 GB, 当前占用 0.8 GB, 驱动 550.54"


def _safe_eval(expr: str) -> float:
    """只允许算术 AST 的极简求值器，避免把 eval 带进测试脚本。"""
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
               ast.Load, ast.Mod, ast.FloorDiv)
    tree = ast.parse(expr, mode="eval")

    def walk(node):
        if not isinstance(node, allowed):
            raise ValueError(f"不支持的表达式节点: {type(node).__name__}")
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                   ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b,
                   ast.FloorDiv: lambda a, b: a // b}
            return ops[type(node.op)](left, right)
        raise ValueError(f"不支持的表达式: {expr}")

    return walk(tree)


# ==============================================================
#  记录型模型：包一层，记录每次调用的 token / 字符 / 延迟
# ==============================================================

@dataclass
class CallRecord:
    prompt_tokens: int | None
    completion_tokens: int | None
    prompt_chars: int
    latency_ms: int
    tool_calls: int


class RecordingModel(Model):
    """把一个后端模型包起来，记录每次 generate 的开销；后端可以是 ScriptedModel 或 HttpModel。"""

    def __init__(self, backend: Model, label: str, record_tokens: bool = True):
        super().__init__(
            model_id=backend.model_id,
            temperature=backend.temperature,
            max_tokens=backend.max_tokens,
        )
        self.backend = backend
        self.label = label
        self.record_tokens = record_tokens
        self.calls: list[CallRecord] = []

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        # 与真实请求体同口径：包含工具 schema 与 stop
        payload = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            tools_to_call_from=tools_to_call_from,
            tool_choice="auto",
        )
        prompt_chars = len(json.dumps(payload, ensure_ascii=False))
        started = time.perf_counter()
        message = self.backend.generate(
            messages, stop_sequences=stop_sequences, tools_to_call_from=tools_to_call_from, **kwargs
        )
        elapsed = int((time.perf_counter() - started) * 1000)
        usage = message.token_usage if self.record_tokens else None
        self.calls.append(CallRecord(
            prompt_tokens=usage.input_tokens if usage else None,
            completion_tokens=usage.output_tokens if usage else None,
            prompt_chars=prompt_chars,
            latency_ms=elapsed,
            tool_calls=len(message.tool_calls or []),
        ))
        return message

    def summary(self) -> dict:
        tokens = [c.prompt_tokens for c in self.calls if c.prompt_tokens is not None]
        return {
            "calls": len(self.calls),
            "prompt_tokens_sum": sum(tokens) if tokens else None,
            "prompt_tokens_peak": max(tokens) if tokens else None,
            "completion_tokens_sum": (
                sum(c.completion_tokens for c in self.calls if c.completion_tokens is not None)
                if tokens else None
            ),
            "prompt_chars_sum": sum(c.prompt_chars for c in self.calls),
            "prompt_chars_peak": max((c.prompt_chars for c in self.calls), default=0),
            "latency_ms": sum(c.latency_ms for c in self.calls),
        }


# ==============================================================
#  真实模型：urllib 直连 OpenAI 兼容端点（不依赖 openai SDK）
# ==============================================================

class HttpModel(Model):
    def __init__(self, model_id: str, api_base: str, api_key: str, temperature: float = 0.2,
                 max_tokens: int = 900, timeout: float = 120.0):
        super().__init__(model_id=model_id, temperature=temperature, max_tokens=max_tokens)
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        payload = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            tools_to_call_from=tools_to_call_from,
            tool_choice="auto",
            **kwargs,
        )
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        raw = self._post_with_retry(request)
        _ = time.perf_counter() - started
        choice = raw["choices"][0]["message"]
        tool_calls = []
        for item in choice.get("tool_calls") or []:
            fn = item.get("function") or {}
            tool_calls.append(ChatMessageToolCall(
                function=ChatMessageToolCallFunction(
                    name=fn.get("name", ""), arguments=fn.get("arguments")
                ),
                id=item.get("id", ""),
                type=item.get("type", "function"),
            ))
        usage = raw.get("usage") or {}
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=choice.get("content"),
            tool_calls=tool_calls or None,
            raw=raw,
            token_usage=TokenUsage(
                input_tokens=usage.get("prompt_tokens", 0) or 0,
                output_tokens=usage.get("completion_tokens", 0) or 0,
            ) if usage else None,
        )

    def _post_with_retry(self, request, retries: int = 2) -> dict:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                context = ssl.create_default_context()
                with urllib.request.urlopen(request, timeout=self.timeout, context=context) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                last = RuntimeError(f"HTTP {exc.code}: {body}")
            except Exception as exc:  # noqa: BLE001
                last = exc
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"模型请求失败: {last}")


# ==============================================================
#  离线脚本
# ==============================================================

def _call(name: str, arguments: dict, call_id: str = "call_1") -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[ChatMessageToolCall(
            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
            id=call_id,
            type="function",
        )],
        token_usage=TokenUsage(10, 5),
    )


def offline_models_delegation(use_delegation: bool) -> tuple[RecordingModel, RecordingModel | None]:
    """离线脚本：主 Agent 的动作序列随配置变化，子 Agent 固定三次检索。"""
    final_text = (
        "| 论文 | 年份 | 核心贡献 | 主要局限 |\n"
        "| 3D Gaussian Splatting for Real-Time Radiance Field Rendering | 2023 | 实时新视角合成 | 显存随高斯数增长 |\n"
        "| SuGaR: Surface-Aligned Gaussian Splatting | 2024 | 表面对齐，可抽取网格 | 依赖稠密点云 |\n"
        "| 2D Gaussian Splatting | 2024 | 2D 面元提升几何精度 | 训练更慢 |\n"
        "| Recent Advances in 3D Gaussian Splatting: A Survey | 2025 | 统一评测与进展梳理 | 不提出新方法 |"
    )
    if use_delegation:
        parent_backend = ScriptedModel([
            _call("literature_scout", {"task": "检索 2023/2024/2025 年 3DGS 代表论文并给出对比"}),
            final_text,
        ])
        child_backend = ScriptedModel([
            _call("search_papers", {"cursor": "2023"}),
            _call("search_papers", {"cursor": "2024"}, "call_2"),
            _call("search_papers", {"cursor": "2025"}, "call_3"),
            "3DGS（2023）、SuGaR（2024）、2DGS（2024）、2025 综述各一篇；局限见检索结果。",
        ])
        return (
            RecordingModel(parent_backend, "parent", record_tokens=False),
            RecordingModel(child_backend, "child", record_tokens=False),
        )

    parent_backend = ScriptedModel([
        _call("search_papers", {"cursor": "2023"}),
        _call("search_papers", {"cursor": "2024"}, "call_2"),
        _call("search_papers", {"cursor": "2025"}, "call_3"),
        final_text,
    ])
    return RecordingModel(parent_backend, "parent", record_tokens=False), None


def offline_models_planning() -> RecordingModel:
    backend = ScriptedModel([
        "计划：先查显存，再算 batch，随后设计两组消融，最后写复现步骤。",
        _call("gpu_status", {}),
        _call("calc", {"expr": "24*1024"}, "call_2"),
        "更新计划：显存与 batch 已确认，补两组消融与复现步骤。",
        "方案：batch=64、显存约 18GB；消融 A 去掉 EMA，消融 B 改 patch=8；复现步骤见下。",
    ])
    return RecordingModel(backend, "parent", record_tokens=False)


# ==============================================================
#  运行一次实验
# ==============================================================

TASK_DELEGATION = (
    "请逐年检索 3D Gaussian Splatting 的代表论文：从 cursor=2023 开始调用 search_papers，"
    "读取返回末尾的 NEXT_CURSOR 后再查下一年，直到 NEXT_CURSOR=done（必须串行，不能并行）。"
    "然后输出一个 Markdown 表格，列为：论文、年份、核心贡献、主要局限。"
    "必须使用检索工具获取信息，不要凭记忆编造，最后用 final_answer 提交。"
)

TASK_PLANNING = (
    "为单卡 RTX 4090（24GB）设计一个 ViT-B/16 的小型训练实验方案，必须同时满足三点："
    "① 给出 batch size 与显存估算，并用 calc 至少验算一次；"
    "② 设计至少两组消融实验；"
    "③ 给出可复现步骤（数据、优化器、超参）。"
    "答案中必须出现「显存」「消融」「复现」三个词，最后用 final_answer 提交。"
)


def run_delegation(offline: bool, cfg: str, api: dict) -> dict:
    limits = DelegationLimits(max_delegations=2, max_child_steps=4, timeout_seconds=120)
    use_delegation = cfg == "delegate"
    if offline:
        parent_model, child_model = offline_models_delegation(use_delegation)
    else:
        parent_model = RecordingModel(HttpModel(**api), "parent")
        child_model = RecordingModel(HttpModel(**api), "child")

    search = PaperSearchTool()
    child = None
    if use_delegation:
        child = ToolCallingAgent(
            tools=[search], model=child_model,
            instructions=(
                SCOUT_INSTRUCTIONS
                + "\n本次任务需要覆盖 2023、2024、2025 三年：请从 cursor=2023 开始，"
                  "根据返回值里的 NEXT_CURSOR 逐年串行调用 search_papers，直到 done，"
                  "再把结果整理成表格返回。"
            ),
            max_steps=4,
            name="literature_scout",
            description="外部文献检索子 Agent：检索 3DGS 论文并整理标题/年份/贡献/局限。",
            delegation_limits=limits,
        )
        parent = ToolCallingAgent(
            tools=[], model=parent_model,
            instructions=(
                "你负责汇总与对比。按游标逐年检索这件事应一次性交给 literature_scout"
                "（在 task 里写清从 2023 开始、按 NEXT_CURSOR 串行到 done），"
                "不要按年份拆成多次委派；也不要凭记忆回答。"
            ),
            max_steps=6,
            managed_agents=[child],
            delegation_limits=limits,
        )
    else:
        parent = ToolCallingAgent(
            tools=[search], model=parent_model,
            instructions="你负责检索并汇总。必须覆盖 2023、2024、2025 三年，并引用检索结果中的论文名与年份。",
            max_steps=6,
        )

    started = time.perf_counter()
    answer = parent.run(TASK_DELEGATION, stream=False)
    wall_ms = int((time.perf_counter() - started) * 1000)
    result = _collect(parent, parent_model, wall_ms, answer, search.calls)
    result["child"] = _summary(child_model) if child is not None else {}
    if child is not None:
        result["child"].update({
            "steps": _step_count(child),
            "tool_calls": _tool_call_count(child),
        })
    return result


def run_planning(offline: bool, cfg: str, api: dict) -> dict:
    calc, gpu = CalcTool(), GpuStatusTool()
    if offline:
        parent_model = offline_models_planning()
    else:
        parent_model = RecordingModel(HttpModel(**api), "parent")
    parent = ToolCallingAgent(
        tools=[calc, gpu], model=parent_model,
        instructions="你是 CV 实验设计助理，先算清楚再给方案。",
        max_steps=12,
        planning_interval=2 if cfg == "plan" else None,
    )
    started = time.perf_counter()
    answer = parent.run(TASK_PLANNING, stream=False)
    wall_ms = int((time.perf_counter() - started) * 1000)
    result = _collect(parent, parent_model, wall_ms, answer, calc.calls)
    result["quality"] = _planning_quality(answer, calc.calls)
    return result


def _collect(agent, model: RecordingModel, wall_ms: int, answer: Any, tool_args: list[str]) -> dict:
    summary = _summary(model)
    summary.update({
        "wall_ms": wall_ms,
        "steps": _step_count(agent),
        "tool_calls": _tool_call_count(agent),
        "answer_chars": len(str(answer or "")),
        "quality": _delegation_quality(answer),
        "answer": str(answer or "")[:600],
        "tool_args": tool_args,
    })
    return summary


def _summary(model: RecordingModel) -> dict:
    return model.summary()


def _step_count(agent) -> int:
    from app.agent.memory import ActionStep
    return sum(1 for step in agent.memory.steps if isinstance(step, ActionStep))


def _tool_call_count(agent) -> int:
    from app.agent.memory import ActionStep
    return sum(len(step.tool_calls or []) for step in agent.memory.steps if isinstance(step, ActionStep))


def _delegation_quality(answer: Any) -> float:
    """答案是否覆盖 4 篇代表工作、3 个年份与「局限」维度。"""
    text = str(answer or "").lower()
    names = ["3d gaussian splatting", "sugar", "2d gaussian splatting", "survey"]
    checks = [1.0 if name in text else 0.0 for name in names]
    checks += [1.0 if year in text else 0.0 for year in ("2023", "2024", "2025")]
    checks += [1.0 if "局限" in text else 0.0]
    return round(sum(checks) / len(checks), 2)


def _planning_quality(answer: Any, calc_calls: list[str]) -> float:
    text = str(answer or "")
    checks = [
        ("显存", "显存" in text),
        ("消融", "消融" in text),
        ("复现", "复现" in text),
        ("calc", bool(calc_calls)),
    ]
    return round(sum(1 for _, ok in checks if ok) / len(checks), 2)


# ==============================================================
#  报告
# ==============================================================

def _fmt(value, digits=0):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def print_table(results: list[dict], offline: bool):
    print("\n" + "=" * 96)
    print("planning / managed_agents 性能实验（" + ("离线 ScriptedModel" if offline else "真实 DeepSeek") + "）")
    print("=" * 96)
    print(f"{'任务':<6}{'配置':<10}{'主步数':>6}{'主工具':>6}{'主调用':>6}"
          f"{'主prompt总量':>14}{'主prompt峰值':>14}{'子调用':>6}{'总耗时ms':>10}{'质量':>5}")
    for row in results:
        print(f"{row['task']:<6}{row['config']:<10}"
              f"{_fmt(row.get('steps')):>6}{_fmt(row.get('tool_calls')):>6}{_fmt(row.get('calls')):>6}"
              f"{_fmt(row.get('prompt_tokens_sum') or row.get('prompt_chars_sum')):>14}"
              f"{_fmt(row.get('prompt_tokens_peak') or row.get('prompt_chars_peak')):>14}"
              f"{_fmt(row.get('child', {}).get('calls')):>6}"
              f"{_fmt(row.get('wall_ms')):>10}{_fmt(row.get('quality'), 2):>5}")
    print("-" * 96)
    print("离线列的单位是 prompt 字符数（含工具 schema）；在线列的单位是 API usage 的 prompt tokens。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="调用真实 DeepSeek（默认离线）")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tasks", default="d,p", help="d=委派；p=计划；例如 d,p")
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "output", "planning_managed_bench"),
                        help="结果目录（默认 output/，不可写时自动退回系统临时目录）")
    args = parser.parse_args()

    api = {}
    if args.live:
        api = _load_api_config()
    out_dir = args.out
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        import tempfile
        out_dir = os.path.join(tempfile.gettempdir(), "planning_managed_bench")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[warn] 结果目录不可写，改用临时目录：{out_dir}")
    results: list[dict] = []

    if "d" in args.tasks:
        for cfg in ("baseline", "delegate"):
            for rep in range(args.repeats):
                row = _run_safe("D", cfg, rep, run_delegation, args.live, api)
                results.append(row)
    if "p" in args.tasks:
        if not args.live:
            print("[skip] P（计划）的收益依赖真实模型行为，离线脚本无法代表；请加 --live 运行。")
        else:
            for cfg in ("baseline", "plan"):
                for rep in range(args.repeats):
                    row = _run_safe("P", cfg, rep, run_planning, args.live, api)
                    results.append(row)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"{'live' if args.live else 'offline'}-{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"live": args.live, "repeats": args.repeats, "results": results}, fh,
                  ensure_ascii=False, indent=2)
    print_table(results, not args.live)
    print(f"\n原始结果：{path}")
    _print_ratio(results)


def _run_safe(task, cfg, rep, fn, live, api):
    try:
        row = fn(not live, cfg, api)
    except Exception as exc:  # noqa: BLE001
        row = {"calls": None, "steps": None, "error": f"{type(exc).__name__}: {exc}"}
    row.update({"task": task, "config": cfg, "repeat": rep + 1})
    return row


def _print_ratio(results: list[dict]):
    """打印每个任务下 delegate/plan 相对 baseline 的变化。"""
    print("\n相对 baseline 的变化（同任务、取均值）：")
    for task, cfg_new in (("D", "delegate"), ("P", "plan")):
        base = [r for r in results if r["task"] == task and r["config"] == "baseline" and not r.get("error")]
        new = [r for r in results if r["task"] == task and r["config"] == cfg_new and not r.get("error")]
        if not base or not new:
            continue
        for key in ("steps", "tool_calls", "prompt_chars_sum", "prompt_tokens_sum",
                    "prompt_chars_peak", "prompt_tokens_peak", "wall_ms"):
            b = _avg([r.get(key) for r in base])
            n = _avg([r.get(key) for r in new])
            if b and n:
                print(f"  {task} {key:<20} baseline={b:>10.0f}  {cfg_new}={n:>10.0f}  "
                      f"{'↓' if n < b else '↑'}{abs(n - b) / b * 100:.0f}%")


def _avg(values):
    items = [v for v in values if isinstance(v, (int, float))]
    return sum(items) / len(items) if items else None


def _load_api_config() -> dict:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BACKEND_DIR, ".env"))
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise SystemExit("缺少 DEEPSEEK_API_KEY（backend/.env）")
    return {
        "model_id": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "api_base": os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1"),
        "api_key": key,
        "temperature": float(os.environ.get("AGENT_TEMPERATURE", "0.2")),
        "max_tokens": int(os.environ.get("AGENT_MAX_TOKENS", "900")),
    }


if __name__ == "__main__":
    main()
