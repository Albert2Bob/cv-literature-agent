"""RAG 检索质量与延迟评测（离线，可复跑）。

用法（需要带 torch / sentence-transformers / chromadb 的 Python）：
    python backend/tests/eval_rag_quality.py --detail

评测口径：
  - 语料：backend/documents/*.md（5 篇，48 个 600/50 切片）
  - 相关性：section 级 gold（doc_name + section），避免 chunk 边界变化影响对比
  - 变体：vector / bm25 / rrf5 / full5 / full10
  - 指标：Hit@1、Hit@3、Recall@5、Recall@10、MRR@10、nDCG@10、延迟 p50/p95
  - 无答案题单独统计「最高重排分」，用于后续阈值校准
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


def load_engine_module():
    pkg = types.ModuleType("app")
    pkg.__path__ = [str(APP)]
    sys.modules["app"] = pkg

    logging = types.ModuleType("app.logging_conf")

    class _Log:
        def debug(self, *a, **k):
            pass

        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

        def error(self, *a, **k):
            print("[error]", *a)

        def success(self, *a, **k):
            pass

    logging.get_logger = lambda name: _Log()
    logging.shorten = lambda text, n=80: (text or "")[:n]
    sys.modules["app.logging_conf"] = logging

    spec = importlib.util.spec_from_file_location("rag_eval_module", APP / "llm" / "rag.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["rag_eval_module"] = module
    spec.loader.exec_module(module)
    return module


# ── qrels：问题 → 相关章节（section 级） ──────────────────────────────
QRELS = [
    # CNN
    ("q01", "卷积层的参数量为什么和图像尺寸无关", "term", [("cnn.md", "1. 卷积与感受野（Receptive Field）")]),
    ("q02", "两个 3x3 卷积和一个 5x5 卷积的感受野是什么关系", "concept", [("cnn.md", "1. 卷积与感受野（Receptive Field）")]),
    ("q03", "最大池化和平均池化应该怎么选", "concept", [("cnn.md", "2. 池化与下采样")]),
    ("q04", "ResNet 的残差连接解决了什么问题", "concept", [("cnn.md", "3. 经典骨干网络演进")]),
    ("q05", "BatchNorm 和 LayerNorm 有什么区别", "concept", [("cnn.md", "4. 归一化层")]),
    ("q06", "深层网络不收敛，应该加 BN 还是残差连接", "concept", [("cnn.md", "5. 常见工程问题排查")]),
    ("q07", "空洞卷积有什么用", "concept", [("cnn.md", "1. 卷积与感受野（Receptive Field）"), ("segmentation.md", "2. 语义分割：编码器-解码器范式")]),
    # Detection
    ("q08", "两阶段检测和单阶段检测的区别", "concept", [("detection.md", "1. 检测范式分类")]),
    ("q09", "Faster R-CNN 的 RPN 是怎么生成候选框的", "term", [("detection.md", "2. 两阶段检测")]),
    ("q10", "RoI Align 为什么能减少小目标的误差", "concept", [("detection.md", "2. 两阶段检测"), ("segmentation.md", "3. 实例分割")]),
    ("q11", "Focal Loss 解决什么问题，gamma 取多少", "term", [("detection.md", "3. 单阶段检测与正负样本")]),
    ("q12", "YOLO 的 NMS 是怎么做的", "term", [("detection.md", "5. 后处理")]),
    ("q13", "mAP50 和 mAP50-95 的区别", "term", [("detection.md", "6. 评价指标")]),
    ("q14", "DETR 为什么不需要 NMS", "concept", [("detection.md", "7. 方法选型建议")]),
    ("q15", "检测论文对比实验常见哪些不公平", "concept", [("detection.md", "8. 论文中对比实验的常见争议点")]),
    # Segmentation
    ("q16", "语义分割、实例分割、全景分割的区别", "concept", [("segmentation.md", "1. 三类分割任务的区别")]),
    ("q17", "U-Net 的 skip connection 有什么用", "term", [("segmentation.md", "2. 语义分割：编码器-解码器范式")]),
    ("q18", "Mask R-CNN 的 mask 分支怎么工作", "concept", [("segmentation.md", "3. 实例分割")]),
    ("q19", "PQ 全景分割质量怎么计算", "term", [("segmentation.md", "4. 全景分割")]),
    ("q20", "SAM 的 promptable segmentation 是什么", "term", [("segmentation.md", "5. Segment Anything（SAM）与基础分割模型")]),
    ("q21", "Dice Loss 和交叉熵有什么区别", "concept", [("segmentation.md", "6. 分割损失函数")]),
    ("q22", "mIoU 和 Dice 的关系", "term", [("segmentation.md", "7. 评价指标细节")]),
    ("q23", "分割任务标签错位怎么避免", "concept", [("segmentation.md", "8. 分割任务常见踩坑")]),
    ("q24", "转置卷积为什么会有棋盘伪影", "concept", [("segmentation.md", "8. 分割任务常见踩坑")]),
    # Training
    ("q25", "SGD 和 Adam 应该怎么选", "concept", [("training_tricks.md", "1. 优化器选择")]),
    ("q26", "Adam 的 L2 正则和 AdamW 的权重衰减为什么不等价", "concept", [("training_tricks.md", "1. 优化器选择")]),
    ("q27", "Transformer 训练为什么需要 warmup", "concept", [("training_tricks.md", "2. 学习率调度")]),
    ("q28", "水平翻转在什么任务上会破坏语义", "concept", [("training_tricks.md", "3. 数据增强")]),
    ("q29", "DropPath 和 Dropout 有什么区别", "concept", [("training_tricks.md", "4. 正则化")]),
    ("q30", "混合精度训练为什么要 loss scaling", "term", [("training_tricks.md", "5. 显存优化与加速")]),
    ("q31", "小数据集微调检测模型怎么冻结 backbone", "concept", [("training_tricks.md", "6. 迁移学习与微调策略")]),
    ("q32", "消融实验怎么设计才公平", "concept", [("training_tricks.md", "7. 消融实验设计规范")]),
    ("q33", "训练 loss 变成 nan 怎么排查", "concept", [("training_tricks.md", "8. 训练不收敛 / 掉点的排查清单")]),
    # Transformer
    ("q34", "自注意力的 Q K V 是怎么计算的", "concept", [("transformer.md", "1. 自注意力机制（Self-Attention）")]),
    ("q35", "为什么自注意力要除以 sqrt(d_k)", "concept", [("transformer.md", "1. 自注意力机制（Self-Attention）")]),
    ("q36", "正弦位置编码和可学习位置编码的区别", "concept", [("transformer.md", "2. 位置编码（Positional Encoding）")]),
    ("q37", "ViT 怎么把图像变成序列", "concept", [("transformer.md", "3. ViT：把图像当序列")]),
    ("q38", "Swin 的移动窗口怎么实现窗口间信息交流", "concept", [("transformer.md", "4. Swin Transformer：层次化 + 移动窗口")]),
    ("q39", "数据量少时选 ViT 还是 CNN", "concept", [("transformer.md", "6. 实践建议")]),
    ("q40", "Swin 为什么适合做检测 backbone", "concept", [("transformer.md", "4. Swin Transformer：层次化 + 移动窗口")]),
    # No answer
    ("q41", "量子纠缠在计算机视觉里怎么用", "no_answer", []),
    ("q42", "今天北京天气怎么样", "no_answer", []),
    ("q43", "如何用 RAG 做法律合同审查", "no_answer", []),
    ("q44", "GAN 的 mode collapse 怎么解决", "no_answer", []),
]


def relevant(hit, gold: set[tuple[str, str]]) -> bool:
    return (hit.doc_name, hit.section) in gold


def dedup_by_section(hits):
    seen = set()
    result = []
    for hit in hits:
        key = (hit.doc_name, hit.section)
        if key in seen:
            continue
        seen.add(key)
        result.append(hit)
    return result


def metrics_for_query(hits, gold, k=10):
    gold = set(gold)
    ranked = dedup_by_section(hits)[:k]
    rel = [1 if relevant(hit, gold) else 0 for hit in ranked]
    first = next((i + 1 for i, value in enumerate(rel) if value), None)
    hit1 = 1.0 if rel[:1] and rel[0] else 0.0
    hit3 = 1.0 if any(rel[:3]) else 0.0
    recall5 = sum(rel[:5]) / len(gold) if gold else 0.0
    recall10 = sum(rel[:10]) / len(gold) if gold else 0.0
    mrr = 1.0 / first if first else 0.0
    dcg = sum((1.0 / math.log2(i + 2)) for i, value in enumerate(rel) if value)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    ndcg = dcg / ideal if ideal else 0.0
    return {
        "hit1": hit1,
        "hit3": hit3,
        "recall5": recall5,
        "recall10": recall10,
        "mrr": mrr,
        "ndcg10": ndcg,
        "max_score": max(
            [
                (hit.rerank_score if hit.rerank_score is not None else hit.rrf_score or 0.0)
                for hit in ranked
            ]
            or [0.0]
        ),
    }


def summarize(values):
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    p95 = ordered[max(0, int(0.95 * (len(ordered) - 1)))]
    return statistics.mean(values), p95


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail", action="store_true", help="打印每题 Top-3")
    parser.add_argument("--only", default="", help="只跑某个 variant")
    parser.add_argument("--variants", default="", help="逗号分隔的 variant 列表")
    parser.add_argument("--chunk-size", type=int, default=0, help="覆盖切片大小（默认 600）")
    parser.add_argument("--overlap", type=int, default=0, help="覆盖切片重叠（默认 50）")
    args = parser.parse_args()

    module = load_engine_module()
    if args.chunk_size:
        module.CHUNK_SIZE = args.chunk_size
        module.CHUNK_OVERLAP = args.overlap or 50
        module.LONG_CHUNK_THRESHOLD = args.chunk_size
        module._CHAR_SPLITTER = module.RecursiveCharacterTextSplitter(
            chunk_size=module.CHUNK_SIZE,
            chunk_overlap=module.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )
    tmpdir = tempfile.mkdtemp(prefix="rag_quality_")
    module.CHROMA_DIR = tmpdir
    module.COLLECTION_NAME = "ragquality"

    payload = [
        {"name": path.name, "content": path.read_text(encoding="utf-8")}
        for path in sorted((ROOT / "documents").glob("*.md"))
    ]
    engine = module.RAGEngine(verbose=False)
    started = time.perf_counter()
    chunk_count = engine.replace_from_documents(payload)
    index_seconds = time.perf_counter() - started
    engine._get_reranker()  # 预热，避免把 5s 模型加载算进检索延迟

    variants = {
        "vector": dict(vector_top_k=10, bm25_top_k=0, fusion_top_k=10, rerank=False, weights=(1.0, 0.0)),
        "bm25": dict(vector_top_k=0, bm25_top_k=10, fusion_top_k=10, rerank=False, weights=(0.0, 1.0)),
        "rrf5": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=False, weights=None),
        "default": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True, weights=None),
        "blend50_nothr": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                              weights=None, rerank_max_length=128, min_rerank_score=None),
        "full5_512": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True, weights=None,
                          rerank_max_length=512, rerank_blend=1.0),
        "full5_256": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                          weights=None, rerank_max_length=256),
        "full5_128": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                          weights=None, rerank_max_length=128),
        "full5_96": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                         weights=None, rerank_max_length=96),
        "full5_64": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                         weights=None, rerank_max_length=64),
        "full5_128_blend90": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                                  weights=None, rerank_max_length=128, rerank_blend=0.9),
        "full5_128_blend70": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                                  weights=None, rerank_max_length=128, rerank_blend=0.7),
        "full5_128_blend50": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                                  weights=None, rerank_max_length=128, rerank_blend=0.5),
        "full5_128_blend30": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                                  weights=None, rerank_max_length=128, rerank_blend=0.3),
        "full5_128_top3": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                               rerank_top_n=3, weights=None, rerank_max_length=128),
        "full5_256_top3": dict(vector_top_k=10, bm25_top_k=10, fusion_top_k=5, rerank=True,
                               rerank_top_n=3, weights=None, rerank_max_length=256),
    }
    if args.only:
        variants = {args.only: variants[args.only]}
    if args.variants:
        names = [name.strip() for name in args.variants.split(",") if name.strip()]
        variants = {name: variants[name] for name in names}

    print(f"# RAG 检索评测\n")
    print(f"- 文档：{len(payload)} 篇 / {chunk_count} 个切片")
    print(f"- 建索引耗时：{index_seconds:.1f}s\n")

    all_results = {}
    for name, config in variants.items():
        run_config = dict(config)
        max_length = run_config.pop("rerank_max_length", module.RERANKER_MAX_LENGTH)
        if run_config.get("rerank"):
            import gc

            from sentence_transformers import CrossEncoder

            engine._reranker = None
            gc.collect()
            engine._reranker = CrossEncoder(
                "BAAI/bge-reranker-base",
                device="cpu",
                max_length=max_length,
            )
            engine._reranker.predict([[QRELS[0][1], engine._docs_by_source["cnn.md"][1].page_content]])
        else:
            engine._reranker = False

        records = []
        for qid, query, qtype, gold_list in QRELS:
            trace = engine.retrieve(query, top_k=10, **run_config)
            ranking = trace.fused_hits if config["rerank"] is False else trace.final_hits
            row = metrics_for_query(ranking, gold_list)
            row.update({"qid": qid, "query": query, "type": qtype,
                        "timings": trace.timings_ms, "answerable": bool(gold_list),
                        "coverage": trace.lexical_coverage,
                        "top": [(h.doc_name, h.section, h.rerank_score, h.rrf_score) for h in ranking[:3]]})
            records.append(row)

        answerable = [r for r in records if r["answerable"]]
        no_answer = [r for r in records if not r["answerable"]]
        summary = {
            key: statistics.mean([r[key] for r in answerable])
            for key in ("hit1", "hit3", "recall5", "recall10", "mrr", "ndcg10")
        }
        summary["latency_p50"] = statistics.median([r["timings"]["total"] for r in records])
        summary["latency_p95"] = summarize([r["timings"]["total"] for r in records])[1]
        summary["rerank_p50"] = statistics.median([r["timings"]["rerank"] for r in records])
        summary["no_answer_max"] = statistics.mean([r["max_score"] for r in no_answer])
        all_results[name] = {"summary": summary, "records": records}

        print(f"## {name}\n")
        print("| Hit@1 | Hit@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 | p95 | rerank p50 | no-answer max |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        print(f"| {summary['hit1']:.3f} | {summary['hit3']:.3f} | {summary['recall5']:.3f} | "
              f"{summary['recall10']:.3f} | {summary['mrr']:.3f} | {summary['ndcg10']:.3f} | "
              f"{summary['latency_p50']:.0f}ms | {summary['latency_p95']:.0f}ms | "
              f"{summary['rerank_p50']:.0f}ms | {summary['no_answer_max']:.3f} |\n")

        misses = [r for r in answerable if not r["hit3"]]
        if misses:
            print(f"Top-3 未命中 {len(misses)}/{len(answerable)}：")
            for row in misses:
                print(f"- {row['qid']} {row['query']} | gold={QRELS[int(row['qid'][1:]) - 1][3]}")
                for doc, section, rerank, rrf in row["top"]:
                    print(f"    - {doc} / {section} (rerank={rerank}, rrf={rrf})")
            print()

        hit1_misses = [r for r in answerable if not r["hit1"]]
        if hit1_misses:
            print(f"Hit@1 未命中 {len(hit1_misses)}/{len(answerable)}：")
            for row in hit1_misses:
                print(f"- {row['qid']} {row['query']} coverage={row.get('coverage')} -> {row['top'][0] if row['top'] else None}")
            print()

        if args.detail:
            for row in records:
                print(f"{row['qid']} {row['query']} -> {row['top']}")
            print()

    print("## JSON")
    print(json.dumps({k: v["summary"] for k, v in all_results.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
