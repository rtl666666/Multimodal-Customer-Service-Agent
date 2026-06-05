#!/usr/bin/env python3
"""
Step 3 测试脚本：多模态 RAG 检索 + 生成
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.retriever import MultimodalRetriever
from rag.query_planner import QueryPlanner
from rag.generator import TemplateGenerator
from rag.hallucination_guard import SimpleHallucinationGuard

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


def main():
    print("=" * 60)
    print("Step 3: 多模态 RAG 检索测试")
    print("=" * 60)
    print("正在初始化检索器（首次加载 BGE-M3 + CLIP 约需 30-60 秒）...")
    print("")

    retriever = MultimodalRetriever(top_k=5)
    planner = QueryPlanner()
    generator = TemplateGenerator()
    guard = SimpleHallucinationGuard()

    print("初始化完成！请输入问题测试，或输入 'quit' 退出。\n")

    while True:
        query = input("请输入问题: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        img_path_str = input("请输入图片路径（可选，直接回车跳过）: ").strip()
        query_image = Path(img_path_str) if img_path_str else None

        # 1. 一题多问拆分
        sub_queries = planner.split(query)
        print(f"\n[QueryPlanner] 拆分为 {len(sub_queries)} 个子问题:")
        for sq in sub_queries:
            print(f"  - {sq}")

        # 2. 逐个检索并合并
        all_chunks = []
        all_images = []
        seen_chunk_ids = set()
        seen_img_ids = set()

        for sq in sub_queries:
            result = retriever.retrieve(sq, query_image_path=query_image)
            for ch in result["chunks"]:
                if ch["chunk_id"] not in seen_chunk_ids:
                    all_chunks.append(ch)
                    seen_chunk_ids.add(ch["chunk_id"])
            for img in result["images"]:
                if img["img_id"] not in seen_img_ids:
                    all_images.append(img)
                    seen_img_ids.add(img["img_id"])

        print(f"\n[Retriever] 共召回 {len(all_chunks)} 个文本块, {len(all_images)} 张图")

        # 3. 生成回答
        answer = generator.generate(query, sub_queries, all_chunks, all_images)

        # 4. 幻觉检查
        check = guard.check(answer, all_chunks)
        if not check["pass"]:
            answer += "\n\n⚠️ " + check["warning"]

        print("\n" + "=" * 60)
        print("【生成回答】")
        print("=" * 60)
        print(answer)
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()