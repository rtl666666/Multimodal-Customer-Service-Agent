#!/usr/bin/env python3
"""
Step 6: 多轮对话 + 三层质检 + 模糊指代硬拦截（交互测试版）
"""

import logging
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.retriever import MultimodalRetriever
from rag.query_planner import QueryPlanner
from agent.llm_client import QwenClient
from prompts.rag_template import build_system_prompt, build_user_prompt
from rag.hallucination_guard import SimpleHallucinationGuard
from conversation.manager import ConversationManager
from conversation.state import Turn
from guardrails.completeness_checker import CompletenessChecker
from guardrails.citation_checker import CitationChecker
from guardrails.image_relevance import ImageRelevanceChecker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


def main():
    print("=" * 60)
    print("Step 6: 多轮对话 + 三层质检 + 模糊指代拦截")
    print("=" * 60)
    print("正在初始化（首次加载模型约 30-60 秒）...")

    retriever = MultimodalRetriever(top_k=5)
    planner = QueryPlanner()
    llm = QwenClient(model="qwq-plus")
    guard = SimpleHallucinationGuard()
    cm = ConversationManager()
    comp_check = CompletenessChecker()
    cite_check = CitationChecker()
    img_check = ImageRelevanceChecker()

    print("初始化完成！")
    session_id = input("请输入会话ID（直接回车自动生成）: ").strip()
    if not session_id:
        session_id = str(uuid.uuid4())[:8]
        print(f"新会话ID: {session_id}")

    state = cm.load(session_id)
    if state.turns:
        print(f"加载到历史对话: {len(state.turns)} 轮")

    print("\n请输入问题测试，或输入 'quit' 退出。\n")


    while True:
        # --- 步骤二修改：感知层输入分离 ---
        user_input = input("\n用户 (请输入问题): ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue


        # --- 优化后的感知层逻辑 ---
        image_path = None
        query = user_input
        
        if "|" in user_input:
            parts = user_input.split("|", 1)
            p1, p2 = parts[0].strip(), parts[1].strip()
            
            # 自动判断：哪一边包含图片后缀，哪一边就是路径
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            if any(ext in p1.lower() for ext in image_extensions):
                image_path = p1
                query = p2
            elif any(ext in p2.lower() for ext in image_extensions):
                image_path = p2
                query = p1
                
            if image_path:
                print(f"  [感知层] 自动识别路径: {image_path}, 问题: {query}")
        # --- 修改结束 ---

        # 正常初始化流程
        query_original = query
        
        # 对话 ID 处理（确保 session_id 存在）
        if not session_id:
            session_id = str(uuid.uuid4())[:8]
            print(f"  [会话] 新会话开始: {session_id}")
        state = cm.load(session_id)

        # 指代消解
        query = cm.resolve_anaphora(query, state)
        if query != query_original:
            print(f"  [指代消解] '{query_original}' -> '{query}'")

        # --- 核心分支路由 ---
        # --- 步骤三修改：多模态 RAG 融合 ---
        if image_path:
            print(f"  [路由] 进入多模态 RAG 模式（图片 + 知识库）")
            # 1. 依然进行简单的检索，获取本地说明书知识
            search_result = retriever.retrieve(query)
            all_chunks = search_result["chunks"]
            all_images = search_result["images"] # 这是库里的参考图
            seen_cids = {ch["chunk_id"] for ch in all_chunks}

            # 2. 构造带知识库信息的 Prompt
            context_text = "\n".join([f"- {ch['content']}" for ch in all_chunks[:3]])
            user_prompt = f"""参考以下本地知识库内容，并结合我上传的图片回答问题。
                            【本地知识库参考信息】：{context_text}
                            【用户问题】：{query}"""
            sub_queries = [query]
        else:
            # 【传统 RAG 分支】
            prod = cm.detect_product(query)
            if prod:
                state.detected_product = prod
                print(f"  [产品锁定] {prod}")

            sub_queries = planner.split(query)
            if len(sub_queries) > 1:
                print(f"  [拆分] {len(sub_queries)} 个子问题")

            all_chunks, all_images = [], []
            seen_cids, seen_iids = set(), set()

            for sq in sub_queries:
                result = retriever.retrieve(sq)
                for ch in result["chunks"]:
                    if ch["chunk_id"] not in seen_cids:
                        all_chunks.append(ch)
                        seen_cids.add(ch["chunk_id"])
                for img in result["images"]:
                    if img["img_id"] not in seen_iids:
                        all_images.append(img)
                        seen_iids.add(img["img_id"])

            print(f"  [召回] {len(all_chunks)} chunks, {len(all_images)} images")

            # 组装 Prompt
            detected_prod = cm.detect_product(query)
            user_prompt = build_user_prompt(query, sub_queries, all_chunks, all_images, detected_product=detected_prod)

        # 统一处理历史记录
        history_text = state.get_history_text(max_turns=2)
        if history_text:
            final_user_prompt = f"【对话历史（最近2轮）】\n{history_text}\n\n--- 当前问题 ---\n{user_prompt}"
        else:
            final_user_prompt = user_prompt

        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": final_user_prompt}
        ]

        print("  [LLM] 生成中...")
        # 调用步骤一修改后的客户端，传入 image_path
        answer = llm.chat(messages, temperature=0.3, image_path=image_path)

        # 质检逻辑（仅在非图片模式下进行，或根据需要开启）
        warnings = []
        if not image_path:
            fact = guard.check(answer, all_chunks)
            if not fact["pass"]: warnings.append(fact["warning"])
            comp = comp_check.check(answer, sub_queries)
            if not comp["pass"]: warnings.append(comp["warning"])
            cite = cite_check.check(answer, all_chunks)
            if not cite["pass"]: warnings.append(cite["warning"])
            img = img_check.check(answer, all_images)
            if not img["pass"]: warnings.append(img["warning"])

        # 保存对话
        state.add_turn(Turn(role="user", content=query_original, sub_queries=sub_queries))
        state.add_turn(Turn(role="assistant", content=answer, retrieved_chunks=list(seen_cids),
                            answer_images=[img.get("filename", "") for img in all_images[:3]]))
        cm.save(state)

        # 输出
        print("\n" + "=" * 60)
        print("助手:")
        print(answer)
        if warnings:
            print("\n⚠️ 【质检提示】")
            for w in warnings:
                print(f"- {w}")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()