#!/usr/bin/env python3
"""
Step 7/8: 完整版批量处理（集成多轮对话 + 三层质检 + 模糊指代硬拦截 + 官方400题格式兼容）
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Dict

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
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / 'batch_process.log', encoding='utf-8')
    ]
)
logger = logging.getLogger("Batch")


def load_questions(path: Path) -> List[Dict]:
    """加载赛题，支持 .json 或 .jsonl，兼容官方400题格式（question字段内嵌多子问题）"""
    if not path.exists():
        raise FileNotFoundError(f"赛题文件不存在: {path}")
    
    suffix = path.suffix.lower()
    if suffix == '.json':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            questions = data if isinstance(data, list) else data.get("questions", [])
    elif suffix == '.jsonl':
        questions = [json.loads(line) for line in open(path, 'r', encoding='utf-8') if line.strip()]
    else:
        raise ValueError(f"不支持格式: {suffix}，请用 .json 或 .jsonl")

    # 【兼容官方400题格式】预处理 question 字段：如果内部是逗号分隔的多子问题，拆成列表
    for q in questions:
        raw = q.get("question", "")
        if isinstance(raw, str) and '","' in raw:
            cleaned = raw.strip('"').replace('\\"', '"')
            sub_qs = [s.strip().strip('"') for s in cleaned.split('","') if s.strip()]
            if len(sub_qs) > 1:
                q["_sub_questions"] = sub_qs
                q["question"] = "，".join(sub_qs)
        
    return questions


def save_checkpoint(results: List[Dict], path: Path):
    with open(path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_checkpoint(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path, 'r', encoding='utf-8') if line.strip()]


def process_single(q_data: Dict, session_id: str,
                   retriever, planner, llm,
                   guard, comp_check, cite_check, img_check,
                   cm: ConversationManager) -> Dict:
    qid = q_data.get("id", q_data.get("question_id", "unknown"))
    original_question = q_data.get("question", q_data.get("query", ""))
    image_str = q_data.get("image", q_data.get("image_path", ""))
    query_image = Path(image_str) if image_str else None

    # 加载/创建会话状态
    state = cm.load(session_id)

    # 【硬拦截】模糊指代：包含"这个/它"等且未明确产品名，直接返回澄清话术
    anaphora_words = ['这个', '它', '那个', '上述', '此', '该', '此产品', '该产品', '这台', '那台']
    has_anaphora = any(w in original_question for w in anaphora_words)
    raw_product = cm.detect_product(original_question)
    
    if has_anaphora and not raw_product and not state.detected_product:
        clarify = f"您好！您的问题中提到了模糊指代，请问您具体指的是哪款产品？这样我才能为您提供准确的帮助。"
        state.add_turn(Turn(role="user", content=original_question, sub_queries=[]))
        state.add_turn(Turn(role="assistant", content=clarify, retrieved_chunks=[], answer_images=[]))
        cm.save(state)
        return {
            "id": qid,
            "question": original_question,
            "answer": clarify,
            "sub_queries": [],
            "images": [],
            "citations": [],
            "hallucination_pass": True,
            "completeness_pass": True,
            "citation_pass": True,
            "image_pass": True,
            "quality_warnings": [],
            "chunks_count": 0,
            "images_count": 0,
            "session_id": session_id
        }

    # 指代消解 + 产品锁定
    question = cm.resolve_anaphora(original_question, state)
    prod = cm.detect_product(question)
    if prod:
        state.detected_product = prod

    # 拆分：优先用官方预拆分的子问题
    sub_queries = q_data.get("_sub_questions", [])
    if not sub_queries:
        sub_queries = planner.split(question)

    # 检索
    all_chunks, all_images = [], []
    seen_cids, seen_iids = set(), set()
    for sq in sub_queries:
        result = retriever.retrieve(sq, query_image_path=query_image)
        for ch in result["chunks"]:
            if ch["chunk_id"] not in seen_cids:
                all_chunks.append(ch)
                seen_cids.add(ch["chunk_id"])
        for img in result["images"]:
            if img["img_id"] not in seen_iids:
                all_images.append(img)
                seen_iids.add(img["img_id"])

    # 组装 Prompt（注入历史上下文）
    history_text = state.get_history_text(max_turns=2)
    detected_prod = cm.detect_product(question)
    user_prompt = build_user_prompt(question, sub_queries, all_chunks, all_images, detected_product=detected_prod)
    if history_text:
        user_prompt = f"【对话历史（最近2轮）】\n{history_text}\n\n--- 当前问题 ---\n{user_prompt}"

    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_prompt}
    ]

    # 生成
    answer = llm.chat(messages, temperature=0.3)

    # 三层质检
    warnings = []
    fact = guard.check(answer, all_chunks)
    if not fact["pass"]:
        warnings.append(fact["warning"])
    comp = comp_check.check(answer, sub_queries)
    if not comp["pass"]:
        warnings.append(comp["warning"])
    cite = cite_check.check(answer, all_chunks)
    if not cite["pass"]:
        warnings.append(cite["warning"])
    img = img_check.check(answer, all_images)
    if not img["pass"]:
        warnings.append(img["warning"])

    # 保存对话状态
    state.add_turn(Turn(role="user", content=original_question, sub_queries=sub_queries))
    state.add_turn(Turn(role="assistant", content=answer, retrieved_chunks=list(seen_cids),
                        answer_images=[img.get("filename", "") for img in all_images[:3]]))
    cm.save(state)

    return {
        "id": qid,
        "question": original_question,
        "answer": answer,
        "sub_queries": sub_queries,
        "images": [img.get("filename", "") for img in all_images[:5]],
        "citations": list(set(f"{ch.get('source_file','未知')} 第{ch.get('start_page','?')}页" for ch in all_chunks)),
        "hallucination_pass": fact["pass"],
        "completeness_pass": comp["pass"],
        "citation_pass": cite["pass"],
        "image_pass": img["pass"],
        "quality_warnings": warnings,
        "chunks_count": len(all_chunks),
        "images_count": len(all_images),
        "session_id": session_id
    }


def main():
    print("=" * 60)
    print("Step 7/8: 完整版批量处理（多轮对话 + 三层质检 + 模糊指代拦截）")
    print("=" * 60)

    questions_path = PROJECT_ROOT / "data" / "competition" / "questions.json"
    checkpoint_path = PROJECT_ROOT / "data" / "competition" / "checkpoint.jsonl"
    output_path = PROJECT_ROOT / "data" / "competition" / "submission.json"
    sample_path = PROJECT_ROOT / "data" / "competition" / "sample_questions.json"

    # 生成样例（如果没有真实赛题）
    if not questions_path.exists():
        sample = [
            {"id": 1, "question": "空调怎么开机？", "image": None},
            {"id": 2, "question": "电钻怎么换钻头以及怎么充电？", "image": None},
            {"id": 3, "question": "冰箱不制冷怎么办？", "image": None},
            {"id": 4, "question": "VR头显怎么连接电脑？", "image": None},
            {"id": 5, "question": "吹风机使用时需要注意什么？", "image": None},
            {"id": 6, "question": "这个怎么修？", "image": None},
            {"id": 7, "question": "烤箱预热要多久？", "image": None},
            {"id": 8, "question": "空气炸锅和烤箱有什么区别？", "image": None}
        ]
        questions_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)
        logger.info(f"已生成 8 道样例: {sample_path}")
        questions_path = sample_path

    questions = load_questions(questions_path)
    total = len(questions)
    logger.info(f"加载赛题: {total} 道")

    # 断点续跑
    results = load_checkpoint(checkpoint_path)
    start_idx = len(results)
    if start_idx > 0:
        logger.info(f"发现 checkpoint，从第 {start_idx+1} 题继续")

    # 初始化组件
    logger.info("初始化组件...")
    retriever = MultimodalRetriever(top_k=5)
    planner = QueryPlanner()
    llm = QwenClient(model="qwq-plus")
    guard = SimpleHallucinationGuard()
    comp_check = CompletenessChecker()
    cite_check = CitationChecker()
    img_check = ImageRelevanceChecker()
    cm = ConversationManager()

    # 批量处理
    for i in range(start_idx, total):
        q = questions[i]
        qid = q.get("id", i+1)
        session_id = f"batch_{qid}"

        logger.info(f"[{i+1}/{total}] 处理题 {qid}...")

        try:
            result = process_single(q, session_id, retriever, planner, llm,
                                    guard, comp_check, cite_check, img_check, cm)
            results.append(result)
            logger.info(f"  -> 完成 (召回 {result['chunks_count']} chunks, "
                       f"质检: 事实{result['hallucination_pass']} 完整{result['completeness_pass']} "
                       f"引用{result['citation_pass']} 图片{result['image_pass']})")
        except Exception as e:
            logger.error(f"  -> 失败: {e}")
            results.append({
                "id": qid, "question": q.get("question",""),
                "answer": f"【处理失败: {e}】", "error": str(e)
            })

        # 每 5 题保存 checkpoint
        if (i + 1) % 5 == 0 or i == total - 1:
            save_checkpoint(results, checkpoint_path)
            logger.info(f"  -> checkpoint 保存 ({i+1}/{total})")

        time.sleep(0.3)

    # 生成提交文件
    submission = {
        "total": len(results),
        "success": sum(1 for r in results if not r.get("error")),
        "failed": sum(1 for r in results if r.get("error")),
        "answers": results
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)

    # 生成质检报告
    warnings_count = sum(1 for r in results if r.get("quality_warnings"))
    logger.info("=" * 60)
    logger.info("批量处理完成！")
    logger.info(f"  - 总题数: {total}")
    logger.info(f"  - 成功:   {submission['success']}")
    logger.info(f"  - 失败:   {submission['failed']}")
    logger.info(f"  - 触发质检警告: {warnings_count}")
    logger.info(f"  - 提交文件: {output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()