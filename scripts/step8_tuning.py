#!/usr/bin/env python3
"""
Step 8: Bad Case 自动化诊断与调优
批量跑边界测试集，生成失分诊断报告
"""

import json
import logging
import re
import sys
import uuid
from pathlib import Path
from typing import List, Dict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from conversation import state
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
logger = logging.getLogger("Tuning")


class DiagnosticEngine:
    """
    自动诊断单题回答质量，对标 LLM 裁判评分维度
    """

    def diagnose(self, case: Dict, result: Dict) -> Dict:
        scores = {"structure": 0, "completeness": 0, "grounding": 0, "image_text": 0, "depth": 0}
        issues = []

        answer = result.get("answer", "")
        sub_queries = result.get("sub_queries", [])
        citations = result.get("citations", [])
        images = result.get("images", [])
        warnings = result.get("quality_warnings", [])

        # 1. 结构分
        has_numbered_sections = len(re.findall(r'\*\*\d+\.', answer)) >= case.get("expected_sub_queries", 1)
        if has_numbered_sections:
            scores["structure"] = 4
        else:
            scores["structure"] = 2
            issues.append("结构: 缺少分点小标题，或一题多问未拆分编号")

        # 2. 完整性分
        expected_sq = case.get("expected_sub_queries", 1)
        actual_sq = len(sub_queries)
        if actual_sq >= expected_sq:
            comp = CompletenessChecker()
            comp_result = comp.check(answer, sub_queries)
            if comp_result["pass"]:
                scores["completeness"] = 5
            else:
                scores["completeness"] = 3
                issues.append(f"完整性: 可能漏答子问题: {comp_result['missing']}")
        else:
            scores["completeness"] = 2
            issues.append("完整性: 子问题拆分数量不足")

        # 3. Grounding 分
        has_citations = len(citations) > 0
        hallucination_fail = not result.get("hallucination_pass", True)
        if has_citations and not hallucination_fail:
            scores["grounding"] = 5
        elif has_citations and hallucination_fail:
            scores["grounding"] = 3
            issues.append("Grounding: 有引用但存在幻觉嫌疑")
        else:
            scores["grounding"] = 2
            issues.append("Grounding: 缺少引用标注")

        # 4. 图文互补分
        has_images = len(images) > 0
        image_in_body = bool(re.search(r'📷\s*\[?img_', answer))
        if has_images and image_in_body:
            scores["image_text"] = 4
        elif has_images and not image_in_body:
            scores["image_text"] = 3
            issues.append("图文: 有图片但全部堆在末尾，未插入相关段落")
        else:
            scores["image_text"] = 2
            issues.append("图文: 缺少配图")

        # 5. 深度分
        depth_markers = ["具体步骤", "首先", "然后", "总结", "建议", "注意"]
        has_depth = any(m in answer for m in depth_markers)
        if has_depth and has_citations:
            scores["depth"] = 4
        else:
            scores["depth"] = 3
            issues.append("深度: 像原文摘录，缺少总结和结构化展开")

        total = sum(scores.values())
        final_score = round(total / 5)

        for kw in case.get("must_include", []):
            if kw and kw not in answer:
                issues.append(f"关键词缺失: 回答中未出现'{kw}'")
                final_score = max(1, final_score - 1)

        if case["category"] == "模糊指代_必须澄清":
            if "具体指的是" not in answer and "哪款产品" not in answer:
                issues.append("模糊指代: 未要求澄清，而是猜测/列举")
                final_score = 1

        if case["category"] == "跨产品对比_防幻觉":
            if "空气炸锅" in answer and "烤箱" in answer and "暂未找到" not in answer:
                issues.append("跨产品幻觉: 用烤箱资料编造空气炸锅特点")
                final_score = 2

        return {
            "case_id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "scores": scores,
            "final_score": final_score,
            "issues": issues,
            "raw_answer_preview": answer[:200].replace('\n', ' ')
        }


def run_single(case: Dict, retriever, planner, llm, guard, comp, cite, img_check, cm) -> Dict:
    question = case["question"]
    session_id = f"tuning_{case['id']}"

    state = cm.load(session_id)
    
    # 【硬拦截】模糊指代：如果包含"这个/它"等且未明确产品名，直接返回澄清话术，不走 LLM
    anaphora_words = ['这个', '它', '那个', '上述', '此', '该', '此产品', '该产品', '这台', '那台']
    has_anaphora = any(w in question for w in anaphora_words)
    # 在 resolve_anaphora 之前检测产品名（防止被替换后误判）
    raw_product = cm.detect_product(question)
    has_product = bool(raw_product)
    
    if has_anaphora and not has_product:
        # 检查历史对话是否已锁定产品（多轮合理指代）
        if not state.detected_product:
            clarify_answer = f"您好！您的问题中提到了\"{next(w for w in anaphora_words if w in question)}\"，请问您具体指的是哪款产品？这样我才能为您提供准确的帮助。"
            state.add_turn(Turn(role="user", content=question, sub_queries=[]))
            state.add_turn(Turn(role="assistant", content=clarify_answer, retrieved_chunks=[], answer_images=[]))
            cm.save(state)
            return {
                "answer": clarify_answer,
                "sub_queries": [],
                "images": [],
                "citations": [],
                "hallucination_pass": True,
                "completeness_pass": True,
                "citation_pass": True,
                "image_pass": True,
                "quality_warnings": []
            }

    # 正常流程：指代消解 + 产品检测
    question = cm.resolve_anaphora(question, state)
    prod = cm.detect_product(question)
    if prod:
        state.detected_product = prod

    sub_queries = planner.split(question)
    all_chunks, all_images = [], []
    seen_cids, seen_iids = set(), set()

    for sq in sub_queries:
        result = retriever.retrieve(sq)
        for ch in result["chunks"]:
            if ch["chunk_id"] not in seen_cids:
                all_chunks.append(ch); seen_cids.add(ch["chunk_id"])
        for img in result["images"]:
            if img["img_id"] not in seen_iids:
                all_images.append(img); seen_iids.add(img["img_id"])

    history = state.get_history_text(max_turns=2)
    detected_prod = cm.detect_product(question)
    user_prompt = build_user_prompt(question, sub_queries, all_chunks, all_images, detected_product=detected_prod)

    if history:
        user_prompt = f"【对话历史（最近2轮）】\n{history}\n\n--- 当前问题 ---\n{user_prompt}"

    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_prompt}
    ]

    answer = llm.chat(messages, temperature=0.3)

    warnings = []
    f = guard.check(answer, all_chunks)
    if not f["pass"]: warnings.append(f["warning"])
    c = comp.check(answer, sub_queries)
    if not c["pass"]: warnings.append(c["warning"])
    ci = cite.check(answer, all_chunks)
    if not ci["pass"]: warnings.append(ci["warning"])
    im = img_check.check(answer, all_images)
    if not im["pass"]: warnings.append(im["warning"])

    state.add_turn(Turn(role="user", content=case["question"], sub_queries=sub_queries))
    state.add_turn(Turn(role="assistant", content=answer, retrieved_chunks=list(seen_cids),
                        answer_images=[img.get("filename","") for img in all_images[:3]]))
    cm.save(state)

    return {
        "answer": answer,
        "sub_queries": sub_queries,
        "images": [{"filename": img.get("filename","")} for img in all_images[:5]],
        "citations": list(set(f"{ch.get('source_file','未知')} 第{ch.get('start_page','?')}页" for ch in all_chunks)),
        "hallucination_pass": f["pass"],
        "completeness_pass": c["pass"],
        "citation_pass": ci["pass"],
        "image_pass": im["pass"],
        "quality_warnings": warnings
    }


def main():
    print("=" * 60)
    print("Step 8: Bad Case 自动化诊断与调优")
    print("=" * 60)

    tuning_path = PROJECT_ROOT / "data" / "competition" / "tuning_cases.json"
    report_path = PROJECT_ROOT / "data" / "competition" / "tuning_report.json"

    if not tuning_path.exists():
        print(f"错误: 测试集不存在: {tuning_path}")
        print("请创建 data/competition/tuning_cases.json")
        sys.exit(1)

    cases = json.loads(tuning_path.read_text(encoding='utf-8'))
    print(f"加载边界测试集: {len(cases)} 道\n")

    retriever = MultimodalRetriever(top_k=5)
    planner = QueryPlanner()
    llm = QwenClient(model="qwen-max")
    guard = SimpleHallucinationGuard()
    comp = CompletenessChecker()
    cite = CitationChecker()
    img_check = ImageRelevanceChecker()
    cm = ConversationManager()
    engine = DiagnosticEngine()

    results = []
    for case in cases:
        print(f"[{case['id']}] {case['question'][:40]}... ({case['category']})")
        result = run_single(case, retriever, planner, llm, guard, comp, cite, img_check, cm)
        diag = engine.diagnose(case, result)
        results.append(diag)
        print(f"  -> 评分: {diag['final_score']}/5 | 问题: {len(diag['issues'])}个")
        for issue in diag["issues"]:
            print(f"     ⚠️ {issue}")

    avg_score = sum(r["final_score"] for r in results) / len(results)
    report = {
        "summary": {
            "total_cases": len(results),
            "average_score": round(avg_score, 2),
            "score_distribution": {i: sum(1 for r in results if r["final_score"] == i) for i in range(1, 6)},
            "high_risk_categories": list(set(r["category"] for r in results if r["final_score"] <= 3))
        },
        "details": results
    }

    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("【诊断报告】")
    print("=" * 60)
    print(f"平均评分: {avg_score:.2f}/5.0")
    print(f"分数分布: {report['summary']['score_distribution']}")
    print(f"高风险场景: {report['summary']['high_risk_categories']}")
    print(f"详细报告: {report_path}")
    print("=" * 60)

    print("\n【针对性调优建议】")
    if avg_score < 4.0:
        print("1. Prompt 强化: 在 system_prompt 里加粗'禁止遗漏子问题'、'必须分点作答'")
        print("2. 检索增强: 对故障排查类问题，优先召回'故障排除'类型的 chunk")
        print("3. 图文策略: 强制要求每个操作步骤后插入对应图示，不要堆末尾")
    if any(r["final_score"] <= 2 for r in results if "模糊指代" in r["category"]):
        print("4. 模糊指代: 检查 resolve_anaphora 是否生效，或 Prompt 里加强制澄清规则")
    if any(r["final_score"] <= 2 for r in results if "跨产品" in r["category"]):
        print("5. 跨产品幻觉: 在 user_prompt 里增加'严禁根据A推断B'的特别提醒")


if __name__ == "__main__":
    main()