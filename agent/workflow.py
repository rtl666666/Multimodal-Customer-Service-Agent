import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from agent.llm_client import QwenClient
from agent.policy_agent import PolicyAnswerer, PolicyKnowledge
from agent.router import IntentRouter, RouteDecision
from conversation.manager import ConversationManager
from conversation.state import ConversationState, Turn
from guardrails.citation_checker import CitationChecker
from guardrails.completeness_checker import CompletenessChecker
from guardrails.image_relevance import ImageRelevanceChecker
from prompts.rag_template import build_system_prompt, build_user_prompt
from rag.hallucination_guard import SimpleHallucinationGuard
from rag.query_planner import QueryPlanner
from rag.retriever import MultimodalRetriever

logger = logging.getLogger(__name__)


class CustomerServiceWorkflow:
    def __init__(
        self,
        retriever: MultimodalRetriever,
        planner: QueryPlanner,
        llm: QwenClient,
        conversation_manager: ConversationManager,
        policy_path: str | Path = "data/raw/policies/customer_policy.json",
    ):
        self.retriever = retriever
        self.planner = planner
        self.llm = llm
        self.cm = conversation_manager
        self.policy = PolicyKnowledge(policy_path)
        self.policy_answerer = PolicyAnswerer(self.policy)
        self.router = IntentRouter(
            policy_categories=self.policy.categories,
            product_keywords=self._load_product_keywords()
        )
        self.fact_guard = SimpleHallucinationGuard()
        self.completeness = CompletenessChecker()
        self.citations = CitationChecker()
        self.image_check = ImageRelevanceChecker()

    def answer(
        self,
        question: str,
        session_id: str,
        image_paths: Optional[List[str]] = None,
    ) -> Dict:
        image_paths = image_paths or []
        response_language = self._detect_response_language(question)
        state = self.cm.load(session_id)
        resolved_query = self.cm.resolve_anaphora(question, state)
        decision = self.router.route(
            resolved_query,
            has_images=bool(image_paths),
            session_product=state.detected_product
        )
        logger.info("Route decision: %s", decision)

        if decision.needs_clarification:
            if response_language == "en":
                answer = "Could you specify which product or issue you mean? Once the product is clear, I can give the matching repair or operation steps based on the manual."
            else:
                answer = "您好，请问您具体指的是哪一款商品或哪个故障现象？明确产品后，我可以按对应说明书给出维修或操作步骤。"
            self._save_turns(state, question, answer, [], [], [])
            return self._result(answer, session_id, decision, [], [], [])

        if decision.route == "policy":
            answer = self.policy_answerer.answer(
                resolved_query,
                decision.policy_category,
                response_language=response_language,
            )
            self._save_turns(state, question, answer, [], [], [])
            return self._result(answer, session_id, decision, [], [], [])

        if decision.route == "hybrid":
            return self._hybrid_answer(
                question,
                resolved_query,
                state,
                session_id,
                image_paths,
                decision,
                response_language,
            )

        return self._manual_answer(question, resolved_query, state, session_id, image_paths, decision, response_language)

    def _manual_answer(
        self,
        original_question: str,
        resolved_query: str,
        state: ConversationState,
        session_id: str,
        image_paths: List[str],
        decision: RouteDecision,
        response_language: str,
        save_turn: bool = True,
    ) -> Dict:
        prod = self.cm.detect_product(resolved_query)
        if prod:
            state.detected_product = prod

        sub_queries = self.planner.split(resolved_query) or [resolved_query]
        query_image = Path(image_paths[0]) if image_paths else None

        all_chunks: List[Dict] = []
        all_images: List[Dict] = []
        seen_cids = set()
        seen_iids = set()

        for sq in sub_queries:
            result = self.retriever.retrieve(sq, query_image_path=query_image)
            for ch in result.get("chunks", []):
                cid = ch.get("chunk_id")
                if cid and cid not in seen_cids:
                    all_chunks.append(ch)
                    seen_cids.add(cid)
            for img in result.get("images", []):
                iid = img.get("img_id") or img.get("filename")
                if iid and iid not in seen_iids:
                    all_images.append(img)
                    seen_iids.add(iid)

        history_text = state.get_history_text(max_turns=2)
        prompt = build_user_prompt(
            resolved_query,
            sub_queries,
            all_chunks,
            all_images,
            detected_product=prod or state.detected_product,
            response_language=response_language,
        )
        if history_text:
            if response_language == "en":
                prompt = f"[Recent conversation]\n{history_text}\n\n[Current question]\n{prompt}"
            else:
                prompt = f"【最近对话】\n{history_text}\n\n【当前问题】\n{prompt}"

        messages = [
            {"role": "system", "content": build_system_prompt(response_language=response_language)},
            {"role": "user", "content": prompt},
        ]
        raw_answer = self.llm.chat(messages, image_path=query_image.as_posix() if query_image else None)
        answer = self._normalize_answer(raw_answer)

        warnings = self._check_answer(answer, all_chunks, all_images, sub_queries)
        if warnings and self._should_repair(warnings):
            answer = self._repair_answer(answer, warnings, prompt, query_image, response_language)
            warnings = self._check_answer(answer, all_chunks, all_images, sub_queries)

        if save_turn:
            self._save_turns(
                state,
                original_question,
                answer,
                sub_queries,
                [ch.get("chunk_id", "") for ch in all_chunks],
                [img.get("filename", "") for img in all_images[:5]],
            )
        return self._result(answer, session_id, decision, sub_queries, all_chunks, all_images, warnings)

    def _hybrid_answer(
        self,
        original_question: str,
        resolved_query: str,
        state: ConversationState,
        session_id: str,
        image_paths: List[str],
        decision: RouteDecision,
        response_language: str,
    ) -> Dict:
        manual_query, policy_query = self._split_hybrid_queries(resolved_query)
        manual_decision = RouteDecision(
            route="manual_rag",
            confidence=decision.confidence,
            reasons=decision.reasons + ["hybrid_manual_branch"],
        )
        manual_result = self._manual_answer(
            original_question,
            manual_query,
            state,
            session_id,
            image_paths,
            manual_decision,
            response_language,
            save_turn=False,
        )
        policy_answer = self.policy_answerer.answer(
            policy_query,
            decision.policy_category,
            response_language=response_language,
        )
        answer = self._merge_hybrid_answer(
            manual_result.get("answer", ""),
            policy_answer,
            response_language=response_language,
        )

        sub_queries = list(manual_result.get("sub_queries", []))
        if policy_query and policy_query not in sub_queries:
            sub_queries.append(policy_query)
        chunks = manual_result.get("chunks", [])
        images = manual_result.get("images", [])
        self._save_turns(
            state,
            original_question,
            answer,
            sub_queries,
            [ch.get("chunk_id", "") for ch in chunks],
            [img.get("filename", "") for img in images[:5]],
        )
        return self._result(
            answer,
            session_id,
            decision,
            sub_queries,
            chunks,
            images,
            manual_result.get("warnings", []),
        )

    def _check_answer(
        self,
        answer: str,
        chunks: List[Dict],
        images: List[Dict],
        sub_queries: List[str],
    ) -> List[str]:
        warnings: List[str] = []
        checks = [
            self.fact_guard.check(answer, chunks),
            self.completeness.check(answer, sub_queries),
            self.citations.check(answer, chunks),
            self.image_check.check(answer, images),
        ]
        for check in checks:
            if not check.get("pass", True) and check.get("warning"):
                warnings.append(check["warning"])
        return warnings

    def _repair_answer(
        self,
        answer: str,
        warnings: List[str],
        prompt: str,
        query_image: Optional[Path],
        response_language: str,
    ) -> str:
        if response_language == "en":
            repair_prompt = (
                f"{prompt}\n\n"
                "[Previous answer]\n"
                f"{answer}\n\n"
                "[Quality issues]\n"
                + "\n".join(f"- {w}" for w in warnings[:4])
                + "\n\nRewrite the answer in English only. Use only the provided materials, cover missing sub-questions, remove unsupported content, keep real citations, and do not add conclusions outside the materials."
            )
        else:
            repair_prompt = (
                f"{prompt}\n\n"
                "【上一版回答】\n"
                f"{answer}\n\n"
                "【质检问题】\n"
                + "\n".join(f"- {w}" for w in warnings[:4])
                + "\n\n请只基于资料重写答案：补齐遗漏子问题，删除无依据内容，保留真实来源，不要添加资料外结论。"
            )
        messages = [
            {"role": "system", "content": build_system_prompt(response_language=response_language)},
            {"role": "user", "content": repair_prompt},
        ]
        return self._normalize_answer(
            self.llm.chat(messages, image_path=query_image.as_posix() if query_image else None)
        )

    def _should_repair(self, warnings: List[str]) -> bool:
        joined = "\n".join(warnings)
        high_risk_terms = ["未在资料中找到", "未明确回应", "引用未在检索资料中", "编造"]
        return any(term in joined for term in high_risk_terms)

    def _split_hybrid_queries(self, query: str) -> tuple[str, str]:
        fragments = self._split_query_fragments(query)
        if len(fragments) > 1:
            manual_fragments = [frag for frag in fragments if not self._looks_like_policy_query(frag)]
            policy_fragments = [frag for frag in fragments if self._looks_like_policy_query(frag)]
            if manual_fragments and policy_fragments:
                product = self.cm.detect_product(query)
                manual_query = " ".join(manual_fragments)
                policy_query = " ".join(policy_fragments)
                if product and product not in manual_query:
                    manual_query = f"{product}{manual_query}"
                if product and product not in policy_query:
                    policy_query = f"{product}{policy_query}"
                return manual_query, policy_query

        sub_queries = self.planner.split(query) or [query]
        manual_parts: List[str] = []
        policy_parts: List[str] = []
        product = self.cm.detect_product(query)

        for sq in sub_queries:
            if self._looks_like_policy_query(sq):
                policy_parts.append(sq)
            else:
                manual_parts.append(sq)

        if not manual_parts:
            manual_parts = [self._remove_policy_fragments(query)]
        if not policy_parts:
            policy_parts = [query]

        manual_query = " ".join(part.strip(" ，,；;") for part in manual_parts if part.strip())
        policy_query = " ".join(part.strip(" ，,；;") for part in policy_parts if part.strip())
        if product and product not in manual_query:
            manual_query = f"{product}{manual_query}"
        if product and product not in policy_query:
            policy_query = f"{product}{policy_query}"
        return manual_query or query, policy_query or query

    def _split_query_fragments(self, query: str) -> List[str]:
        return [part.strip() for part in re.split(r"[，,；;。?？]\s*", query) if part.strip()]

    def _looks_like_policy_query(self, text: str) -> bool:
        q = (text or "").lower()
        policy_terms = [
            "保修", "质保", "维修", "售后", "退货", "换货", "退款", "发票", "物流", "快递",
            "投诉", "赔偿", "warranty", "repair", "after-sales", "after sales", "refund",
            "return", "exchange", "invoice", "shipping", "delivery", "complaint",
        ]
        return any(term in q for term in policy_terms)

    def _remove_policy_fragments(self, query: str) -> str:
        parts = re.split(r"[，,；;。?？]\s*", query)
        manual_parts = [part for part in parts if part and not self._looks_like_policy_query(part)]
        return " ".join(manual_parts) if manual_parts else query

    def _merge_hybrid_answer(self, manual_answer: str, policy_answer: str, response_language: str) -> str:
        manual_answer = manual_answer.strip()
        policy_answer = policy_answer.strip()
        if response_language == "en":
            return (
                "Product operation:\n"
                f"{manual_answer}\n\n"
                "Warranty and after-sales:\n"
                f"{policy_answer}"
            ).strip()
        return (
            "关于产品操作：\n"
            f"{manual_answer}\n\n"
            "关于保修/售后：\n"
            f"{policy_answer}"
        ).strip()

    def _save_turns(
        self,
        state: ConversationState,
        question: str,
        answer: str,
        sub_queries: List[str],
        chunk_ids: List[str],
        image_names: List[str],
    ) -> None:
        state.add_turn(Turn(role="user", content=question, sub_queries=sub_queries))
        state.add_turn(Turn(role="assistant", content=answer, retrieved_chunks=chunk_ids, answer_images=image_names))
        self.cm.save(state)

    def _result(
        self,
        answer: str,
        session_id: str,
        decision: RouteDecision,
        sub_queries: List[str],
        chunks: List[Dict],
        images: List[Dict],
        warnings: Optional[List[str]] = None,
    ) -> Dict:
        return {
            "answer": answer,
            "session_id": session_id,
            "route": decision.route,
            "route_confidence": decision.confidence,
            "route_reasons": decision.reasons,
            "sub_queries": sub_queries,
            "chunks": chunks,
            "images": images,
            "warnings": warnings or [],
        }

    def _normalize_answer(self, raw_answer) -> str:
        if isinstance(raw_answer, list) and raw_answer:
            first = raw_answer[0]
            if isinstance(first, dict):
                return str(first.get("text", first)).strip()
        if isinstance(raw_answer, dict):
            return str(raw_answer.get("text", raw_answer)).strip()
        return str(raw_answer).strip()

    def _detect_response_language(self, question: str) -> str:
        text = question or ""
        ascii_letters = len(re.findall(r"[A-Za-z]", text))
        chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
        return "en" if ascii_letters > chinese_chars else "zh"

    def _load_product_keywords(self) -> List[str]:
        keywords = list(getattr(self.cm, "product_keywords", []))
        for chunk in self.retriever.chunks_map.values():
            src = chunk.get("source_file", "")
            if src.endswith(".txt"):
                keywords.append(src[:-4].replace("手册", "").replace("说明书", ""))
            product = chunk.get("product") or chunk.get("manual_group")
            if product:
                keywords.append(str(product))
        return [k for k in keywords if k]
