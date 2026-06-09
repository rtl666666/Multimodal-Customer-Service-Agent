import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RouteDecision:
    route: str
    confidence: float
    reasons: List[str] = field(default_factory=list)
    policy_category: Optional[str] = None
    needs_clarification: bool = False


class IntentRouter:
    """Fast rule-based router for competition latency budgets."""

    EN_POLICY_TRIGGERS = {
        "return_exchange": [
            "return", "exchange", "7 days", "seven days", "no reason", "packaging",
            "scratch", "defect", "color difference", "wrong item", "different from picture",
        ],
        "refund_cancel": [
            "refund", "money back", "credit card", "original payment", "cancel order",
            "cancel my order", "paid", "payment", "arrival", "arrive",
        ],
        "invoice": [
            "invoice", "receipt", "tax number", "tax id", "vat", "electronic invoice",
            "paper invoice", "invoice title", "reissue invoice",
        ],
        "shipping": [
            "shipping", "delivery", "logistics", "courier", "ship", "pickup",
            "waiting for pickup", "township", "village", "remote area", "shipping fee",
            "delivery time", "not at home",
        ],
        "shipping_exception": [
            "lost parcel", "lost package", "parcel lost", "shipping damage", "damaged package",
            "damaged packaging", "product damaged", "signed", "courier refused",
        ],
        "after_sales_repair": [
            "after-sales", "after sales", "repair", "warranty", "human damage",
            "inspection", "repair fee", "parts fee", "same fault", "fault again",
            "incomplete repair", "on-site inspection", "warehouse repair",
        ],
        "warranty_service": [
            "warranty card", "proof of purchase", "purchase proof", "lifetime repair",
            "trade-in", "trial", "trial period", "extended trial",
        ],
        "manual_support": [
            "manual", "user guide", "instruction manual", "electronic manual",
            "paper manual", "where can i find",
        ],
        "complaint": [
            "complaint", "false advertising", "fake", "counterfeit", "used product",
            "stain", "missing item", "short shipment", "reship", "customer service ignored",
            "courier attitude", "compensation", "not genuine",
        ],
        "food_expiry": [
            "expiry", "expired", "near expiry", "production date", "food", "damp",
            "unsafe", "health", "shelf life",
        ],
        "enterprise_bulk": [
            "bulk purchase", "enterprise purchase", "corporate purchase", "procurement",
            "100 pieces", "20 pieces", "15 pieces",
        ],
        "customer_service_capability": [
            "smart customer service", "intelligent customer service", "what can customer service answer",
            "cannot answer", "human agent", "manual customer service", "transfer to human",
        ],
    }

    ANAPHORA_WORDS = [
        "这个", "它", "那个", "上述", "此", "该", "此产品", "该产品", "这台", "那台",
        "this", "it", "that", "this product"
    ]

    MANUAL_HINTS = [
        "怎么用", "如何", "步骤", "设置", "安装", "连接", "开启", "关闭", "调节",
        "启动", "开机", "打开", "故障", "无法", "不工作", "报错", "闪烁", "指示灯", "型号", "参数", "尺寸",
        "temperature", "connect", "setup", "enable", "disable", "troubleshoot", "error",
        "manual", "settings", "charge", "replace", "install", "turn on", "power on", "start"
    ]

    HYBRID_MANUAL_HINTS = [
        "怎么用", "步骤", "设置", "安装", "连接", "开启", "关闭", "调节",
        "启动", "开机", "打开", "故障", "无法", "不工作", "报错", "闪烁", "指示灯", "型号", "参数", "尺寸",
        "temperature", "connect", "setup", "enable", "disable", "troubleshoot", "error",
        "settings", "charge", "replace", "install", "turn on", "power on", "start"
    ]

    POLICY_PRIORITY_IDS = {
        "return_exchange",
        "refund_cancel",
        "invoice",
        "shipping",
        "shipping_exception",
        "after_sales_repair",
        "warranty_service",
        "complaint",
        "food_expiry",
        "enterprise_bulk",
        "customer_service_capability",
    }

    def __init__(self, policy_categories: List[Dict], product_keywords: List[str]):
        self.policy_categories = policy_categories
        self.product_keywords = sorted(set(product_keywords), key=len, reverse=True)

    def route(self, question: str, has_images: bool = False, session_product: str = "") -> RouteDecision:
        q = (question or "").strip()
        q_lower = q.lower()
        reasons: List[str] = []

        if has_images:
            reasons.append("request_has_images")
            return RouteDecision(route="multimodal_rag", confidence=0.95, reasons=reasons)

        if self._is_ambiguous_followup(q) and not session_product and not self._has_product(q_lower):
            reasons.append("ambiguous_followup_without_product")
            return RouteDecision(
                route="clarify",
                confidence=0.9,
                reasons=reasons,
                needs_clarification=True
            )

        policy_id, score = self._match_policy(q)
        manual_score = self._manual_score(q_lower)
        hybrid_manual_score = self._hybrid_manual_score(q_lower)
        has_product = self._has_product(q_lower) or bool(session_product)
        if policy_id and score >= 1 and hybrid_manual_score > 0 and has_product:
            reasons.append(f"hybrid_manual_score={hybrid_manual_score}")
            reasons.append(f"hybrid_policy_match_score={score}")
            return RouteDecision(
                route="hybrid",
                confidence=min(0.95, 0.62 + score * 0.05 + hybrid_manual_score * 0.04),
                reasons=reasons,
                policy_category=policy_id
            )

        if policy_id in self.POLICY_PRIORITY_IDS and score >= 1:
            reasons.append(f"priority_policy_match_score={score}")
            return RouteDecision(
                route="policy",
                confidence=min(0.95, 0.6 + score * 0.06),
                reasons=reasons,
                policy_category=policy_id
            )

        if policy_id and score >= max(2, manual_score + 1):
            reasons.append(f"policy_match_score={score}")
            return RouteDecision(
                route="policy",
                confidence=min(0.95, 0.55 + score * 0.08),
                reasons=reasons,
                policy_category=policy_id
            )

        if manual_score > 0 or self._has_product(q_lower):
            reasons.append(f"manual_score={manual_score}")
            return RouteDecision(route="manual_rag", confidence=0.75, reasons=reasons)

        if policy_id:
            reasons.append(f"weak_policy_match_score={score}")
            return RouteDecision(
                route="policy",
                confidence=0.65,
                reasons=reasons,
                policy_category=policy_id
            )

        reasons.append("default_manual_rag")
        return RouteDecision(route="manual_rag", confidence=0.45, reasons=reasons)

    def _match_policy(self, question: str) -> tuple[Optional[str], int]:
        best_id = None
        best_score = 0
        for cat in self.policy_categories:
            score = 0
            for trigger in cat.get("triggers", []):
                if trigger and trigger.lower() in question.lower():
                    score += 2 if len(trigger) >= 3 else 1
            for trigger in self.EN_POLICY_TRIGGERS.get(cat.get("id", ""), []):
                if trigger and trigger.lower() in question.lower():
                    score += 2 if len(trigger) >= 4 else 1
            if score > best_score:
                best_id = cat.get("id")
                best_score = score
        return best_id, best_score

    def _manual_score(self, q_lower: str) -> int:
        return sum(1 for hint in self.MANUAL_HINTS if hint.lower() in q_lower)

    def _hybrid_manual_score(self, q_lower: str) -> int:
        return sum(1 for hint in self.HYBRID_MANUAL_HINTS if hint.lower() in q_lower)

    def _has_product(self, q_lower: str) -> bool:
        return any(prod.lower() in q_lower for prod in self.product_keywords if prod)

    def _is_ambiguous_followup(self, question: str) -> bool:
        if len(question) > 30:
            return False
        return any(w.lower() in question.lower() for w in self.ANAPHORA_WORDS)
