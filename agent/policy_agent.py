import json
from pathlib import Path
from typing import Dict, List, Optional


class PolicyKnowledge:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.version = data.get("version", "")
        self.note = data.get("note", "")
        self.default_style = data.get("default_style", {})
        self.categories: List[Dict] = data.get("categories", [])
        self._by_id = {c.get("id"): c for c in self.categories}

    def get(self, category_id: Optional[str]) -> Optional[Dict]:
        if not category_id:
            return None
        return self._by_id.get(category_id)

    def category_ids(self) -> List[str]:
        return [c.get("id", "") for c in self.categories if c.get("id")]


ENGLISH_POLICY_POINTS = {
    "return_exchange": [
        "Eligible products generally support 7-day no-reason returns or exchanges. The product should remain intact, not affect resale, and the original packaging, accessories, gifts, and purchase proof should be kept where possible.",
        "If the product has a quality issue, wrong shipment, missing item, shipping damage, or a clear mismatch with the product page, you can prioritize a return, exchange, reshipment, or after-sales handling.",
        "For non-quality returns or exchanges, the customer usually bears the return shipping cost. If the issue is confirmed as a quality issue, wrong shipment, missing item, or shipping damage, the merchant usually bears the relevant shipping cost.",
        "After the 7-day no-reason period, quality issues or warranty-covered issues can still be handled through after-sales inspection, repair, or the applicable service rules.",
        "Changing to another style or size depends on stock and resale condition. Any price difference is usually settled based on the actual difference.",
    ],
    "refund_cancel": [
        "If the order has not shipped, you can usually request cancellation. After cancellation succeeds, a full refund is generally available.",
        "If the order has shipped or been received, it needs to follow the return or after-sales process. Whether a full refund is available depends on product condition, responsibility, and return inspection.",
        "Refunds are usually returned to the original payment method. After approval, the refund is usually initiated within 1-3 business days; bank cards or credit cards may take 3-7 business days depending on the payment institution or bank.",
        "Credit-card payments are usually refunded to the same credit-card account. The posting time may depend on the bank billing cycle.",
        "If the refund has not arrived after a long time, provide the order number and payment proof so customer service can help check the refund status.",
    ],
    "invoice": [
        "Products generally support invoice issuance based on the order.",
        "Common invoice types include electronic general invoices. For a company invoice title, please provide the accurate company name and taxpayer identification number. Whether a VAT special invoice is supported should be confirmed on the order page or by customer service.",
        "Electronic invoices are usually issued within 1-3 business days after order completion or receipt confirmation, and can be viewed in order details, the reserved email address, or an entry provided by customer service.",
        "If the invoice title or tax number is incorrect, contact customer service as soon as possible to request correction or reissuance. Whether it can be reissued depends on the actual invoice status.",
        "For enterprise bulk purchases involving combined invoicing, VAT special invoices, or title corrections, provide the purchase order list, company title, and tax number for unified verification.",
    ],
    "shipping": [
        "A logistics status of waiting for pickup usually means the product has been packed or a waybill has been generated and is waiting for the courier to pick it up. Pickup information usually updates within 24 hours.",
        "If there is still no pickup update after 24 hours, contact customer service so they can urge the warehouse or courier to handle it.",
        "Most areas are generally deliverable. Township delivery depends on the exact address and may be slower than urban delivery.",
        "Township delivery generally does not require extra shipping fees and usually follows the same shipping fee as urban areas. Under normal conditions, orders ship within 48 hours; township delivery takes about 3-5 days, and remote townships may take 5-7 days. Final timing depends on actual logistics.",
        "Overseas delivery, remote areas, or special bulky items may involve extra shipping fees and longer delivery time, which need to be checked by address and product type.",
        "If you are not at home when the courier arrives, you can contact the courier to reschedule, temporarily store the parcel at a station/locker, or arrange redelivery according to the courier company's rules.",
    ],
    "shipping_exception": [
        "If there is parcel loss, shipping damage, damaged packaging, or product damage found after receipt, contact customer service as soon as possible to register the exception.",
        "Even if you signed without checking on the spot, you can still submit product photos, outer-packaging photos, waybill photos, or an unboxing video for after-sales verification.",
        "If the issue is verified as caused by shipping or fulfillment, customer service can arrange reshipment, exchange, refund, or file a claim with the courier depending on the case.",
        "For lost parcels, the courier company usually needs to check tracking and responsibility. Customer service can help follow up, and the processing time depends on the courier's investigation.",
    ],
    "after_sales_repair": [
        "After-sales repair generally covers product functional faults, quality inspection, repair, and parts replacement.",
        "For non-human quality issues within the warranty period, you can usually request free inspection, repair, or replacement according to the rules. Fees should not be charged for warranty-covered parts without a clear basis.",
        "Human-caused damage can also be submitted for inspection and repair, but it is usually not covered by free warranty. Fees depend on the inspection result, damaged part, parts cost, and labor cost, and should be confirmed before repair.",
        "If repair exceeds the promised time, the same fault reappears shortly after repair, or the repair seems incomplete, the case should be escalated for review, with priority given to re-inspection, re-repair, or further negotiation.",
        "If the same fault reappears shortly after repair and is confirmed to be caused by incomplete or faulty previous repair, free re-repair should be prioritized, and the repair warranty period can be discussed for extension.",
        "For large equipment that must be taken back to the warehouse after on-site inspection, record the equipment condition, handover proof, and shipping protection. Any new damage during return transport should be checked against the handover record.",
    ],
    "warranty_service": [
        "After-sales coverage is usually verified by order records, purchase proof, product serial number, and after-sales system records. If the warranty card is lost, you can still provide the order number or purchase proof for verification.",
        "Lifetime repair depends on the specific product and service policy. Even if lifetime free repair is not supported, paid repair or parts service may still be available.",
        "Trade-in, trial use, and trial extension are special services. Whether they are supported depends on the activity page, order rules, or customer-service verification.",
        "If a non-human fault occurs during a trial period, apply for after-sales inspection first. If a quality issue is confirmed, handling may include exchange, repair, or adjustment of the trial plan according to the rules.",
    ],
    "manual_support": [
        "Products generally provide an electronic manual or user guide, which can be viewed through order details, the product page, the brand website, or a download entry provided by customer service.",
        "Whether a printed manual is included depends on the specific product package. If you did not receive one, customer service can help confirm or provide an electronic version.",
        "If you need the manual for a specific model, provide the product model or order number so customer service can match the correct version.",
    ],
    "complaint": [
        "For quality issues, missing items, suspected used/refurbished/counterfeit goods, stains, false advertising, service attitude problems, or logistics service issues, you can submit a complaint and customer service should first record and acknowledge the issue.",
        "If a missing or short-shipped item is verified, customer service can arrange reshipment, refund, or another handling plan. If reshipment has been delayed for a long time, it should be escalated for follow-up.",
        "For suspected counterfeit, used, stained, refurbished, or seriously misdescribed products, the case should be escalated for verification and then handled by return, exchange, refund, or complaint processing according to the result.",
        "For courier attitude problems, record the tracking number, time, and details so customer service can help report and follow up with the courier company.",
        "If compensation is requested, responsibility and loss proof should be verified first, then compensation can be discussed according to platform rules.",
    ],
    "food_expiry": [
        "If you receive food products that are near expiry, suspected expired, damp, or damaged, stop eating them and keep photos of the product, packaging, and production date.",
        "If the product page did not clearly mark near-expiry status or the product does not match the sales commitment, you can request a return and refund, and customer service can verify whether further compensation is needed.",
        "If you feel unwell after eating, seek medical attention promptly and keep diagnosis records, product batch information, and order details so customer service can escalate the case.",
        "Food-safety issues should be escalated for priority verification, including batch tracing and storage/shipping review if needed.",
    ],
    "enterprise_bulk": [
        "For enterprise bulk purchases with multiple issues such as quality problems, missing items, and incorrect invoice title, register the issues by type and create a unified after-sales case.",
        "Quality-problem items can be handled by exchange, repair, or refund based on quantity and proof. Missing items can be reshipped or refunded after warehouse verification.",
        "For an incorrect invoice title, submit the correct company title and tax number to request correction or reissuance. Whether it can be reissued depends on actual invoice status.",
        "For bulk issues, provide the purchase order number, item list, affected quantities, photos/videos, and order details so customer service can verify everything together and give a processing timeline.",
    ],
    "customer_service_capability": [
        "The smart customer service can answer common order and after-sales questions, including returns/exchanges, refunds, invoices, delivery, logistics exceptions, repairs, warranty proof, and complaints.",
        "For product usage, troubleshooting, specifications, accessory installation, or manual content, it will prioritize answers based on product manuals and related images.",
        "If a question requires real-time order lookup, personal-information verification, liability judgment, or goes beyond the available materials, it will ask for the order number, proof, or suggest transferring to human customer service.",
        "The smart customer service cannot replace human approval for operations such as refund approval, compensation confirmation, repair quotation confirmation, or invoice reissue review; these should be escalated to a human agent or after-sales specialist.",
    ],
}

ENGLISH_ASK_FOR = {
    "订单号": "order number",
    "商品照片": "product photos",
    "包装照片": "packaging photos",
    "问题描述": "issue description",
    "支付方式": "payment method",
    "退款申请时间": "refund request time",
    "发票抬头": "invoice title",
    "税号": "tax number",
    "接收邮箱": "receiving email address",
    "收货地址": "shipping address",
    "物流单号": "tracking number",
    "外包装照片": "outer-packaging photos",
    "商品损坏照片": "photos of product damage",
    "维修单号": "repair ticket number",
    "故障描述": "fault description",
    "故障照片或视频": "fault photos or videos",
    "购买凭证": "purchase proof",
    "商品序列号": "product serial number",
    "活动页面截图": "activity page screenshot",
    "商品型号": "product model",
    "问题照片或视频": "issue photos or videos",
    "沟通记录": "communication records",
    "生产日期照片": "production-date photos",
    "受潮或破损照片": "damp or damaged packaging photos",
    "采购订单号": "purchase order number",
    "问题商品清单": "list of affected products",
    "正确发票抬头和税号": "correct invoice title and tax number",
    "相关凭证": "related proof",
}


class PolicyAnswerer:
    def __init__(self, knowledge: PolicyKnowledge):
        self.knowledge = knowledge

    def answer(self, question: str, category_id: Optional[str], response_language: str = "zh") -> str:
        category = self.knowledge.get(category_id)
        if not category:
            category = self._best_effort_category(question)
        if response_language == "en":
            return self._answer_en(category)

        opening = self.knowledge.default_style.get("opening", "您好，关于您的问题可以这样处理：")
        closing = self.knowledge.default_style.get(
            "closing",
            "如果方便，请提供订单号和相关凭证，我可以继续帮您核实并推进处理。"
        )

        if not category:
            return (
                f"{opening}\n\n"
                "1. 您的问题属于订单或售后政策类咨询，需要结合订单状态进一步核实。\n"
                "2. 请提供订单号、问题描述和相关凭证，客服可以继续协助查询。\n\n"
                f"{closing}"
            )

        points = category.get("answer_points", [])
        ask_for = category.get("ask_for", [])
        lines = [opening, ""]
        for idx, point in enumerate(points[:6], start=1):
            lines.append(f"{idx}. {point}")
        if ask_for:
            lines.append("")
            lines.append(f"需要继续处理时，建议提供：{'、'.join(ask_for[:4])}。")
        lines.append("")
        lines.append(closing)
        return "\n".join(lines)

    def _answer_en(self, category: Optional[Dict]) -> str:
        opening = "Hello. You can handle this as follows:"
        closing = "If convenient, please provide the order number and related proof so customer service can verify and continue processing."

        if not category:
            return (
                f"{opening}\n\n"
                "1. Your question appears to be about an order or after-sales policy and needs to be verified with the order status.\n"
                "2. Please provide the order number, issue description, and related proof so customer service can assist with further checking.\n\n"
                f"{closing}"
            )

        category_id = category.get("id", "")
        points = ENGLISH_POLICY_POINTS.get(category_id)
        if not points:
            points = [
                "This is an order or after-sales policy question. The exact handling should be verified against the order status and available proof.",
                "Please provide the order number, issue description, and relevant photos or documents so customer service can continue processing.",
            ]

        lines = [opening, ""]
        for idx, point in enumerate(points[:6], start=1):
            lines.append(f"{idx}. {point}")

        ask_for = category.get("ask_for", [])
        if ask_for:
            translated = [ENGLISH_ASK_FOR.get(item, item) for item in ask_for[:4]]
            lines.append("")
            lines.append("For further handling, please provide: " + ", ".join(translated) + ".")
        lines.append("")
        lines.append(closing)
        return "\n".join(lines)

    def _best_effort_category(self, question: str) -> Optional[Dict]:
        best = None
        best_score = 0
        q = question.lower()
        for category in self.knowledge.categories:
            score = sum(1 for trigger in category.get("triggers", []) if trigger.lower() in q)
            if score > best_score:
                best = category
                best_score = score
        return best
