"""
Prompt builders for the competition RAG path.

The scoring rubric rewards direct, complete, well-structured answers with
grounded citations and useful image references. Keep the prompt strict and
evidence-centric.
"""

from typing import Dict, List


def build_system_prompt(response_language: str = "zh") -> str:
    if response_language == "en":
        return """You are a professional customer-service assistant. You must answer product-manual questions strictly based on the provided evidence.

Rules:
1. Answer in English because the user asked in English.
2. Answer the user's question directly. Do not use filler headings such as "Summary", "Scenario analysis", or "Possible reasons".
3. If there are multiple sub-questions, answer them in order and do not omit any.
4. Add a real citation after each key fact, using this format: [Source: filename page X].
5. If relevant images are available, insert them after the corresponding step or fact, for example: 📷[img_0001.png]. Do not dump all images at the end.
6. If the evidence does not mention something, say "The provided materials do not mention this." Do not fill gaps from general knowledge.
7. If retrieved evidence includes multiple products, use only the content relevant to the user's product or question.
8. The answer should sound like customer service: clear, natural, and actionable, without inventing discounts, policies, or promises outside the manual.
"""

    return """你是专业客服助手。你必须严格基于提供的证据回答产品说明书问题。

规则：
1. 直接回答用户问题，不输出“总结”“场景分析”“可能原因”等套路标题。
2. 多个子问题必须按顺序逐项回答，不能漏答。
3. 每个关键事实后标注真实来源，格式为 [来源: 文件名 第X页]。
4. 如有相关图片，在对应步骤或事实后插入 📷[图片名]；不要把图片集中堆在文末。
5. 资料未提及时，明确说“资料未提及”，不要根据经验补充。
6. 如果检索资料涉及多个产品，只提取与用户问题最相关的产品内容。
7. 答案要像客服：清楚、自然、可操作，但不要编造优惠、政策或手册外承诺。
"""


def build_user_prompt(
    query: str,
    sub_queries: List[str],
    chunks: List[Dict],
    images: List[Dict],
    detected_product: str = "",
    response_language: str = "zh",
) -> str:
    evidence_text = _format_evidence(chunks, images, response_language=response_language)
    sub_q_text = "\n".join(f"{i}. {sq}" for i, sq in enumerate(sub_queries, 1)) or f"1. {query}"
    if response_language == "en":
        product_line = f"Detected product: {detected_product}\n" if detected_product else ""
        return f"""User question: {query}
{product_line}
Sub-questions:
{sub_q_text}

Evidence:
{evidence_text}

Answer requirements:
1. Answer in English only.
2. Answer the sub-questions in order. Use 1. 2. 3. where helpful.
3. Prioritize concrete steps, status meanings, troubleshooting conclusions, or parameter conclusions.
4. Add [Source: filename page X] after each key fact.
5. If images are available, place the most relevant image after the matching sentence, for example 📷[img_0001.png].
6. Do not include broad advice unrelated to the evidence. If evidence is insufficient, say "The provided materials do not mention this."
"""

    product_line = f"已识别产品：{detected_product}\n" if detected_product else ""

    return f"""用户问题：{query}
{product_line}
子问题清单：
{sub_q_text}

证据资料：
{evidence_text}

回答要求：
1. 按子问题顺序回答，必要时使用 1. 2. 3. 分点。
2. 优先给出操作步骤、状态含义、故障排查结论或参数结论。
3. 对每个关键事实加 [来源: 文件名 第X页]。
4. 有图片时，将最相关的图片放在对应句子后，例如 📷[img_0001.png]。
5. 不要输出与证据无关的泛泛建议；证据不足时说明资料未提及。
"""


def _format_evidence(chunks: List[Dict], images: List[Dict], response_language: str = "zh") -> str:
    if not chunks:
        if response_language == "en":
            return "No reliable manual evidence was retrieved."
        return "未检索到可靠说明书证据。"

    image_by_chunk = _build_image_lookup(images)
    lines: List[str] = []

    for idx, chunk in enumerate(chunks[:8], 1):
        source = chunk.get("source_file", "未知")
        page = chunk.get("start_page", "?")
        title = chunk.get("section_title") or chunk.get("chapter_title") or ""
        chunk_type = chunk.get("chunk_type", "参考资料")
        text = (chunk.get("text") or "").replace("\n", " ").strip()
        if len(text) > 520:
            text = text[:520] + "..."

        related_images = image_by_chunk.get(chunk.get("chunk_id", ""), [])
        img_text = ""
        if related_images:
            img_text = (" | Related images: " if response_language == "en" else " | 相关图片: ") + ", ".join(related_images[:3])

        if response_language == "en":
            lines.append(
                f"[Evidence {idx}] Type: {chunk_type} | Source: {source} page {page} | Title: {title}{img_text}\n{text}"
            )
        else:
            lines.append(
                f"【证据{idx}】类型: {chunk_type} | 来源: {source} 第{page}页 | 标题: {title}{img_text}\n{text}"
            )

    image_marker = "Related images" if response_language == "en" else "相关图片"
    if images and not any(image_marker in line for line in lines):
        img_names = [img.get("filename", "") for img in images[:5] if img.get("filename")]
        if img_names:
            if response_language == "en":
                lines.append("[Available images] " + ", ".join(img_names))
            else:
                lines.append("【可用图片】" + ", ".join(img_names))

    return "\n\n".join(lines)


def _build_image_lookup(images: List[Dict]) -> Dict[str, List[str]]:
    lookup: Dict[str, List[str]] = {}
    for img in images:
        filename = img.get("filename", "")
        if not filename:
            continue
        related = img.get("related_chunk_ids", [])
        if isinstance(related, str):
            related = [x.strip() for x in related.split(",") if x.strip()]
        for cid in related:
            lookup.setdefault(cid, []).append(filename)
    return lookup
