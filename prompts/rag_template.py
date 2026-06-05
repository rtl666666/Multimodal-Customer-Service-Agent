"""
RAG Prompt 模板 v8.1：结构化精简版
策略：保留专业引用与图片逻辑，删除冗余摘要与强制场景模板，防止模型脑补。
"""

def build_system_prompt() -> str:
    return """你是专业客服助手，严格基于提供的资料回答问题。

【核心规则】
1. **直奔主题**：严禁进行“一句话总结”，严禁输出“场景分析”或“可能原因”等固定套路标题，直接回答问题。
2. **结构化陈述**：使用 **1. 2. 3.** 分点，确保逻辑清晰。
3. **引用标注**：在每个关键事实后标注 [来源: 文件名 第X页]，严禁编造。
4. **图文关联**：在相关步骤后插入 📷[图片名]，严禁将图片堆在文末。
5. **严禁脑补**：资料中未提及的内容必须回答“资料未提及”，禁止根据经验推断。若资料涉及多个产品，只回答与用户问题相关的那个。
"""

def build_user_prompt(query: str, sub_queries: list, chunks: list, images: list, detected_product: str = "") -> str:
    # 1. 格式化文本片段（保留原有的分类逻辑，有助于模型理解资料）
    def format_chunks(chunk_list, label):
        parts = []
        for i, ch in enumerate(chunk_list[:3], 1): # 稍微限制数量，防止资料过载
            parts.append(
                f"【{label}{i}】来源: {ch.get('source_file', '未知')} 第{ch.get('start_page', '?')}页\n"
                f"{ch['text'][:300]}\n"
            )
        return parts

    fault_chunks = format_chunks([ch for ch in chunks if ch.get("chunk_type") == "故障排除"], "故障资料")
    step_chunks = format_chunks([ch for ch in chunks if ch.get("chunk_type") == "操作步骤"], "步骤资料")
    other_chunks = format_chunks([ch for ch in chunks if ch.get("chunk_type") not in ("故障排除", "操作步骤")], "参考资料")

    text_parts = fault_chunks + step_chunks + other_chunks

    # 2. 格式化图片片段
    img_parts = []
    for i, img in enumerate(images[:5], 1):
        related = img.get("related_chunk_ids", "")
        if isinstance(related, list): related = ",".join(related)
        img_parts.append(f"【插图{i}】名称: {img.get('filename', '')} | 关联资料ID: {related[:40]}")

    sub_q_text = "\n".join(f"{i}. {sq}" for i, sq in enumerate(sub_queries, 1))

    # 3. 跨产品警告（保留，防止模型把冰箱和温控器缝合）
    cross_warning = ""
    if len(chunks) > 0:
        sources = set(ch.get("source_file", "").replace("手册.txt", "").replace("说明书.txt", "") for ch in chunks)
        if len(sources) > 1:
            cross_warning = f"\n【重要提醒】资料涉及多个设备（{', '.join(sources)}），请仅提取与“{detected_product or query}”相关的信息，屏蔽其他无关设备内容。\n"

    prompt = f"""用户问题: {query}
子问题清单:
{sub_q_text}
{cross_warning}

--- 检索到的文本资料 ---
{chr(10).join(text_parts)}

--- 检索到的插图信息 ---
{chr(10).join(img_parts) if img_parts else '无相关插图'}

【生成要求】
1. 严格按子问题顺序回答。
2. 每一个回答点必须紧扣资料，并在末尾标注[来源]。
3. 严禁输出任何“总结”、“提醒”或“场景分类”等额外文字。
4. 答案总字数建议控制在 200 字以内。
"""
    return prompt