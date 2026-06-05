"""
模板生成器：清理原始标记，限制图片数量，输出人类可读格式。
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class TemplateGenerator:
    def generate(self, original_query: str, sub_queries: List[str],
                 all_chunks: List[Dict], all_images: List[Dict]) -> str:

        # 去重图片，并限制数量（每子问题最多 2 张，总共最多 5 张）
        seen_img = set()
        unique_images = []
        for img in all_images:
            iid = img.get("img_id")
            if iid and iid not in seen_img:
                seen_img.add(iid)
                unique_images.append(img)
                if len(unique_images) >= 5:
                    break

        lines = []
        lines.append("您好！针对您的问题，我为您整理了以下信息：\n")

        if len(sub_queries) > 1:
            for idx, sq in enumerate(sub_queries, 1):
                lines.append(f"**{idx}. {sq}**\n")
                relevant = self._select_for_subquery(sq, all_chunks)
                
                # 每个子问题最多展示 3 个文本块
                for ch in relevant[:3]:
                    text = self._clean_text(ch["text"])
                    source = f"{ch.get('source_file', '未知')} (第{ch.get('start_page', '?')}页)"
                    lines.append(f"{text}")
                    lines.append(f"*来源: {source}*")
                    lines.append("")

                # 该子问题关联的图（最多 2 张）
                img_for_sq = self._find_images_for_subquery(sq, unique_images)
                for img in img_for_sq[:2]:
                    lines.append(f"📷 相关图示: {img.get('filename', '')}")
                    lines.append("")

        else:
            # 单问题
            for ch in all_chunks[:5]:
                text = self._clean_text(ch["text"])
                source = f"{ch.get('source_file', '未知')} (第{ch.get('start_page', '?')}页)"
                lines.append(f"{text}")
                lines.append(f"*来源: {source}*")
                lines.append("")

            if unique_images:
                lines.append("📷 相关图示:")
                for img in unique_images[:3]:
                    lines.append(f"   {img.get('filename', '')}")
                lines.append("")

        lines.append("---")
        lines.append("如果您还有其他问题，欢迎继续追问！")
        return "\n".join(lines)

    def _clean_text(self, raw: str) -> str:
        """清理原始文本中的机器标记"""
        # 去掉 <PIC> 标记
        text = raw.replace("<PIC>", "").replace("<pic>", "")
        # 把 \n 转成真换行，再去掉多余空行
        text = text.replace("\\n", "\n").replace("\n\n\n", "\n\n")
        # 去掉行首多余空格
        lines = [l.strip() for l in text.split('\n')]
        return "\n".join(l for l in lines if l)

    def _select_for_subquery(self, sub_query: str, chunks: List[Dict]) -> List[Dict]:
        """为子问题选择最相关的 chunk"""
        keywords = set(sub_query.lower().split())
        scored = []
        for ch in chunks:
            text_lower = ch["text"].lower()
            score = sum(1 for kw in keywords if len(kw) > 1 and kw in text_lower)
            scored.append((score, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ch for _, ch in scored]

    def _find_images_for_subquery(self, sub_query: str, images: List[Dict]) -> List[Dict]:
        """为子问题找最相关的图"""
        keywords = set(sub_query.lower().split())
        scored = []
        for img in images:
            orig = img.get("original_name", "").lower()
            score = sum(1 for kw in keywords if len(kw) > 1 and kw in orig)
            scored.append((score, img))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [img for _, img in scored if _ > 0] or images[:2]