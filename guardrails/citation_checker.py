"""
引用校验：验证回答中的 [来源: 文件.txt 第X页] 是否真实存在于检索结果中。
"""

import re
from typing import List, Dict


class CitationChecker:
    def check(self, answer: str, chunks: List[Dict]) -> Dict:
        """
        提取回答中的所有引用标注，与检索到的 chunks 核对。
        """
        # 构建真实引用库
        valid_citations = set()
        for ch in chunks:
            src = ch.get("source_file", "未知")
            page = ch.get("start_page", "?")
            valid_citations.add(f"{src} 第{page}页")
            valid_citations.add(f"{src} page {page}")

        # 提取回答中的引用
        found_citations = re.findall(r'\[(?:来源|Source):\s*([^]]+)\]', answer, flags=re.IGNORECASE)
        fake = []
        for cite in found_citations:
            cite_clean = cite.strip()
            # 宽容匹配：只要 source_file 和页码对得上
            matched = any(
                cite_clean == vc or cite_clean in vc or vc in cite_clean
                for vc in valid_citations
            )
            if not matched:
                fake.append(cite_clean)

        return {
            "pass": len(fake) == 0,
            "fake_citations": fake,
            "warning": "以下引用未在检索资料中找到对应来源：" + "; ".join(fake) if fake else ""
        }
