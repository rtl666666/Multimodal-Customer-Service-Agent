"""
完整性检查 v2：基于 n-gram 交集判断，消除同义改写导致的误报。
"""

import re
from typing import List, Dict


class CompletenessChecker:
    def _extract_ngrams(self, text: str, min_len: int = 2, max_len: int = 3) -> set:
        """提取文本中所有中文 n-gram"""
        # 只保留中文字符
        cn_only = re.sub(r'[^\u4e00-\u9fff]', '', text)
        ngrams = set()
        for n in range(min_len, max_len + 1):
            for i in range(len(cn_only) - n + 1):
                ngrams.add(cn_only[i:i+n])
        return ngrams

    def check(self, answer: str, sub_queries: List[str]) -> Dict:
        """
        检查每个子问题是否在回答中有对应内容。
        策略：提取子问题的中文 2-3 字 n-gram，与回答的 n-gram 求交集。
        只要有交集，就认为已回应（容忍同义改写）。
        """
        if not sub_queries:
            return {"pass": True, "missing": []}

        # 提取回答的 n-gram 集合
        ans_ngrams = self._extract_ngrams(answer, 2, 3)

        missing = []
        for sq in sub_queries:
            # 去掉疑问词和标点，保留核心内容
            clean = re.sub(r'[怎么如何怎样为什么是否能否可以什么多少哪里|？\?]', '', sq).strip()
            if not clean:
                continue

            # 提取子问题的 n-gram
            sq_ngrams = self._extract_ngrams(clean, 2, 3)

            # 如果子问题里有英文/数字，也直接检查
            has_ascii = bool(re.search(r'[a-zA-Z0-9]', clean))
            ascii_match = clean.lower() in answer.lower() if has_ascii else False

            # 判断：n-gram 有交集，或 ASCII 直接命中
            if not (sq_ngrams & ans_ngrams) and not ascii_match:
                missing.append(sq)

        return {
            "pass": len(missing) == 0,
            "missing": missing,
            "warning": "以下子问题可能未在回答中明确回应：" + "; ".join(missing) if missing else ""
        }