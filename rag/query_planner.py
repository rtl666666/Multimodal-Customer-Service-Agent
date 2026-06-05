"""
一题多问拆分器（规则版，无需模型，秒级完成）
"""

import re
from typing import List

class QueryPlanner:
    def split(self, query: str) -> List[str]:
        query = query.strip()
        if not query:
            return []

        # 1. 预处理：提取可能的“核心词”（前10个字里名词，简单模拟）
        # 目的是防止拆分后后面句子失去上下文
        subject = query[:6] 

        # 策略1: 多个问号拆分 + 语义合并
        question_marks = query.count("？") + query.count("?")
        if question_marks >= 2:
            # 使用正则切分，但保留分隔符
            parts = re.split(r'([？?])', query)
            raw_sub_queries = []
            buf = ""
            for p in parts:
                buf += p
                if p in "？?":
                    if len(buf.strip()) > 5:
                        raw_sub_queries.append(buf.strip())
                    buf = ""
            
            if buf.strip() and len(buf.strip()) > 5:
                raw_sub_queries.append(buf.strip())

            if len(raw_sub_queries) > 2:
                # 【关键优化点】：如果超过2个问题，把后面的全部合并
                # 这样既不丢信息，又把检索次数压到了2次
                final_queries = [raw_sub_queries[0]]
                combined_others = " ".join(raw_sub_queries[1:])
                final_queries.append(combined_others)
                return final_queries
            return raw_sub_queries

        # 策略2: 连接词拆分
        split_patterns = [
            r'(.+?)(?:以及|另外|还有|同时|顺便|再者|其次)(.+)',
            r'(.+?)(?:[,，]\s*)(?:怎么|如何|怎样|为什么|是否|能否|可以)(.+)',
        ]
        for pat in split_patterns:
            m = re.match(pat, query)
            if m:
                q1 = m.group(1).strip()
                q2 = m.group(2).strip()
                # 【优化点】：给第二句补一点第一句的开头，增强检索相关性
                if len(q1) > 5 and len(q2) > 5:
                    if subject not in q2:
                        q2 = f"{subject} {q2}"
                    if not q2.endswith("？") and not q2.endswith("?"):
                        q2 += "？"
                    return [q1, q2]

        # 兜底: 单问题
        return [query]