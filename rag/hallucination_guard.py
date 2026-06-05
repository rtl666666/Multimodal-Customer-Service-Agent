"""
幻觉检查 v5：单位标准化（℃↔摄氏度，℉↔华氏度），消除符号/文字差异导致的误报
"""

import re
from typing import List, Dict


class SimpleHallucinationGuard:
    STOP_WORDS = {
        "all", "multimodal", "customer", "service", "agent",
        "data", "processed", "images", "img", "png", "jpg",
        "d", "all_my_project", "multimodal_customer_service_agent"
    }

    def _normalize(self, text: str) -> str:
        """
        归一化：小写、去空格、去标点、统一单位写法
        """
        text = text.lower()
        text = re.sub(r'\s+', '', text)
        text = re.sub(r'[，。！？、；：“”''（）【】\[\]{}]', '', text)

        # 【关键修复】统一温度单位写法，消除 ℃/°C ↔ 摄氏度 的差异
        text = re.sub(r'℃|°c|°C', '摄氏度', text)
        text = re.sub(r'℉|°f|°F', '华氏度', text)

        # 统一其他常见单位
        text = re.sub(r'分(?!钟)', '分钟', text)  # "10分" -> "10分钟"（但避免"分钟"变"分钟钟"）
        text = re.sub(r'小时(?![年月])', '小时', text)  # 确保一致性

        return text

    def _contains_range(self, item_norm: str, source_norm: str) -> bool:
        nums = re.findall(r'\d+', item_norm)
        unit = re.sub(r'\d+[\-~]', '', item_norm)
        unit = re.sub(r'\d+', '', unit)
        if not unit or len(nums) < 2:
            return False
        for n in nums:
            if n not in source_norm:
                return False
        if unit not in source_norm:
            return False
        return True

    def check(self, answer: str, chunks: List[Dict]) -> Dict:
        source_raw = " ".join(ch["text"] for ch in chunks)
        source_normalized = self._normalize(source_raw)

        # 1. 提取范围数字（如 10-15分钟, 16~30摄氏度）
        ranges = re.findall(r'\d+[.\d]*\s*[-~]\s*\d+[.\d]*\s*[分钟小时天秒年月度伏安瓦摄氏度℉℃]+', answer)

        # 2. 移除范围表达式，防止内部数字被单独匹配
        answer_clean = answer
        for r in ranges:
            answer_clean = answer_clean.replace(r, '')

        # 3. 提取普通数字+单位
        numbers = re.findall(r'\d+[.\d]*\s*[分钟小时天秒年月度伏安瓦摄氏度℉℃]+', answer_clean)
        # 4. 提取型号词
        models = re.findall(r'[A-Z][A-Za-z0-9.\-]+[A-Za-z0-9]', answer_clean)

        suspicious = []
        checked = set()

        # 检查范围
        for item in ranges:
            item_clean = item.strip()
            item_norm = self._normalize(item_clean)
            if item_norm in checked:
                continue
            checked.add(item_norm)
            if len(item_norm) < 3 or item_norm in self.STOP_WORDS:
                continue
            if not self._contains_range(item_norm, source_normalized) and item_norm not in source_normalized:
                suspicious.append(item_clean)

        # 检查普通数字
        for item in numbers:
            item_clean = item.strip()
            item_norm = self._normalize(item_clean)
            if item_norm in checked:
                continue
            checked.add(item_norm)
            if item_norm.isdigit() or len(item_norm) < 3 or item_norm in self.STOP_WORDS:
                continue
            if item_norm not in source_normalized:
                suspicious.append(item_clean)

        # 检查型号
        for item in models:
            item_clean = item.strip()
            item_norm = self._normalize(item_clean)
            if item_norm in checked:
                continue
            checked.add(item_norm)
            if len(item_norm) < 3 or item_norm in self.STOP_WORDS:
                continue
            if item_norm not in source_normalized:
                suspicious.append(item_clean)

        return {
            "pass": len(suspicious) == 0,
            "suspicious_items": suspicious,
            "warning": "以下信息未在资料中找到明确依据：" + ", ".join(suspicious) if suspicious else ""
        }