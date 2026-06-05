"""
图片相关性校验：验证回答中引用的图片名是否在检索召回结果中。
"""

import re
from typing import List, Dict


class ImageRelevanceChecker:
    def check(self, answer: str, retrieved_images: List[Dict]) -> Dict:
        """
        提取回答中 📷[img_xxxx.png] 或 img_xxxx.png 的引用，核对是否在检索结果中。
        """
        valid_images = {img.get("filename", "") for img in retrieved_images}

        # 匹配 📷[img_xxxx.png] 或直接出现的 img_xxxx.png
        mentioned = re.findall(r'📷\s*\[?([a-zA-Z0-9_]+\.(?:png|jpg|jpeg|gif))\]?', answer)
        # 也匹配没有 📷 前缀但带 .png 的
        mentioned += re.findall(r'\b(img_\d{4,}\.(?:png|jpg|jpeg|gif))\b', answer)

        invalid = []
        for img_name in set(mentioned):
            if img_name not in valid_images:
                invalid.append(img_name)

        return {
            "pass": len(invalid) == 0,
            "invalid_images": invalid,
            "warning": "以下图片未在检索结果中召回，可能为编造：" + "; ".join(invalid) if invalid else ""
        }