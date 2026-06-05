"""
智能分块器：保护章节边界和操作步骤完整性
"""

import re
import json
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class ManualChunker:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # 说明书常见标题正则
        self.chapter_patterns = [
            r"^(?:第[一二三四五六七八九十\d]+章|Chapter\s+\d+)[\s\S]{0,30}$",
            r"^\d+[\.\、]\s*\S.{0,40}$",
            r"^\d+\.\d+\s+\S.{0,40}$",
            r"^[一二三四五六七八九十]+[\、\.]\s*\S.{0,40}$",
        ]

    def identify_chapter_boundaries(self, pages: List[Dict]) -> List[Dict]:
        """每个 txt 文件视为一个章节单元，内部再识别子标题"""
        chapters = []

        for page in pages:
            page_text = page["text"]
            lines = page_text.split('\n')

            # 第一个 txt 文件的主标题作为章节名
            main_title = page["chapter_title"]
            current_chapter = {
                "title": main_title,
                "source_file": page["source_file"],
                "pages": [page["page_num"]],
                "lines": [f"【{main_title}】"]
            }

            for line in lines:
                line_stripped = line.strip()
                if not line_stripped:
                    continue

                # 判断是否是子章节标题
                is_chapter = any(re.match(p, line_stripped) for p in self.chapter_patterns)
                if is_chapter and len(line_stripped) < 50:
                    if current_chapter["pages"]:
                        chapters.append(current_chapter)
                    current_chapter = {
                        "title": f"{main_title} - {line_stripped}",
                        "source_file": page["source_file"],
                        "pages": [page["page_num"]],
                        "lines": [line_stripped]
                    }
                else:
                    current_chapter["lines"].append(line_stripped)

            if current_chapter["pages"]:
                chapters.append(current_chapter)

        # 组装
        for ch in chapters:
            ch["full_text"] = "\n".join(ch["lines"])
            ch["start_page"] = min(ch["pages"])
            ch["end_page"] = max(ch["pages"])
            ch.pop("lines", None)
            ch.pop("pages", None)

        return chapters

    def split_chapter_into_chunks(self, chapter: Dict) -> List[Dict]:
        """在章节内部按自然边界分块"""
        text = chapter["full_text"]
        title = chapter["title"]
        source_file = chapter.get("source_file", "unknown")

        # 步骤保护正则
        step_delimiter = r"(?=(?:\n|^)(?:\d+[\.\)]\s+|Step\s+\d+\s*[:.\)]\s*|[①②③④⑤⑥⑦⑧⑨⑩]\s+))"
        segments = re.split(step_delimiter, text)
        segments = [s.strip() for s in segments if s.strip()]

        chunks = []
        current_buffer = []
        current_len = 0

        for seg in segments:
            seg_len = len(seg)

            if seg_len > self.chunk_size * 1.5:
                sub_segs = self._rough_split(seg)
            else:
                sub_segs = [seg]

            for sub in sub_segs:
                sub_len = len(sub)
                if current_len + sub_len > self.chunk_size and current_buffer:
                    chunk_text = "\n".join(current_buffer)
                    chunks.append(self._create_chunk(chunk_text, chapter, len(chunks)))

                    overlap = self._calc_overlap(current_buffer)
                    current_buffer = [overlap, sub] if overlap else [sub]
                    current_len = sum(len(s) for s in current_buffer)
                else:
                    current_buffer.append(sub)
                    current_len += sub_len

        if current_buffer:
            chunks.append(self._create_chunk("\n".join(current_buffer), chapter, len(chunks)))

        return chunks

    def _rough_split(self, text: str) -> List[str]:
        parts = re.split(r'([。；\n])', text)
        result = []
        buf = ""
        for p in parts:
            buf += p
            if len(buf) > self.chunk_size // 2:
                result.append(buf.strip())
                buf = ""
        if buf.strip():
            result.append(buf.strip())
        return result if result else [text]

    def _calc_overlap(self, buffer: List[str]) -> str:
        overlap = []
        count = 0
        for piece in reversed(buffer):
            if count >= self.chunk_overlap:
                break
            overlap.append(piece)
            count += len(piece)
        return "\n".join(reversed(overlap))

    def _create_chunk(self, text: str, chapter: Dict, idx: int) -> Dict:
        safe_title = re.sub(r'[^\w\u4e00-\u9fff]', '_', chapter["title"])[:30]
        return {
            "chunk_id": f"{safe_title}_{idx}",
            "text": text,
            "chapter_title": chapter["title"],
            "source_file": chapter.get("source_file", "unknown"),
            "start_page": chapter.get("start_page", 0),
            "end_page": chapter.get("end_page", 0),
            "char_count": len(text),
            "chunk_type": self._infer_chunk_type(text)
        }

    def _infer_chunk_type(self, text: str) -> str:
        t = text
        if any(k in t for k in ["故障", "问题", "无法", "错误", "排查", "不工作", "异常"]):
            return "故障排除"
        if any(k in t for k in ["步骤", "操作", "按", "点击", "打开", "连接", "安装", "设置"]):
            return "操作步骤"
        if any(k in t for k in ["注意", "警告", "危险", "请勿", "禁止", "务必", "小心"]):
            return "注意事项"
        if any(k in t for k in ["参数", "规格", "尺寸", "重量", "支持", "兼容", "配置", "技术"]):
            return "参数说明"
        return "一般说明"

    def process(self, pages: List[Dict]) -> List[Dict]:
        logger.info("开始识别章节边界...")
        chapters = self.identify_chapter_boundaries(pages)

        valid_chapters = [ch for ch in chapters if len(ch["full_text"]) > 30]
        logger.info(f"识别到 {len(valid_chapters)} 个有效章节/子章节")

        all_chunks = []
        for ch in valid_chapters:
            chunks = self.split_chapter_into_chunks(ch)
            all_chunks.extend(chunks)
            logger.debug(f"章节 '{ch['title'][:30]}...' -> {len(chunks)} 块")

        return all_chunks