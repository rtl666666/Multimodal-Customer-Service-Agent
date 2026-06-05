"""
TXT 说明书解析器：遍历所有 txt 文件，保留文件名作为章节标识
"""

from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class TextParser:
    def __init__(self, manuals_dir: Path):
        self.manuals_dir = Path(manuals_dir)
        if not self.manuals_dir.exists():
            raise FileNotFoundError(f"说明书目录不存在: {self.manuals_dir}")

    def parse_all(self) -> List[Dict]:
        """遍历目录下所有 txt，返回带章节信息的页面列表"""
        txt_files = sorted(self.manuals_dir.glob("*.txt"))
        if not txt_files:
            raise ValueError(f"{self.manuals_dir} 下没有找到任何 .txt 文件！")

        logger.info(f"发现 {len(txt_files)} 个 txt 说明书文件")

        pages = []
        for idx, txt_path in enumerate(txt_files, start=1):
            # 读取内容（尝试多种编码）
            content = self._read_with_fallback(txt_path)

            # 用文件名（去掉扩展名）作为章节标题候选
            chapter_title = txt_path.stem.replace("_", " ").replace("-", " ")

            pages.append({
                "page_num": idx,               # 用文件序号代替页码
                "text": content,
                "source_file": txt_path.name,
                "chapter_title": chapter_title,
            })
            logger.debug(f"已读取: {txt_path.name} ({len(content)} 字)")

        return pages

    def _read_with_fallback(self, path: Path) -> str:
        """尝试 utf-8 -> gbk -> latin1 编码读取"""
        for enc in ["utf-8", "utf-8-sig", "gbk", "gb2312", "latin1"]:
            try:
                return path.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法解码文件: {path}")