"""
对话状态定义
"""

from dataclasses import dataclass, field
from typing import List
from datetime import datetime


@dataclass
class Turn:
    role: str          # "user" 或 "assistant"
    content: str       # 对话内容
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    sub_queries: List[str] = field(default_factory=list)      # 该轮拆分的问题
    retrieved_chunks: List[str] = field(default_factory=list) # 召回的chunk_id
    answer_images: List[str] = field(default_factory=list)    # 回答中引用的图片


@dataclass
class ConversationState:
    session_id: str
    turns: List[Turn] = field(default_factory=list)
    detected_product: str = ""   # 当前会话锁定的产品名（如"空调"）
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def add_turn(self, turn: Turn):
        self.turns.append(turn)

    def get_history_text(self, max_turns: int = 2) -> str:
        """获取最近 N 轮对话文本，用于注入 Prompt"""
        recent = self.turns[-max_turns * 2:] if len(self.turns) > max_turns * 2 else self.turns
        lines = []
        for t in recent:
            prefix = "用户" if t.role == "user" else "助手"
            lines.append(f"{prefix}: {t.content[:120]}")
        return "\n".join(lines)