"""
对话管理器：加载/保存、指代消解、产品检测
"""

import json
import re
from pathlib import Path
from typing import Dict, List

from .state import ConversationState, Turn


class ConversationManager:
    def __init__(self, storage_dir: str = "data/conversations"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, ConversationState] = {}
        self.product_keywords = self._load_product_keywords()

    def _load_product_keywords(self) -> List[str]:
        """从 product_mapping.json 加载中文产品关键词"""
        mapping_path = Path("data/raw/product_mapping.json")
        keywords = []
        if mapping_path.exists():
            data = json.loads(mapping_path.read_text(encoding='utf-8'))
            for cn_val in data.get("mapping", {}).values():
                if cn_val and isinstance(cn_val, str):
                    keywords.extend([k.strip() for k in cn_val.split(",") if k.strip()])
        # 也加入 txt 文件名中的产品名
        manuals_dir = Path("data/raw/manuals")
        if manuals_dir.exists():
            for f in manuals_dir.glob("*.txt"):
                prod = f.stem.replace("手册", "").replace("说明书", "")
                if prod:
                    keywords.append(prod)
        return list(set(keywords))

    def _get_path(self, session_id: str) -> Path:
        return self.storage_dir / f"{session_id}.json"

    def load(self, session_id: str) -> ConversationState:
        if session_id in self._cache:
            return self._cache[session_id]
        path = self._get_path(session_id)
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            state = ConversationState(
                session_id=data['session_id'],
                detected_product=data.get('detected_product', ''),
                created_at=data.get('created_at', '')
            )
            state.turns = [Turn(**t) for t in data.get('turns', [])]
            self._cache[session_id] = state
            return state
        return ConversationState(session_id=session_id)

    def save(self, state: ConversationState):
        path = self._get_path(state.session_id)
        data = {
            'session_id': state.session_id,
            'turns': [{
                'role': t.role, 'content': t.content, 'timestamp': t.timestamp,
                'sub_queries': t.sub_queries, 'retrieved_chunks': t.retrieved_chunks,
                'answer_images': t.answer_images
            } for t in state.turns],
            'detected_product': state.detected_product,
            'created_at': state.created_at
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        self._cache[state.session_id] = state

    def detect_product(self, query: str) -> str:
        """从 query 中检测产品名"""
        for kw in sorted(self.product_keywords, key=len, reverse=True):
            if kw in query:
                return kw
        return ""

    def resolve_anaphora(self, query: str, state: ConversationState) -> str:
        """
        指代消解：将'这个/它/那个/上述'等模糊指代替换为已知产品名
        """
        anaphora = ['这个', '它', '那个', '上述', '此', '该', '此产品', '该产品', '这台', '那台']
        if not any(w in query for w in anaphora):
            return query

        detected = state.detected_product
        if not detected:
            # 从历史对话中反向查找产品名
            for turn in reversed(state.turns):
                if turn.role == 'user':
                    p = self.detect_product(turn.content)
                    if p:
                        detected = p
                        break

        if detected:
            for w in anaphora:
                if w in query:
                    resolved = query.replace(w, detected, 1)
                    return resolved
        return query