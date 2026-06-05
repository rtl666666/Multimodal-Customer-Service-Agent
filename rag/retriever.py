"""
多模态混合检索器：文本检索 + 图片检索 + 产品级过滤（防串台）
"""

import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Optional

from embedding.text_embedder import BGEEmbedder
from embedding.image_embedder import CLIPEmbedder
from vector_store.milvus_store import VectorStore

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent


class MultimodalRetriever:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        logger.info("初始化多模态检索器...")

        self.store = VectorStore(str(PROJECT_ROOT / "data" / "qdrant_storage"))
        self.text_embedder = BGEEmbedder()
        self.image_embedder = CLIPEmbedder()

        # 加载元数据
        self.chunks_map: Dict[str, Dict] = {}
        self.images_map: Dict[str, Dict] = {}
        self.product_to_file: Dict[str, str] = {}  # {产品关键词: source_file}
        self._load_metadata()

        logger.info("检索器初始化完成")

    def _load_metadata(self):
        chunks_file = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for line in f:
                ch = json.loads(line.strip())
                self.chunks_map[ch["chunk_id"]] = ch
                # 自动提取产品名 -> 文件名映射
                src = ch["source_file"]
                prod = src.replace("手册.txt", "").replace("说明书.txt", "")
                if prod and prod not in self.product_to_file:
                    self.product_to_file[prod] = src

        images_meta_file = PROJECT_ROOT / "data" / "processed" / "images_meta.jsonl"
        with open(images_meta_file, 'r', encoding='utf-8') as f:
            for line in f:
                img = json.loads(line.strip())
                self.images_map[img["img_id"]] = img

        logger.info(f"加载元数据: {len(self.chunks_map)} chunks, {len(self.images_map)} images, {len(self.product_to_file)} 个产品")

    def _detect_product(self, query: str) -> Optional[str]:
        """
        从 query 检测产品名，返回对应的 source_file。
        支持从 txt 文件名自动提取的产品名（如 吹风机、烤箱、空调）。
        """
        query_lower = query.lower()
        # 按产品名长度降序，防止"吹风机"被"风机"误匹配
        sorted_prods = sorted(self.product_to_file.keys(), key=len, reverse=True)
        for prod in sorted_prods:
            if prod.lower() in query_lower:
                return self.product_to_file[prod]
        return None

    def retrieve(self, query_text: str, query_image_path: Optional[Path] = None) -> Dict:
        logger.info(f"检索: {query_text[:50]}...")

        # 0. 产品过滤
        target_file = self._detect_product(query_text)
        if target_file:
            logger.info(f"  -> 检测到产品过滤: {target_file}")

        # 1. 文本检索
        text_vec = self.text_embedder.encode([query_text])
        text_hits = self.store.search_text(text_vec[0].tolist(), top_k=self.top_k * 3)  # 多召回一些，再过滤

        context_chunks = []
        seen_chunk_ids = set()

        for hit in text_hits:
            cid = hit.get("chunk_id")
            if not cid or cid not in self.chunks_map:
                continue
            ch = self.chunks_map[cid]
            # 如果检测到了产品，只保留该产品文件下的 chunk；否则保留全部
            if target_file and ch.get("source_file") != target_file:
                continue
            if cid not in seen_chunk_ids:
                context_chunks.append(ch)
                seen_chunk_ids.add(cid)

        # 如果过滤后太少，放开限制（兜底）
        if len(context_chunks) < 2 and target_file:
            logger.info(f"  -> 过滤后仅 {len(context_chunks)} 条，放开全量检索")
            for hit in text_hits:
                cid = hit.get("chunk_id")
                if cid and cid not in seen_chunk_ids and cid in self.chunks_map:
                    context_chunks.append(self.chunks_map[cid])
                    seen_chunk_ids.add(cid)

        # 2. 从文本块反向找预关联图片
        context_images = []
        seen_img_ids = set()
        for img_id, img_meta in self.images_map.items():
            related = img_meta.get("related_chunk_ids", "")
            if not related:
                continue
            if isinstance(related, str):
                related = [r.strip() for r in related.split(",") if r.strip()]
            for cid in related:
                if cid in seen_chunk_ids and img_id not in seen_img_ids:
                    # 如果做了产品过滤，图片也优先该产品
                    if target_file:
                        img_file = self.chunks_map.get(cid, {}).get("source_file", "")
                        if img_file == target_file:
                            context_images.append(img_meta)
                            seen_img_ids.add(img_id)
                            break
                    else:
                        context_images.append(img_meta)
                        seen_img_ids.add(img_id)
                        break

        # 3. 用户上传图片，以图搜图
        if query_image_path and query_image_path.exists():
            logger.info(f"用户上传图片: {query_image_path}")
            img_vec = self.image_embedder.encode([query_image_path])
            img_hits = self.store.search_images(img_vec[0].tolist(), top_k=self.top_k)

            for hit in img_hits:
                img_id = hit.get("img_id")
                if not img_id or img_id in seen_img_ids:
                    continue
                img_meta = self.images_map.get(img_id, {})
                context_images.append(img_meta)
                seen_img_ids.add(img_id)
                related = img_meta.get("related_chunk_ids", "")
                if isinstance(related, str):
                    related = [r.strip() for r in related.split(",") if r.strip()]
                for cid in related:
                    if cid in self.chunks_map and cid not in seen_chunk_ids:
                        context_chunks.append(self.chunks_map[cid])
                        seen_chunk_ids.add(cid)

        # 限制数量
        context_images = context_images[:10]

        logger.info(f"检索结果: {len(context_chunks)} chunks, {len(context_images)} images")
        return {
            "chunks": context_chunks,
            "images": context_images,
            "sub_query": query_text
        }