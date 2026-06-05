"""
Qdrant 向量库封装（本地磁盘模式，Windows 友好）
"""

import logging
from pathlib import Path
from typing import List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, db_path: str = "data/qdrant_storage"):
        self.db_path = str(Path(db_path))
        logger.info(f"连接 Qdrant 本地存储: {self.db_path}")
        self.client = QdrantClient(path=self.db_path)
        logger.info("Qdrant 连接成功")

    def setup_collections(self, text_dim: int = 1024, image_dim: int = 512):
        """
        创建/重建文本和图片两个集合。
        """
        # 文本集合
        if self.client.collection_exists("text_chunks"):
            self.client.delete_collection("text_chunks")
            logger.info("已删除旧 text_chunks 集合")

        self.client.create_collection(
            collection_name="text_chunks",
            vectors_config=VectorParams(size=text_dim, distance=Distance.COSINE)
        )
        logger.info(f"创建 text_chunks 集合 (dim={text_dim})")

        # 图片集合
        if self.client.collection_exists("images"):
            self.client.delete_collection("images")
            logger.info("已删除旧 images 集合")

        self.client.create_collection(
            collection_name="images",
            vectors_config=VectorParams(size=image_dim, distance=Distance.COSINE)
        )
        logger.info(f"创建 images 集合 (dim={image_dim})")

    def insert_text_chunks(self, records: List[Dict[str, Any]]):
        """插入文本块记录"""
        if not records:
            logger.warning("无文本记录可插入")
            return

        points = []
        for i, rec in enumerate(records):
            points.append(PointStruct(
                id=i,
                vector=rec["vector"],
                payload={
                    "chunk_id": rec["chunk_id"],
                    "text": rec["text"],
                    "chapter_title": rec.get("chapter_title", ""),
                    "source_file": rec.get("source_file", ""),
                    "chunk_type": rec.get("chunk_type", "")
                }
            ))

        self.client.upsert(collection_name="text_chunks", points=points)
        logger.info(f"插入 {len(points)} 条文本记录")

    def insert_images(self, records: List[Dict[str, Any]]):
        """插入图片记录"""
        if not records:
            logger.warning("无图片记录可插入")
            return

        points = []
        for i, rec in enumerate(records):
            points.append(PointStruct(
                id=i,
                vector=rec["vector"],
                payload={
                    "img_id": rec["img_id"],
                    "filename": rec["filename"],
                    "related_chunk_ids": rec.get("related_chunk_ids", "")
                }
            ))

        self.client.upsert(collection_name="images", points=points)
        logger.info(f"插入 {len(points)} 条图片记录")

    def search_text(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        """文本向量检索文本块"""
        try:
            # 新版 Qdrant 用 query_points
            response = self.client.query_points(
                collection_name="text_chunks",
                query=query_vector,
                limit=top_k,
                with_payload=True
            )
            results = response.points
        except Exception as e:
            logger.warning(f"query_points 失败，尝试 search: {e}")
            results = self.client.search(
                collection_name="text_chunks",
                query_vector=query_vector,
                limit=top_k
            )

        return [
            {
                "chunk_id": r.payload.get("chunk_id"),
                "text": r.payload.get("text"),
                "chapter_title": r.payload.get("chapter_title"),
                "source_file": r.payload.get("source_file"),
                "chunk_type": r.payload.get("chunk_type"),
                "distance": r.score
            }
            for r in results
        ]

    def search_images(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        """用 CLIP 向量检索图片"""
        try:
            response = self.client.query_points(
                collection_name="images",
                query=query_vector,
                limit=top_k,
                with_payload=True
            )
            results = response.points
        except Exception as e:
            logger.warning(f"query_points 失败，尝试 search: {e}")
            results = self.client.search(
                collection_name="images",
                query_vector=query_vector,
                limit=top_k
            )

        return [
            {
                "img_id": r.payload.get("img_id"),
                "filename": r.payload.get("filename"),
                "related_chunk_ids": r.payload.get("related_chunk_ids"),
                "distance": r.score
            }
            for r in results
        ]