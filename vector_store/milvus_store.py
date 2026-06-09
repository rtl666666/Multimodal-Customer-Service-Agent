"""Qdrant vector-store wrapper using local disk storage."""

import logging
from pathlib import Path
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, db_path: str = "data/qdrant_storage"):
        self.db_path = str(Path(db_path))
        logger.info("Connecting to local Qdrant storage: %s", self.db_path)
        self.client = QdrantClient(path=self.db_path)
        logger.info("Qdrant connection ready")

    def setup_collections(self, text_dim: int = 1024, image_dim: int = 512) -> None:
        self.setup_text_collection(text_dim)
        self.setup_image_collection(image_dim)

    def setup_text_collection(self, text_dim: int = 1024) -> None:
        self._recreate_collection("text_chunks", text_dim)

    def setup_image_collection(self, image_dim: int = 512) -> None:
        self._recreate_collection("images", image_dim)

    def ensure_image_collection(self, image_dim: int = 512) -> None:
        if not self.client.collection_exists("images"):
            self.client.create_collection(
                collection_name="images",
                vectors_config=VectorParams(size=image_dim, distance=Distance.COSINE),
            )
            logger.info("Created images collection (dim=%s)", image_dim)

    def _recreate_collection(self, name: str, dim: int) -> None:
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
            logger.info("Deleted old %s collection", name)

        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        logger.info("Created %s collection (dim=%s)", name, dim)

    def collection_exists(self, name: str) -> bool:
        try:
            return self.client.collection_exists(name)
        except Exception:
            logger.exception("Failed to check collection existence: %s", name)
            return False

    def close(self) -> None:
        try:
            self.client.close()
        except Exception as exc:
            logger.debug("Ignoring Qdrant close error: %s", exc)

    def insert_text_chunks(self, records: List[Dict[str, Any]], start_id: int = 0) -> None:
        if not records:
            logger.warning("No text records to insert")
            return

        points = []
        for offset, rec in enumerate(records):
            points.append(
                PointStruct(
                    id=start_id + offset,
                    vector=rec["vector"],
                    payload={
                        "chunk_id": rec["chunk_id"],
                        "text": rec["text"],
                        "chapter_title": rec.get("chapter_title", ""),
                        "section_title": rec.get("section_title", ""),
                        "source_file": rec.get("source_file", ""),
                        "chunk_type": rec.get("chunk_type", ""),
                        "manual_group": rec.get("manual_group", ""),
                        "product": rec.get("product", ""),
                    },
                )
            )

        self.client.upsert(collection_name="text_chunks", points=points)
        logger.info("Inserted %s text records", len(points))

    def insert_images(self, records: List[Dict[str, Any]], start_id: int = 0) -> None:
        if not records:
            logger.warning("No image records to insert")
            return

        points = []
        for offset, rec in enumerate(records):
            points.append(
                PointStruct(
                    id=start_id + offset,
                    vector=rec["vector"],
                    payload={
                        "img_id": rec["img_id"],
                        "filename": rec["filename"],
                        "related_chunk_ids": rec.get("related_chunk_ids", ""),
                        "original_name": rec.get("original_name", ""),
                        "product": rec.get("product", ""),
                        "manual_group": rec.get("manual_group", ""),
                    },
                )
            )

        self.client.upsert(collection_name="images", points=points)
        logger.info("Inserted %s image records", len(points))

    def search_text(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        if not self.collection_exists("text_chunks"):
            logger.warning("text_chunks collection does not exist")
            return []

        try:
            response = self.client.query_points(
                collection_name="text_chunks",
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            results = response.points
        except Exception as exc:
            logger.warning("query_points failed, trying legacy search: %s", exc)
            results = self.client.search(
                collection_name="text_chunks",
                query_vector=query_vector,
                limit=top_k,
            )

        return [
            {
                "chunk_id": r.payload.get("chunk_id"),
                "text": r.payload.get("text"),
                "chapter_title": r.payload.get("chapter_title"),
                "section_title": r.payload.get("section_title"),
                "source_file": r.payload.get("source_file"),
                "chunk_type": r.payload.get("chunk_type"),
                "manual_group": r.payload.get("manual_group"),
                "product": r.payload.get("product"),
                "distance": r.score,
            }
            for r in results
        ]

    def search_images(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        if not self.collection_exists("images"):
            logger.warning("images collection does not exist")
            return []

        try:
            response = self.client.query_points(
                collection_name="images",
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            results = response.points
        except Exception as exc:
            logger.warning("query_points failed, trying legacy search: %s", exc)
            results = self.client.search(
                collection_name="images",
                query_vector=query_vector,
                limit=top_k,
            )

        return [
            {
                "img_id": r.payload.get("img_id"),
                "filename": r.payload.get("filename"),
                "original_name": r.payload.get("original_name"),
                "related_chunk_ids": r.payload.get("related_chunk_ids"),
                "manual_group": r.payload.get("manual_group"),
                "product": r.payload.get("product"),
                "distance": r.score,
            }
            for r in results
        ]
