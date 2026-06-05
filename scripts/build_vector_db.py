#!/usr/bin/env python3
"""
Step 2: 多模态向量化建库
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import logging
import sys
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from embedding.text_embedder import BGEEmbedder
from embedding.image_embedder import CLIPEmbedder
from vector_store.milvus_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("Main")


def main():
    logger.info("=" * 60)
    logger.info("Step 2: 多模态向量化（BGE-M3 + CLIP + Milvus）")
    logger.info("=" * 60)

    # 1. 加载预处理好的数据
    chunks_file = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    images_meta_file = PROJECT_ROOT / "data" / "processed" / "images_meta.jsonl"
    processed_images_dir = PROJECT_ROOT / "data" / "processed" / "images"

    if not chunks_file.exists():
        logger.error(f"文本块文件不存在: {chunks_file}")
        logger.error("请先运行 Step 1 预处理")
        sys.exit(1)

    chunks = []
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line in f:
            chunks.append(json.loads(line.strip()))

    images_meta = []
    if images_meta_file.exists():
        with open(images_meta_file, 'r', encoding='utf-8') as f:
            for line in f:
                images_meta.append(json.loads(line.strip()))

    logger.info(f"加载 {len(chunks)} 个文本块, {len(images_meta)} 张图片元数据")

    # 2. 初始化编码器
    text_embedder = BGEEmbedder()
    image_embedder = CLIPEmbedder()

    # 3. 文本向量化
    logger.info("[1/3] 文本向量化 (BGE-M3)...")
    texts = [ch["text"] for ch in chunks]
    text_vectors = text_embedder.encode(texts)
    logger.info(f"文本向量 shape: {text_vectors.shape}")

    # 4. 图片向量化（所有图都编码，包括 Step1 未关联的）
    logger.info("[2/3] 图片向量化 (CLIP)...")
    image_paths = [processed_images_dir / img["filename"] for img in images_meta]
    image_vectors = image_embedder.encode(image_paths)
    logger.info(f"图片向量 shape: {image_vectors.shape}")

    # 5. 存入 Milvus
    logger.info("[3/3] 存入 Milvus Lite 向量库...")
    store = VectorStore(db_path=str(PROJECT_ROOT / "data" / "qdrant_storage"))
    store.setup_collections(text_dim=int(text_embedder.dim), image_dim=int(image_embedder.dim))

    # 组装文本记录
    text_records = []
    for i, ch in enumerate(chunks):
        text_records.append({
            "chunk_id": ch["chunk_id"],
            "text": ch["text"],
            "chapter_title": ch.get("chapter_title", ""),
            "source_file": ch.get("source_file", ""),
            "chunk_type": ch.get("chunk_type", ""),
            "vector": text_vectors[i].tolist()
        })
    store.insert_text_chunks(text_records)

    # 组装图片记录
    image_records = []
    for i, img in enumerate(images_meta):
        related = img.get("related_chunk_ids", [])
        related_str = ",".join(related) if isinstance(related, list) else str(related)

        image_records.append({
            "img_id": img["img_id"],
            "filename": img["filename"],
            "related_chunk_ids": related_str,
            "vector": image_vectors[i].tolist()
        })
    store.insert_images(image_records)

    # 6. 完成
    logger.info("=" * 60)
    logger.info("向量库构建完成！")
    logger.info(f"  - text_chunks 集合: {len(text_records)} 条")
    logger.info(f"  - images 集合:      {len(image_records)} 条")
    logger.info(f"  - 数据库文件:       {PROJECT_ROOT / 'data' / 'milvus.db'}")
    logger.info("=" * 60)
    logger.info("下一步：Step 3 —— 多模态 RAG 检索测试")

    # 简单检索测试
    if chunks:
        test_vec = text_vectors[0].tolist()
        try:
            results = store.search_text(test_vec, top_k=3)
            logger.info("\n--- 检索测试（用第1个文本块查相似文本）---")
            for r in results:
                logger.info(f"  chunk_id: {r.get('chunk_id')}, distance: {r.get('distance', 'N/A')}")
        except Exception as e:
            logger.warning(f"检索测试跳过（不影响建库）: {e}")

if __name__ == "__main__":
    main()