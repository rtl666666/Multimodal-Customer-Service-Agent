"""
文本编码器：BGE-M3（中文语义 + 多语言）
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class BGEEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        logger.info(f"加载文本编码模型: {model_name}")
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        self.dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"模型维度: {self.dim}")

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        编码文本块（passage）。
        normalize_embeddings=True 确保余弦相似度可直接用点积。
        """
        logger.info(f"开始编码 {len(texts)} 条文本...")
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
            batch_size=32
        )
        logger.info("文本编码完成")
        return embeddings