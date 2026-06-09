"""Text embedding wrapper with a deterministic local fallback.

The project originally used BGE-M3. That can work well, but it is heavy on CPU
and depends on model files being available. Competition runs need predictable
startup and build time, so the default is a local n-gram hashing embedder. Set
TEXT_EMBEDDING_MODEL to a SentenceTransformer model name when a cached or
downloadable model is available.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections import Counter
from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logger = logging.getLogger(__name__)

DEFAULT_TEXT_EMBEDDING_MODEL = "local-hash"
LEGACY_TEXT_EMBEDDING_MODEL = "BAAI/bge-m3"


class BGEEmbedder:
    """Backward-compatible embedder name used by the existing codebase."""

    def __init__(self, model_name: str | None = None, fallback_dim: int | None = None):
        self.model_name = model_name or os.getenv("TEXT_EMBEDDING_MODEL", DEFAULT_TEXT_EMBEDDING_MODEL)
        self.batch_size = int(os.getenv("TEXT_EMBEDDING_BATCH_SIZE", "32"))
        self.model = None

        if self.model_name == "local-hash":
            self._use_hash_embedder(fallback_dim)
            return

        try:
            logger.info("Loading text embedding model: %s", self.model_name)
            self.model = SentenceTransformer(self.model_name, trust_remote_code=True)
            self.dim = int(self.model.get_sentence_embedding_dimension())
            logger.info("Text embedding model ready: dim=%s batch_size=%s", self.dim, self.batch_size)
        except Exception as exc:
            logger.warning("Falling back to local hash embeddings because model load failed: %s", exc)
            self._use_hash_embedder(fallback_dim)

    def _use_hash_embedder(self, fallback_dim: int | None) -> None:
        self.model_name = "local-hash"
        self.dim = int(fallback_dim or os.getenv("TEXT_HASH_EMBEDDING_DIM", "768"))
        logger.info("Using local hash text embeddings: dim=%s", self.dim)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is not None:
            logger.info("Encoding %s text item(s)", len(texts))
            return self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > self.batch_size,
                convert_to_numpy=True,
                batch_size=self.batch_size,
            )
        return self._hash_encode(texts)

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            terms = list(tokenize_for_hashing(text))
            if not terms:
                continue
            counts = Counter(terms)
            for term, count in counts.items():
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vectors[row, bucket] += sign * (1.0 + np.log1p(count))
            norm = float(np.linalg.norm(vectors[row]))
            if norm > 0:
                vectors[row] /= norm
        return vectors


def tokenize_for_hashing(text: str) -> Iterable[str]:
    text = (text or "").lower()

    for term in re.findall(r"[a-z0-9][a-z0-9_.-]{1,}", text):
        yield term
        if len(term) >= 5:
            for i in range(len(term) - 2):
                yield f"a3:{term[i:i + 3]}"

    cn = re.sub(r"[^\u4e00-\u9fff]", "", text)
    for n in (1, 2, 3, 4):
        for i in range(max(0, len(cn) - n + 1)):
            yield f"c{n}:{cn[i:i + n]}"
