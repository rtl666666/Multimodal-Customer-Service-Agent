#!/usr/bin/env python3
"""Build Qdrant vector store from data/processed_v2.

By default this builds text vectors first. Image vectors can be added later with:
    python scripts/build_vector_db_v2.py --stage images
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from embedding.image_embedder import CLIPEmbedder
from embedding.text_embedder import BGEEmbedder
from vector_store.milvus_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_vector_db_v2")


def main() -> None:
    args = parse_args()
    processed = PROJECT_ROOT / "data" / "processed_v2"
    chunks_file = processed / "chunks.jsonl"
    images_file = processed / "images_meta.jsonl"
    images_dir = processed / "images"
    vector_dir = PROJECT_ROOT / "data" / "qdrant_storage_v2"

    if not chunks_file.exists() or not images_file.exists():
        raise FileNotFoundError("Run scripts/run_preprocessing_v2.py before building vectors.")

    chunks = read_jsonl(chunks_file)
    images = read_jsonl(images_file)
    logger.info("Loaded %s chunks and %s images", len(chunks), len(images))

    store = VectorStore(db_path=str(vector_dir))
    status: Dict = {
        "started_at": int(time.time()),
        "stage": args.stage,
        "processed_dir": str(processed),
        "vector_dir": str(vector_dir),
    }

    if args.stage in {"text", "all"}:
        status["text"] = build_text_vectors(store, chunks, args.text_batch_size)
        write_status(vector_dir, status)

    if args.stage in {"images", "all"}:
        selected_images = filter_images(images, args.images)
        status["images"] = build_image_vectors(store, selected_images, images_dir, args.image_batch_size)
        write_status(vector_dir, status)

    status["finished_at"] = int(time.time())
    write_status(vector_dir, status)
    logger.info("Built v2 vector DB at %s", vector_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["text", "images", "all"],
        default="text",
        help="Build only text vectors by default; images can be appended later.",
    )
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument(
        "--images",
        type=int,
        default=0,
        help="Maximum number of images to encode for a quick partial image index. 0 means all images.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def batches(items: List[Dict], batch_size: int) -> Iterable[tuple[int, List[Dict]]]:
    batch_size = max(1, batch_size)
    for start in range(0, len(items), batch_size):
        yield start, items[start:start + batch_size]


def build_text_vectors(store: VectorStore, chunks: List[Dict], batch_size: int) -> Dict:
    logger.info("Loading text embedder")
    text_embedder = BGEEmbedder()
    store.setup_text_collection(text_dim=int(text_embedder.dim))

    inserted = 0
    for start, batch in batches(chunks, batch_size):
        logger.info("Encoding text batch %s-%s/%s", start + 1, start + len(batch), len(chunks))
        vectors = text_embedder.encode([chunk["text"] for chunk in batch])
        records = []
        for offset, chunk in enumerate(batch):
            record = dict(chunk)
            record["vector"] = vectors[offset].tolist()
            records.append(record)
        store.insert_text_chunks(records, start_id=start)
        inserted += len(records)

    return {"records": inserted, "dim": int(text_embedder.dim), "complete": inserted == len(chunks)}


def build_image_vectors(
    store: VectorStore,
    images: List[Dict],
    images_dir: Path,
    batch_size: int,
) -> Dict:
    logger.info("Loading image embedder")
    image_embedder = CLIPEmbedder()
    store.setup_image_collection(image_dim=int(image_embedder.dim))

    inserted = 0
    for start, batch in batches(images, batch_size):
        logger.info("Encoding image batch %s-%s/%s", start + 1, start + len(batch), len(images))
        image_paths = [images_dir / img["filename"] for img in batch]
        vectors = image_embedder.encode(image_paths)
        records = []
        for offset, img in enumerate(batch):
            related = img.get("related_chunk_ids", [])
            record = dict(img)
            record["related_chunk_ids"] = ",".join(related) if isinstance(related, list) else str(related)
            record["vector"] = vectors[offset].tolist()
            records.append(record)
        store.insert_images(records, start_id=start)
        inserted += len(records)

    return {"records": inserted, "dim": int(image_embedder.dim), "complete": True}


def filter_images(images: List[Dict], limit: int) -> List[Dict]:
    if limit <= 0:
        return images
    matched = [img for img in images if img.get("related_chunk_ids")]
    unmatched = [img for img in images if not img.get("related_chunk_ids")]
    return (matched + unmatched)[:limit]


def write_status(vector_dir: Path, status: Dict) -> None:
    vector_dir.mkdir(parents=True, exist_ok=True)
    (vector_dir / "build_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
