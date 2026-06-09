"""
Multimodal retriever.

It keeps the existing public API but adds:
- automatic v2 processed/vector-store discovery with legacy fallback
- dense vector retrieval plus lightweight local keyword recall
- product-aware filtering
- image retrieval for uploaded images
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

from embedding.image_embedder import CLIPEmbedder
from embedding.text_embedder import BGEEmbedder, LEGACY_TEXT_EMBEDDING_MODEL
from vector_store.milvus_store import VectorStore

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent.parent

PRODUCT_ALIASES = {
    "空调": ["空调", "空调手册.txt"],
    "air conditioner": ["空调", "空调手册.txt"],
    "ac": ["空调", "空调手册.txt"],
    "空气炸锅": ["空气炸锅", "汇总英文手册.txt"],
    "air fryer": ["空气炸锅", "汇总英文手册.txt"],
    "空气净化器": ["空气净化器"],
    "air purifier": ["空气净化器"],
    "吹风机": ["吹风机"],
    "blower": ["吹风机"],
    "烤箱": ["烤箱", "烤箱手册.txt"],
    "烤箱门": ["烤箱", "烤箱手册.txt"],
    "接油盘": ["烤箱", "烤箱手册.txt"],
    "烤架": ["烤箱", "烤箱手册.txt"],
    "催化侧面板": ["烤箱", "烤箱手册.txt"],
    "滑动搁架": ["烤箱", "烤箱手册.txt"],
    "oven door": ["烤箱", "烤箱手册.txt"],
    "remove oven door": ["烤箱", "烤箱手册.txt"],
    "oven rack": ["烤箱", "烤箱手册.txt"],
    "drip tray": ["烤箱", "烤箱手册.txt"],
    "baking tray": ["烤箱", "烤箱手册.txt"],
    "catalytic side panel": ["烤箱", "烤箱手册.txt"],
    "catalytic liner": ["烤箱", "烤箱手册.txt"],
    "grease filter": ["烤箱", "烤箱手册.txt"],
    "sliding shelf": ["烤箱", "烤箱手册.txt"],
    "top heating element": ["烤箱", "烤箱手册.txt"],
    "即时相机": ["相机", "相机手册.txt"],
    "混合即时相机": ["相机", "相机手册.txt"],
    "相纸盒": ["相机", "相机手册.txt"],
    "胶片盒": ["相机", "相机手册.txt"],
    "instant camera": ["相机", "相机手册.txt"],
    "hybrid instant camera": ["相机", "相机手册.txt"],
    "camera": ["Camera", "汇总英文手册.txt"],
    "洗碗机": ["洗碗机"],
    "dishwasher": ["洗碗机"],
    "dish washer": ["洗碗机"],
    "电钻": ["电钻", "电钻手册.txt"],
    "充电器": ["电钻", "电钻手册.txt"],
    "drill": ["电钻", "电钻手册.txt"],
    "charger": ["电钻", "电钻手册.txt"],
    "健身单车": ["健身单车"],
    "exercise bike": ["健身单车"],
    "健身追踪器": ["健身追踪器"],
    "fitness tracker": ["健身追踪器"],
    "冰箱": ["冰箱"],
    "fridge": ["冰箱"],
    "refrigerator": ["冰箱"],
    "发电机": ["发电机"],
    "generator": ["发电机"],
    "功能键盘": ["功能键盘"],
    "keyboard": ["功能键盘"],
    "水泵": ["水泵"],
    "pump": ["水泵"],
    "VR头显": ["VR头显"],
    "vr": ["VR头显"],
    "vr headset": ["VR头显"],
    "蓝牙激光鼠标": ["蓝牙激光鼠标"],
    "蓝牙鼠标": ["蓝牙激光鼠标"],
    "bluetooth mouse": ["蓝牙激光鼠标"],
    "laser mouse": ["蓝牙激光鼠标"],
    "mouse": ["蓝牙激光鼠标"],
    "蒸汽清洁机": ["蒸汽清洁机"],
    "steam cleaner": ["蒸汽清洁机"],
}

QUERY_EXPANSIONS = {
    "indicator light": ["指示灯"],
    "indicator": ["指示灯"],
    "light": ["指示灯", "灯"],
    "flash": ["闪烁"],
    "flashing": ["闪烁"],
    "blink": ["闪烁"],
    "blinking": ["闪烁"],
    "self diagnosis": ["自诊断", "故障排除"],
    "diagnosis": ["自诊断", "故障排除"],
    "troubleshoot": ["故障排除", "故障"],
    "troubleshooting": ["故障排除", "故障"],
    "error": ["错误", "故障"],
    "fault": ["故障"],
    "pair": ["配对"],
    "pairing": ["配对"],
    "connect": ["连接"],
    "connection": ["连接"],
    "green": ["绿色"],
    "yellow": ["黄色"],
    "red": ["红色"],
    "charging": ["充电"],
    "charge": ["充电"],
    "charger": ["充电器"],
    "battery": ["电池", "电池组"],
    "hot cold delay": ["过热", "过冷", "延迟"],
    "delay": ["延迟"],
    "manual": ["手册", "说明书"],
    "install": ["安装"],
    "installation": ["安装"],
    "setting": ["设置"],
    "settings": ["设置"],
    "clean": ["清洁"],
    "cleaning": ["清洁"],
}


class MultimodalRetriever:
    def __init__(self, top_k: int = 5, data_version: str = "auto"):
        self.top_k = top_k
        self.data_version = data_version
        self.processed_dir = self._select_processed_dir(data_version)
        self.vector_dir = self._select_vector_dir(data_version)

        logger.info("Initializing retriever: processed=%s vectors=%s", self.processed_dir, self.vector_dir)
        self.store = VectorStore(str(self.vector_dir))
        self.text_embedder = BGEEmbedder(model_name=self._text_model_name())
        self.image_embedder: Optional[CLIPEmbedder] = None

        self.chunks_map: Dict[str, Dict] = {}
        self.images_map: Dict[str, Dict] = {}
        self.product_to_file: Dict[str, str] = {}
        self.product_aliases: Dict[str, str] = {}
        self.has_image_index = self.store.collection_exists("images")
        self._load_metadata()
        self._build_keyword_index()
        logger.info("Retriever ready: %s chunks, %s images", len(self.chunks_map), len(self.images_map))

    def close(self) -> None:
        self.store.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _text_model_name(self) -> Optional[str]:
        if self.vector_dir.name == "qdrant_storage":
            return LEGACY_TEXT_EMBEDDING_MODEL
        return None

    def _select_processed_dir(self, data_version: str) -> Path:
        legacy = PROJECT_ROOT / "data" / "processed"
        v2 = PROJECT_ROOT / "data" / "processed_v2"
        v2_vectors = PROJECT_ROOT / "data" / "qdrant_storage_v2"
        if data_version == "v2":
            return v2
        if data_version == "legacy":
            return legacy
        return v2 if (v2 / "chunks.jsonl").exists() and v2_vectors.exists() else legacy

    def _select_vector_dir(self, data_version: str) -> Path:
        legacy = PROJECT_ROOT / "data" / "qdrant_storage"
        v2 = PROJECT_ROOT / "data" / "qdrant_storage_v2"
        v2_processed = PROJECT_ROOT / "data" / "processed_v2" / "chunks.jsonl"
        if data_version == "v2":
            return v2
        if data_version == "legacy":
            return legacy
        return v2 if v2.exists() and v2_processed.exists() else legacy

    def _load_metadata(self) -> None:
        chunks_file = self.processed_dir / "chunks.jsonl"
        images_meta_file = self.processed_dir / "images_meta.jsonl"

        with open(chunks_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ch = json.loads(line)
                self.chunks_map[ch["chunk_id"]] = ch
                for term in self._chunk_product_terms(ch):
                    self.product_aliases[term.lower()] = term
                    self.product_to_file.setdefault(term, ch.get("source_file", ""))
                for term in self._model_terms_from_chunk(ch):
                    self.product_aliases[term.lower()] = term
                    self.product_to_file.setdefault(term, ch.get("source_file", ""))

        if images_meta_file.exists():
            with open(images_meta_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    img = json.loads(line)
                    self.images_map[img["img_id"]] = img

    def _chunk_product_terms(self, ch: Dict) -> List[str]:
        terms: List[str] = []
        src = ch.get("source_file", "")
        if src.endswith(".txt"):
            terms.append(src[:-4].replace("手册", "").replace("说明书", ""))
        for key in ("product", "manual_group", "product_alias"):
            val = ch.get(key)
            if isinstance(val, str):
                terms.append(val)
        return [t for t in terms if t]

    def _model_terms_from_chunk(self, ch: Dict) -> List[str]:
        text = " ".join([
            ch.get("text", ""),
            ch.get("chapter_title", ""),
            ch.get("section_title", ""),
        ])
        terms = re.findall(r"\b(?=[A-Z0-9-]{5,}\b)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9-]*\b", text)
        ignored_prefixes = ("MANUAL",)
        return [
            term
            for term in terms
            if not term.startswith(ignored_prefixes) and not re.fullmatch(r"\d+[A-Z]{1,2}", term)
        ]

    def _detect_product_file(self, query: str) -> Optional[str]:
        q = query.lower()
        for alias, targets in PRODUCT_ALIASES.items():
            if self._alias_in_query(alias, q):
                for target in targets:
                    if target.endswith(".txt") and any(ch.get("source_file") == target for ch in self.chunks_map.values()):
                        return target
                for target in targets:
                    if target.endswith(".txt"):
                        continue
                    for ch in self.chunks_map.values():
                        if target in str(ch.get("product", "")) or target in str(ch.get("manual_group", "")):
                            return ch.get("source_file")
        for product in sorted(self.product_to_file.keys(), key=len, reverse=True):
            if product and product.lower() in q:
                return self.product_to_file[product]
        return None

    def _detect_product_name(self, query: str) -> Optional[str]:
        q = query.lower()
        for alias, targets in PRODUCT_ALIASES.items():
            if self._alias_in_query(alias, q):
                return targets[0]
        for alias in sorted(self.product_aliases.keys(), key=len, reverse=True):
            if alias and alias in q:
                return self.product_aliases[alias]
        return None

    def _alias_in_query(self, alias: str, q_lower: str) -> bool:
        if re.fullmatch(r"[a-z0-9 ]+", alias):
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            return re.search(pattern, q_lower) is not None
        return alias.lower() in q_lower

    def _build_keyword_index(self) -> None:
        self._chunk_terms: Dict[str, List[str]] = {}
        self._doc_freq: Dict[str, int] = {}
        total_len = 0
        for cid, ch in self.chunks_map.items():
            terms = self._tokenize(
                " ".join([
                    ch.get("text", ""),
                    ch.get("chapter_title", ""),
                    ch.get("section_title", ""),
                    ch.get("product", ""),
                    ch.get("manual_group", ""),
                ])
            )
            self._chunk_terms[cid] = terms
            total_len += len(terms)
            for term in set(terms):
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
        self._avg_len = max(1.0, total_len / max(1, len(self._chunk_terms)))

    def _tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        ascii_terms = re.findall(r"[a-z0-9][a-z0-9_.-]{1,}", text)
        cn = re.sub(r"[^\u4e00-\u9fff]", "", text)
        cn_terms = [cn[i:i + 2] for i in range(max(0, len(cn) - 1))]
        cn_terms.extend(cn[i:i + 3] for i in range(max(0, len(cn) - 2)))
        return ascii_terms + cn_terms

    def _keyword_search(self, query: str, target_file: Optional[str], top_k: int) -> List[Dict]:
        q_terms = set(self._tokenize(query))
        if not q_terms:
            return []

        n_docs = max(1, len(self.chunks_map))
        scored = []
        for cid, terms in self._chunk_terms.items():
            ch = self.chunks_map.get(cid, {})
            if target_file and ch.get("source_file") != target_file:
                continue

            tf: Dict[str, int] = {}
            for term in terms:
                if term in q_terms:
                    tf[term] = tf.get(term, 0) + 1
            if not tf:
                continue

            score = 0.0
            dl = max(1, len(terms))
            for term, freq in tf.items():
                df = self._doc_freq.get(term, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + 1.5 * (1 - 0.75 + 0.75 * dl / self._avg_len)
                score += idf * (freq * 2.5 / denom)

            item = dict(ch)
            item["_keyword_score"] = score
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ch for _, ch in scored[:top_k]]

    def retrieve(self, query_text: str, query_image_path: Optional[Path] = None) -> Dict:
        logger.info("Retrieve: %s", query_text[:80])
        target_file = self._detect_product_file(query_text)
        product_name = self._detect_product_name(query_text)
        expanded_query = self._expand_query(query_text)
        if target_file:
            logger.info("Product filter: %s", target_file)

        text_vec = self.text_embedder.encode([expanded_query])
        dense_hits = self.store.search_text(text_vec[0].tolist(), top_k=self.top_k * 4)
        keyword_hits = self._keyword_search(expanded_query, target_file, top_k=self.top_k * 5)

        context_chunks = self._merge_chunks(dense_hits, keyword_hits, target_file, expanded_query)
        if len(context_chunks) < 2 and target_file:
            fallback_chunks = self._merge_chunks(dense_hits, keyword_hits, None, expanded_query)
            seen = {ch.get("chunk_id") for ch in context_chunks}
            for ch in fallback_chunks:
                if ch.get("chunk_id") not in seen:
                    context_chunks.append(ch)
                    seen.add(ch.get("chunk_id"))

        context_chunks = context_chunks[: self.top_k * 3]
        seen_chunk_ids = {ch.get("chunk_id") for ch in context_chunks if ch.get("chunk_id")}

        context_images = self._images_for_chunks(seen_chunk_ids, target_file, product_name)

        if query_image_path and query_image_path.exists() and self.has_image_index:
            image_chunks, image_results = self._retrieve_by_image(query_image_path, seen_chunk_ids)
            context_images.extend(image_results)
            for ch in image_chunks:
                if ch.get("chunk_id") not in seen_chunk_ids:
                    context_chunks.append(ch)
                    seen_chunk_ids.add(ch.get("chunk_id"))
        elif query_image_path and query_image_path.exists() and not self.has_image_index:
            logger.info("Image index is unavailable; skipping image-vector retrieval")

        context_images = self._dedupe_images(context_images)[:10]
        logger.info("Retrieved %s chunks, %s images", len(context_chunks), len(context_images))
        return {
            "chunks": context_chunks,
            "images": context_images,
            "sub_query": query_text,
        }

    def _expand_query(self, query_text: str) -> str:
        q_lower = (query_text or "").lower()
        additions: List[str] = []
        for alias, targets in PRODUCT_ALIASES.items():
            if self._alias_in_query(alias, q_lower):
                additions.extend(targets)
        for term, expanded_terms in QUERY_EXPANSIONS.items():
            if term in q_lower:
                additions.extend(expanded_terms)
        if not additions:
            return query_text
        return f"{query_text} {' '.join(dict.fromkeys(additions))}"

    def _merge_chunks(
        self,
        dense_hits: List[Dict],
        keyword_hits: List[Dict],
        target_file: Optional[str],
        query_text: str,
    ) -> List[Dict]:
        candidates: Dict[str, Dict] = {}

        for rank, hit in enumerate(dense_hits):
            cid = hit.get("chunk_id")
            if not cid or cid not in self.chunks_map:
                continue
            ch = self.chunks_map[cid]
            if target_file and ch.get("source_file") != target_file:
                continue
            item = candidates.setdefault(cid, dict(ch))
            item["_dense_rank"] = rank
            item["_dense_score"] = float(hit.get("distance") or 0.0)

        for rank, hit in enumerate(keyword_hits):
            ch = self.chunks_map.get(hit.get("chunk_id"), hit)
            cid = ch.get("chunk_id")
            if not cid:
                continue
            if target_file and ch.get("source_file") != target_file:
                continue
            item = candidates.setdefault(cid, dict(ch))
            item["_keyword_rank"] = rank
            item["_keyword_score"] = max(
                float(item.get("_keyword_score") or 0.0),
                float(hit.get("_keyword_score") or 0.0),
            )

        important_terms = self._important_query_terms(query_text)

        def score(item: Dict) -> float:
            text = " ".join([
                item.get("text", ""),
                item.get("chapter_title", ""),
                item.get("section_title", ""),
                item.get("product", ""),
                item.get("manual_group", ""),
            ]).lower()
            exact_hits = sum(1 for term in important_terms if term in text)
            dense_rank = item.get("_dense_rank")
            keyword_rank = item.get("_keyword_rank")
            dense_bonus = 1.0 / (1 + dense_rank) if isinstance(dense_rank, int) else 0.0
            keyword_bonus = 1.5 / (1 + keyword_rank) if isinstance(keyword_rank, int) else 0.0
            file_bonus = 3.0 if target_file and item.get("source_file") == target_file else 0.0
            return (
                float(item.get("_keyword_score") or 0.0) * 2.2
                + float(item.get("_dense_score") or 0.0)
                + dense_bonus
                + keyword_bonus
                + exact_hits * 4.0
                + file_bonus
            )

        ranked = sorted(candidates.values(), key=score, reverse=True)
        return [
            {k: v for k, v in item.items() if not k.startswith("_")}
            for item in ranked
        ]

    def _important_query_terms(self, query_text: str) -> List[str]:
        terms = []
        for term in re.findall(r"[a-z0-9][a-z0-9_.-]{2,}", (query_text or "").lower()):
            if len(term) >= 4 or re.search(r"[a-z]", term) and re.search(r"\d", term):
                terms.append(term)
        cn = re.sub(r"[^\u4e00-\u9fff]", "", query_text or "")
        terms.extend(cn[i:i + 3] for i in range(max(0, len(cn) - 2)))
        return list(dict.fromkeys(t for t in terms if t))

    def _images_for_chunks(
        self,
        seen_chunk_ids: set,
        target_file: Optional[str],
        product_name: Optional[str],
    ) -> List[Dict]:
        context_images = []
        for img in self.images_map.values():
            related = self._related_ids(img)
            if not related or not any(cid in seen_chunk_ids for cid in related):
                continue

            img_product = str(img.get("product") or img.get("manual_group") or "")
            if product_name and img_product and product_name.lower() not in img_product.lower():
                continue

            if target_file:
                ok = False
                for cid in related:
                    ch = self.chunks_map.get(cid, {})
                    if ch.get("source_file") == target_file:
                        ok = True
                        break
                if not ok:
                    continue

            context_images.append(img)
        return context_images

    def _retrieve_by_image(self, query_image_path: Path, seen_chunk_ids: set) -> tuple[List[Dict], List[Dict]]:
        if self.image_embedder is None:
            self.image_embedder = CLIPEmbedder()
        img_vec = self.image_embedder.encode([query_image_path])
        img_hits = self.store.search_images(img_vec[0].tolist(), top_k=self.top_k)
        chunks: List[Dict] = []
        images: List[Dict] = []

        for hit in img_hits:
            img_id = hit.get("img_id")
            if not img_id:
                continue
            img_meta = self.images_map.get(img_id, {})
            if not img_meta:
                continue
            images.append(img_meta)
            for cid in self._related_ids(img_meta):
                if cid in self.chunks_map and cid not in seen_chunk_ids:
                    chunks.append(self.chunks_map[cid])
        return chunks, images

    def _related_ids(self, img: Dict) -> List[str]:
        related = img.get("related_chunk_ids", [])
        if isinstance(related, str):
            related = [r.strip() for r in related.split(",") if r.strip()]
        return related if isinstance(related, list) else []

    def _dedupe_images(self, images: List[Dict]) -> List[Dict]:
        result = []
        seen = set()
        for img in images:
            key = img.get("img_id") or img.get("filename")
            if key and key not in seen:
                result.append(img)
                seen.add(key)
        return result
