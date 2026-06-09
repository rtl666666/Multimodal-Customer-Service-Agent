#!/usr/bin/env python3
"""
Build processed_v2 knowledge files without touching the legacy processed data.

Input manual txt files are usually JSON records:
    [manual_text_with_<PIC>, [image_id_1, image_id_2, ...]]

Some aggregate files contain multiple JSON records concatenated. This script
uses a streaming JSON decoder to handle both cases.
"""

import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("preprocess_v2")


@dataclass
class ManualRecord:
    source_file: str
    manual_group: str
    product: str
    text: str
    image_ids: List[str]


PRODUCT_NAME_BY_PREFIX = {
    "air_conditioner": "空调",
    "air_fryer": "空气炸锅",
    "blower": "吹风机",
    "boat": "摩托艇",
    "camera": "相机",
    "dish_washer": "洗碗机",
    "drill0": "电钻",
    "exercise_bikes": "健身单车",
    "fitness_trackers": "健身追踪器",
    "fridge": "冰箱",
    "function_keyboard": "功能键盘",
    "generator": "发电机",
    "jetski": "摩托艇",
    "oven": "烤箱",
    "pump": "水泵",
    "rideon_motorcycle": "儿童电动摩托车",
    "thermostat": "可编程温控器",
    "vr": "VR头显",
    "manual01": "空调",
    "manual02": "人体工学椅",
    "manual03": "空气净化器",
    "manual08": "烤箱",
    "manual10": "相机",
    "manual11": "电钻",
    "manual14": "健身单车",
    "manual16": "健身追踪器",
    "manual17": "冰箱",
    "manual18": "发电机",
    "manual21": "功能键盘",
    "manual27": "蓝牙激光鼠标",
    "manual31": "水泵",
    "manual38": "VR头显",
}


def main() -> None:
    raw_manuals = PROJECT_ROOT / "data" / "raw" / "manuals"
    raw_images = PROJECT_ROOT / "data" / "raw" / "images"
    out_dir = PROJECT_ROOT / "data" / "processed_v2"
    out_images = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_images.mkdir(parents=True, exist_ok=True)

    records = list(load_manual_records(raw_manuals))
    chunks, image_links = build_chunks(records)
    images_meta = build_images_meta(raw_images, out_images, image_links)

    write_jsonl(out_dir / "chunks.jsonl", chunks)
    write_jsonl(out_dir / "images_meta.jsonl", images_meta)
    write_summary(out_dir / "summary.json", chunks, images_meta, records)

    logger.info("processed_v2 built: %s records, %s chunks, %s images", len(records), len(chunks), len(images_meta))


def load_manual_records(manuals_dir: Path) -> Iterable[ManualRecord]:
    for path in sorted(manuals_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        parsed_records = parse_concatenated_json(raw)
        if not parsed_records:
            parsed_records = [(raw, [])]

        for idx, record in enumerate(parsed_records):
            text, image_ids = normalize_manual_record(record)
            if not text.strip():
                continue
            manual_group = path.stem if len(parsed_records) == 1 else f"{path.stem}_{idx:03d}"
            product = infer_product(path.stem, image_ids, text)
            yield ManualRecord(
                source_file=path.name,
                manual_group=manual_group,
                product=product,
                text=text,
                image_ids=image_ids,
            )


def parse_concatenated_json(raw: str) -> List:
    decoder = json.JSONDecoder()
    idx = 0
    values = []
    length = len(raw)
    while idx < length:
        while idx < length and raw[idx].isspace():
            idx += 1
        if idx >= length:
            break
        try:
            value, end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            if not values:
                return []
            logger.warning("Stopped JSON stream parsing at char %s", idx)
            break
        values.append(value)
        idx = end
    return values


def normalize_manual_record(record) -> Tuple[str, List[str]]:
    if isinstance(record, list) and len(record) >= 2 and isinstance(record[0], str):
        text = record[0]
        image_ids = record[1] if isinstance(record[1], list) else []
        return text, [str(x) for x in image_ids]
    if isinstance(record, str):
        return record, []
    return json.dumps(record, ensure_ascii=False), []


def infer_product(stem: str, image_ids: List[str], text: str) -> str:
    candidates = []
    candidates.extend(image_ids[:5])
    candidates.append(stem)
    for value in candidates:
        prefix = image_prefix(value)
        if prefix in PRODUCT_NAME_BY_PREFIX:
            return PRODUCT_NAME_BY_PREFIX[prefix]
    clean_stem = stem.replace("手册", "").replace("说明书", "")
    if clean_stem != "汇总英文":
        return clean_stem
    heading = first_heading(text)
    return heading[:40] if heading else clean_stem


def image_prefix(image_id: str) -> str:
    stem = Path(str(image_id)).stem.lower()
    stem = re.sub(r"_\d+$", "", stem)
    return stem


def build_chunks(records: List[ManualRecord]) -> Tuple[List[Dict], Dict[str, List[str]]]:
    chunks: List[Dict] = []
    image_links: Dict[str, List[str]] = {}
    for rec_index, record in enumerate(records):
        segments = split_text_with_pics(record.text, record.image_ids)
        section_title = first_heading(record.text) or record.product
        buffer = ""
        buffer_images: List[str] = []
        local_idx = 0

        for text_part, pic_ids in segments:
            part = normalize_text(text_part)
            if not part and pic_ids:
                buffer_images.extend(pic_ids)
                continue
            if not part:
                continue

            if len(buffer) + len(part) > target_chunk_size(part) and buffer:
                chunk = create_chunk(record, rec_index, local_idx, buffer, buffer_images, section_title)
                chunks.append(chunk)
                for img_id in buffer_images:
                    image_links.setdefault(img_id, []).append(chunk["chunk_id"])
                local_idx += 1
                buffer = ""
                buffer_images = []

            if len(part) > 1400:
                for sub in rough_split(part, max_chars=800):
                    chunk = create_chunk(record, rec_index, local_idx, sub, buffer_images, section_title)
                    chunks.append(chunk)
                    for img_id in buffer_images:
                        image_links.setdefault(img_id, []).append(chunk["chunk_id"])
                    local_idx += 1
                    buffer_images = []
                buffer = ""
            else:
                buffer = (buffer + "\n" + part).strip() if buffer else part
                buffer_images.extend(pic_ids)

        if buffer:
            chunk = create_chunk(record, rec_index, local_idx, buffer, buffer_images, section_title)
            chunks.append(chunk)
            for img_id in buffer_images:
                image_links.setdefault(img_id, []).append(chunk["chunk_id"])

    # Attach neighbor context for image chunks that only got a tiny caption.
    attach_neighbor_image_links(chunks, image_links)
    return chunks, image_links


def split_text_with_pics(text: str, image_ids: List[str]) -> List[Tuple[str, List[str]]]:
    parts = text.split("<PIC>")
    result: List[Tuple[str, List[str]]] = []
    for idx, part in enumerate(parts):
        pic = [image_ids[idx - 1]] if idx > 0 and idx - 1 < len(image_ids) else []
        result.append((part, pic))
    return result


def create_chunk(
    record: ManualRecord,
    rec_index: int,
    local_idx: int,
    text: str,
    pic_ids: List[str],
    section_title: str,
) -> Dict:
    chunk_id = f"{safe_id(record.manual_group)}_{rec_index:03d}_{local_idx:04d}"
    return {
        "chunk_id": chunk_id,
        "text": text,
        "chapter_title": record.product,
        "section_title": nearest_heading(text) or section_title,
        "source_file": record.source_file,
        "manual_group": record.manual_group,
        "product": record.product,
        "start_page": local_idx + 1,
        "end_page": local_idx + 1,
        "char_count": len(text),
        "chunk_type": infer_chunk_type(text),
        "pic_ids": list(dict.fromkeys(pic_ids)),
    }


def attach_neighbor_image_links(chunks: List[Dict], image_links: Dict[str, List[str]]) -> None:
    by_group: Dict[str, List[Dict]] = {}
    for chunk in chunks:
        by_group.setdefault(chunk["manual_group"], []).append(chunk)
    for group_chunks in by_group.values():
        for idx, chunk in enumerate(group_chunks):
            for img_id in chunk.get("pic_ids", []):
                if idx > 0:
                    image_links.setdefault(img_id, []).append(group_chunks[idx - 1]["chunk_id"])
                if idx + 1 < len(group_chunks):
                    image_links.setdefault(img_id, []).append(group_chunks[idx + 1]["chunk_id"])


def build_images_meta(raw_images: Path, out_images: Path, image_links: Dict[str, List[str]]) -> List[Dict]:
    image_files = [
        p for p in sorted(raw_images.glob("*"))
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
    ]
    meta = []
    for idx, path in enumerate(image_files, start=1):
        img_id = path.stem
        dst_name = path.name
        dst = out_images / dst_name
        if not dst.exists() or dst.stat().st_size != path.stat().st_size:
            shutil.copy2(path, dst)
        related = list(dict.fromkeys(image_links.get(img_id, [])))[:5]
        prefix = image_prefix(img_id)
        product = PRODUCT_NAME_BY_PREFIX.get(prefix, prefix)
        meta.append({
            "img_id": img_id,
            "filename": dst_name,
            "original_name": path.name,
            "processed_path": str(dst),
            "product": product,
            "manual_group": prefix,
            "related_chunk_ids": related,
            "match_debug": "pic_order" if related else "unmatched",
        })
    return meta


def normalize_text(text: str) -> str:
    text = text.replace("\\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def target_chunk_size(text: str) -> int:
    return 950 if mostly_ascii(text) else 650


def rough_split(text: str, max_chars: int) -> List[str]:
    separators = r"(?<=[。！？；.!?;])\s+|\n(?=# )|\n"
    pieces = [p.strip() for p in re.split(separators, text) if p.strip()]
    result = []
    buf = ""
    for piece in pieces:
        if len(piece) > max_chars * 1.4:
            if buf:
                result.append(buf.strip())
                buf = ""
            result.extend(hard_split(piece, max_chars))
            continue
        if len(buf) + len(piece) > max_chars and buf:
            result.append(buf.strip())
            buf = piece
        else:
            buf = (buf + "\n" + piece).strip() if buf else piece
    if buf:
        result.append(buf.strip())
    return result or [text[:max_chars]]


def hard_split(text: str, max_chars: int) -> List[str]:
    return [text[i:i + max_chars].strip() for i in range(0, len(text), max_chars) if text[i:i + max_chars].strip()]


def mostly_ascii(text: str) -> bool:
    if not text:
        return False
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    return ascii_count / max(1, len(text)) > 0.7


def first_heading(text: str) -> str:
    match = re.search(r"#\s*([^\n#]{2,120})", text)
    return match.group(1).strip() if match else ""


def nearest_heading(text: str) -> str:
    headings = re.findall(r"#\s*([^\n#]{2,100})", text)
    return headings[-1].strip() if headings else ""


def infer_chunk_type(text: str) -> str:
    lower = text.lower()
    if any(k in text for k in ["故障", "无法", "异常", "错误", "排查"]) or any(k in lower for k in ["troubleshoot", "error", "problem"]):
        return "故障排除"
    if any(k in text for k in ["步骤", "操作", "点击", "打开", "连接", "安装", "设置"]) or any(k in lower for k in ["step", "install", "connect", "setup", "enable"]):
        return "操作步骤"
    if any(k in text for k in ["警告", "危险", "注意", "小心", "禁止"]) or any(k in lower for k in ["warning", "caution", "danger"]):
        return "注意事项"
    if any(k in text for k in ["参数", "规格", "尺寸", "重量", "支持", "兼容"]) or any(k in lower for k in ["specification", "size", "compatible"]):
        return "参数说明"
    return "一般说明"


def safe_id(value: str) -> str:
    value = re.sub(r"[^\w\u4e00-\u9fff]+", "_", value)
    return value.strip("_")[:80] or "manual"


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary(path: Path, chunks: List[Dict], images: List[Dict], records: List[ManualRecord]) -> None:
    summary = {
        "records": len(records),
        "chunks": len(chunks),
        "images": len(images),
        "matched_images": sum(1 for img in images if img.get("related_chunk_ids")),
        "unmatched_images": sum(1 for img in images if not img.get("related_chunk_ids")),
        "max_chunk_chars": max((len(ch.get("text", "")) for ch in chunks), default=0),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
