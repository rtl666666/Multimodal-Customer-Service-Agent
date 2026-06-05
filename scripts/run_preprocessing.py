#!/usr/bin/env python3
"""
一键预处理脚本：多 TXT + 散落插图 -> 结构化资产（防串台投票版）
"""

import logging
import sys
import json
import re
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocess.text_parser import TextParser
from preprocess.chunker import ManualChunker


def extract_img_product_name(filename: str) -> str:
    """从图片文件名提取产品名（去掉编号和后缀）"""
    stem = Path(filename).stem.lower()
    stem = re.sub(r'_\d+$', '', stem)
    stem = re.sub(r'^(img|image|pic|fig|figure)_?', '', stem)
    return stem


def associate_images_robust(
    chunks: List[Dict],
    images_meta: List[Dict],
    mapping: Dict[str, str]
) -> int:
    """
    防串台关联策略：
    1. 按 source_file（txt文件）分组
    2. 对每个 mapping 关键词，计算在每个 txt 文件中的出现次数
    3. 只绑定到出现次数最多的那个 txt 文件（一票制）
    4. 该产品所有图只关联该 txt 文件下的全部文本块
    """
    logger = logging.getLogger("Associate")

    # ---------- 阶段1: 按 txt 文件分组 ----------
    file_to_chunks = defaultdict(list)
    for ch in chunks:
        file_to_chunks[ch["source_file"]].append(ch)

    # 计算每个 txt 文件的全文指纹（所有文本+标题拼接）
    file_fingerprints = {}
    for src, chs in file_to_chunks.items():
        full_text = " ".join(
            (ch["text"] + " " + ch.get("chapter_title", "")) for ch in chs
        ).lower()
        file_fingerprints[src] = full_text

    logger.info(f"共有 {len(file_to_chunks)} 个说明书文件待匹配")

    # ---------- 阶段2: 为每个英文产品名投票选出最佳 txt 文件 ----------
    prod_to_best_file = {}   # {英文产品名: (最佳txt文件名, 匹配分数)}
    prod_to_all_scores = {}  # 用于诊断：记录所有候选分数

    for en_name, cn_val in mapping.items():
        if not cn_val or not isinstance(cn_val, str):
            continue

        keywords = [k.strip() for k in cn_val.split(",") if k.strip()]
        if not keywords:
            continue

        best_file = None
        best_score = -1
        all_scores = {}

        for src, fingerprint in file_fingerprints.items():
            # 计算该 txt 文件对这个产品的总匹配度
            score = 0
            for kw in keywords:
                kw_lower = kw.lower()
                # 长词权重更高（防止单字刷分），出现次数累加
                count = fingerprint.count(kw_lower)
                score += count * len(kw_lower)

            all_scores[src] = score
            if score > best_score:
                best_score = score
                best_file = src

        # 只有最高分 > 0 才算有效匹配
        if best_file and best_score > 0:
            prod_to_best_file[en_name] = (best_file, best_score)
            prod_to_all_scores[en_name] = all_scores

    # ---------- 阶段3: 打印诊断报告 ----------
    logger.info("=" * 60)
    logger.info("【映射诊断】每个产品绑定到了哪个说明书文件：")
    for prod in sorted(prod_to_best_file.keys()):
        src, score = prod_to_best_file[prod]
        logger.info(f"  {prod:20s} -> {src:30s} (匹配度:{score})")

        # 如果第二名的分数也很接近，提示可能串台风险
        if prod in prod_to_all_scores:
            sorted_scores = sorted(prod_to_all_scores[prod].items(), key=lambda x: x[1], reverse=True)
            if len(sorted_scores) >= 2 and sorted_scores[1][1] > 0:
                runner_up = sorted_scores[1]
                gap = score - runner_up[1]
                if gap < score * 0.3:  # 差距小于30%，警告
                    logger.warning(f"    ⚠️  串台风险: {runner_up[0]} 分数也很接近({runner_up[1]})，"
                                   f"建议把关键词改得更专属（如用完整产品名）")

    # 找出 mapping 里有值但没匹配上的（关键词在所有txt里都没出现）
    missed_prods = []
    for en_name, cn_val in mapping.items():
        if cn_val and en_name not in prod_to_best_file:
            missed_prods.append(en_name)
    if missed_prods:
        logger.warning(f"【未匹配产品】这些 mapping 关键词在说明书里完全没出现: {missed_prods}")

    # ---------- 阶段4: 执行图文关联 ----------
    matched_count = 0
    for img in images_meta:
        orig = img.get("original_name", img["filename"])
        prod = extract_img_product_name(orig)
        related = []

        if prod in prod_to_best_file:
            target_file, score = prod_to_best_file[prod]
            # 只关联该 txt 文件下的所有文本块（精准，不串台）
            related = [ch["chunk_id"] for ch in file_to_chunks[target_file]]
            img["match_debug"] = f"{prod} -> {target_file} (score:{score})"
        else:
            img["match_debug"] = f"{prod} -> NO_MATCH"

        # 去重保持顺序
        seen = set()
        unique_related = []
        for cid in related:
            if cid not in seen:
                seen.add(cid)
                unique_related.append(cid)

        img["related_chunk_ids"] = unique_related
        if unique_related:
            matched_count += 1

    logger.info(f"投票关联完成: {matched_count}/{len(images_meta)} 张图匹配到文本块")
    return matched_count


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(PROJECT_ROOT / 'preprocessing.log', encoding='utf-8')
        ]
    )


def main():
    setup_logging()
    logger = logging.getLogger("Main")

    config_path = PROJECT_ROOT / 'config' / 'config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    manuals_dir = PROJECT_ROOT / config['data']['manuals_dir']
    raw_images_dir = PROJECT_ROOT / config['data']['images_dir']
    processed_dir = PROJECT_ROOT / config['data']['processed_dir']
    processed_images_dir = PROJECT_ROOT / config['data']['processed_images_dir']

    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_images_dir.mkdir(parents=True, exist_ok=True)

    if not manuals_dir.exists() or not any(manuals_dir.iterdir()):
        logger.error(f"说明书目录为空: {manuals_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Step 1: 多模态知识库数据预处理（防串台投票版）")
    logger.info("=" * 60)

    # 1. 解析 TXT
    logger.info(f"[1/4] 扫描说明书: {manuals_dir}")
    parser = TextParser(manuals_dir)
    pages = parser.parse_all()

    # 2. 分块
    logger.info("[2/4] 智能分块...")
    chunker = ManualChunker(
        chunk_size=config['chunking']['chunk_size'],
        chunk_overlap=config['chunking']['chunk_overlap']
    )
    chunks = chunker.process(pages)

    chunks_file = PROJECT_ROOT / config['data']['chunks_file']
    with open(chunks_file, 'w', encoding='utf-8') as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + '\n')
    logger.info(f"文本块: {chunks_file} （{len(chunks)} 块）")

    # 3. 复制插图
    logger.info("[3/4] 扫描插图...")
    image_exts = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'}
    raw_images = [p for p in raw_images_dir.glob("*") if p.suffix.lower() in image_exts] if raw_images_dir.exists() else []

    if not raw_images:
        logger.warning(f"未发现插图: {raw_images_dir}")
    else:
        logger.info(f"发现 {len(raw_images)} 张插图")

    images_meta = []
    for idx, img_path in enumerate(raw_images, start=1):
        new_name = f"img_{idx:04d}{img_path.suffix.lower()}"
        dst_path = processed_images_dir / new_name
        dst_path.write_bytes(img_path.read_bytes())
        images_meta.append({
            "img_id": f"img_{idx:04d}",
            "filename": new_name,
            "original_name": img_path.name,
            "processed_path": str(dst_path),
            "width": 0,
            "height": 0,
            "related_chunk_ids": [],
            "match_debug": ""
        })

    # 4. 读取映射表并关联
    mapping_path = PROJECT_ROOT / 'data' / 'raw' / 'product_mapping.json'

    if not mapping_path.exists():
        # 自动生成模板（首次运行）
        from collections import Counter
        img_products = Counter()
        for img in images_meta:
            prod = extract_img_product_name(img.get("original_name", img["filename"]))
            if prod and len(prod) >= 2:
                img_products[prod] += 1

        txt_info = {}
        for ch in chunks:
            src = ch["source_file"]
            if src not in txt_info:
                txt_info[src] = ch["text"][:80].replace('\n', ' ')

        template = {
            "_说明": "请把左侧英文产品名，填上对应的中文关键词（建议用完整产品名，如'空气炸锅'而不是'炸'）",
            "_示例": {"air_fryer": "空气炸锅", "blower": "吹风机"},
            "img_products": dict(sorted(img_products.items())),
            "txt_files": {k: v for k, v in sorted(txt_info.items())},
            "mapping": {prod: "" for prod in sorted(img_products.keys())}
        }
        mapping_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding='utf-8')

        logger.error("=" * 60)
        logger.error("【首次运行】已生成映射表模板！")
        logger.error(f"文件位置: {mapping_path}")
        logger.error("操作步骤:")
        logger.error("1. 打开上面的 JSON 文件")
        logger.error("2. 在 'mapping' 里填入对应中文关键词（务必用完整产品名）")
        logger.error("3. 保存后重新运行本脚本")
        logger.error("=" * 60)
        sys.exit(0)

    # 正常流程：读取 mapping 并执行防串台关联
    logger.info(f"[4/4] 读取映射表并执行防串台关联...")
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)
    mapping = mapping_data.get("mapping", {})

    matched = associate_images_robust(chunks, images_meta, mapping)

    images_meta_file = PROJECT_ROOT / config['data']['images_meta_file']
    with open(images_meta_file, 'w', encoding='utf-8') as f:
        for img in images_meta:
            f.write(json.dumps(img, ensure_ascii=False) + '\n')

    logger.info("=" * 60)
    logger.info("预处理完成！")
    logger.info(f"  - 文本块: {len(chunks)}")
    logger.info(f"  - 插图:   {len(images_meta)}")
    logger.info(f"  - 关联:   {matched}")
    logger.info("=" * 60)

    # 样例展示
    print("\n--- 关联样例（前5张图）---")
    for img in images_meta[:5]:
        orig = img.get('original_name', img['filename'])
        debug = img.get('match_debug', '')
        cnt = len(img['related_chunk_ids'])
        print(f"\n图 {orig}")
        print(f"  调试: {debug}")
        print(f"  关联到 {cnt} 个文本块")


if __name__ == "__main__":
    main()