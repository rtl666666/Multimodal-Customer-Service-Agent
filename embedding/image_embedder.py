"""
图片编码器：CLIP（视觉语义）
"""

import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

logger = logging.getLogger(__name__)


class CLIPEmbedder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        logger.info(f"加载图片编码模型: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"使用设备: {self.device}")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # 修复：取投影后的实际维度（base=512, large=768），不是 vision hidden size
        self.dim = getattr(self.model.config, 'projection_dim', 512)
        logger.info(f"模型投影维度: {self.dim}")

    def encode(self, image_paths: List[Path]) -> np.ndarray:
        """
        编码图片列表。单张循环，稳定兼容各种尺寸。
        """
        logger.info(f"开始编码 {len(image_paths)} 张图片...")
        embeddings = []

        for i, path in enumerate(image_paths):
            try:
                image = Image.open(path).convert("RGB")
                inputs = self.processor(images=image, return_tensors="pt").to(self.device)

                with torch.no_grad():
                    vision_outputs = self.model.vision_model(pixel_values=inputs.pixel_values)
                    image_embeds = vision_outputs[1]  # pooler_output
                    image_embeds = self.model.visual_projection(image_embeds)
                    image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)

                embeddings.append(image_embeds.cpu().numpy().flatten())

                if (i + 1) % 100 == 0:
                    logger.info(f"  已处理 {i + 1}/{len(image_paths)} 张...")

            except Exception as e:
                logger.warning(f"图片编码失败 {path}: {e}")
                embeddings.append(np.zeros(self.dim))

        logger.info("图片编码完成")
        return np.array(embeddings)

    def encode_text_query(self, text: str) -> np.ndarray:
        """编码文本 query（用于跨模态检索图片）"""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_outputs = self.model.text_model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask
            )
            text_embeds = text_outputs[1]  # pooler_output
            text_embeds = self.model.text_projection(text_embeds)
            text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        return text_embeds.cpu().numpy().flatten()