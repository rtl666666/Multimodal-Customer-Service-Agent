"""
Qwen API 客户端封装（阿里云百炼）- 流式模式兼容版 + 感知层路由版
"""

import os
import logging
import time
from typing import List, Dict, Optional

import dashscope
from dashscope import Generation

logger = logging.getLogger(__name__)

from dotenv import load_dotenv
load_dotenv()
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

if not dashscope.api_key or dashscope.api_key == "sk-ab1f17203fc54063a84a6d1b4890f533":
    raise ValueError("DASHSCOPE_API_KEY 未设置，请在 .env 文件中配置")


class QwenClient:
    def __init__(self, model: str = "qwq-plus"):
        self.model = model
        logger.info(f"Qwen API 客户端初始化: {model}")

    def chat(self, messages: List[Dict], temperature: float = 0.3, max_retries: int = 3, image_path: str = None) -> str:
        """
        感知层核心：根据是否含有 image_path 自动路由不同的调用链
        """
        # --- 分支 1：多模态识别（如果有图片） ---
        if image_path:
            from dashscope import MultiModalConversation
            logger.info(f"  [感知层] 检测到图片，使用 qwen-vl-plus 进行识别")
            
            # 构造符合 VL 模型要求的 messages 格式
            vl_messages = []
            for msg in messages:
                if msg == messages[-1] and msg["role"] == "user":
                    # 仅将最后一条用户指令包装为多模态内容
                    vl_messages.append({
                        "role": "user",
                        "content": [
                            {"image": f"file://{image_path}"},
                            {"text": msg["content"]}
                        ]
                    })
                else:
                    vl_messages.append(msg)

            for attempt in range(max_retries):
                try:
                    response = MultiModalConversation.call(
                        model="qwen-vl-plus",
                        messages=vl_messages,
                        temperature=temperature
                    )
                    if response.status_code == 200:
                        return response.output.choices[0].message.content
                    else:
                        logger.warning(f"VL API 错误: {response.status_code}")
                except Exception as e:
                    logger.warning(f"VL API 异常: {e}")
                
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
            return "【图片理解服务暂时不可用】"

        # --- 分支 2：原有纯文本逻辑（如果没有图片） ---
        for attempt in range(max_retries):
            try:
                # 流式调用
                response = Generation.call(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    result_format="message",
                    stream=True  # 开启流式
                )

                # 拼接流式输出
                full_content = ""
                for chunk in response:
                    if chunk.status_code == 200:
                        delta = chunk.output.choices[0].message.content
                        full_content += delta
                    else:
                        logger.warning(f"流式中断: {chunk.status_code}, {chunk.message}")
                        break

                # 清理思考过程标签（qwq-plus 等推理模型会输出 <think>...</think>）
                if "<think>" in full_content and "</think>" in full_content:
                    full_content = full_content.split("</think>")[-1].strip()

                if full_content.strip():
                    return full_content
                else:
                    logger.warning("流式输出为空，尝试重试")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)

            except Exception as e:
                logger.warning(f"API 异常 (重试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return "【服务暂时不可用，请稍后重试】"

    def chat_with_image(self, text: str, image_path: str, temperature: float = 0.3) -> str:
        """保留原有的接口定义以向下兼容"""
        from dashscope import MultiModalConversation
        messages = [
            {
                "role": "user",
                "content": [
                    {"image": f"file://{image_path}"},
                    {"text": text}
                ]
            }
        ]
        for attempt in range(3):
            try:
                response = MultiModalConversation.call(
                    model="qwen-vl-plus",
                    messages=messages,
                    temperature=temperature
                )
                if response.status_code == 200:
                    return response.output.choices[0].message.content
                else:
                    logger.warning(f"VL API 错误: {response.status_code}")
                    if attempt < 2:
                        time.sleep(2)
            except Exception as e:
                logger.warning(f"VL API 异常: {e}")
                if attempt < 2:
                    time.sleep(2)
        return "【图片理解服务暂时不可用】"