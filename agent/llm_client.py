"""DashScope Qwen client used by the customer-service workflow."""

import logging
import os
import time
from typing import Dict, List, Optional

import dashscope
from dashscope import Generation
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()


class QwenClient:
    def __init__(self, model: Optional[str] = None):
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key or self.api_key == "your_dashscope_api_key_here":
            raise ValueError("DASHSCOPE_API_KEY is not configured in .env")

        dashscope.api_key = self.api_key
        self.model = model or os.getenv("QWEN_TEXT_MODEL", "qwen-plus")
        self.vl_model = os.getenv("QWEN_VL_MODEL", "qwen-vl-plus")
        self.text_timeout = int(os.getenv("QWEN_TEXT_TIMEOUT", "16"))
        self.vl_timeout = int(os.getenv("QWEN_VL_TIMEOUT", "28"))
        self.default_retries = int(os.getenv("QWEN_MAX_RETRIES", "1"))
        logger.info(
            "Qwen client ready: text_model=%s vl_model=%s retries=%s",
            self.model,
            self.vl_model,
            self.default_retries,
        )

    def chat(
        self,
        messages: List[Dict],
        temperature: float = 0.2,
        max_retries: Optional[int] = None,
        image_path: str = None,
    ) -> str:
        retries = max(1, max_retries or self.default_retries)
        if image_path:
            return self._chat_with_image(messages, temperature, retries, image_path)
        return self._chat_text(messages, temperature, retries)

    def _chat_text(self, messages: List[Dict], temperature: float, retries: int) -> str:
        for attempt in range(retries):
            try:
                response = Generation.call(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    result_format="message",
                    stream=True,
                    timeout=self.text_timeout,
                )

                full_content = ""
                for chunk in response:
                    if chunk.status_code == 200:
                        piece = chunk.output.choices[0].message.content
                        piece = piece if isinstance(piece, str) else str(piece)
                        full_content = self._merge_stream_piece(full_content, piece)
                    else:
                        logger.warning("Qwen stream interrupted: %s %s", chunk.status_code, chunk.message)
                        break

                full_content = self._strip_thinking(full_content)
                if full_content:
                    return full_content
                logger.warning("Qwen text response was empty")
            except Exception as exc:
                logger.warning("Qwen text call failed (%s/%s): %s", attempt + 1, retries, exc)

            if attempt < retries - 1:
                time.sleep(0.5)

        return "抱歉，服务暂时不可用，请稍后再试。"

    def _chat_with_image(
        self,
        messages: List[Dict],
        temperature: float,
        retries: int,
        image_path: str,
    ) -> str:
        from dashscope import MultiModalConversation

        vl_messages = []
        for msg in messages:
            if msg == messages[-1] and msg["role"] == "user":
                vl_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"image": f"file://{image_path}"},
                            {"text": msg["content"]},
                        ],
                    }
                )
            else:
                vl_messages.append(msg)

        for attempt in range(retries):
            try:
                response = MultiModalConversation.call(
                    model=self.vl_model,
                    messages=vl_messages,
                    temperature=temperature,
                    timeout=self.vl_timeout,
                )
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    return self._normalize_multimodal_content(content)
                logger.warning("Qwen VL call failed: %s %s", response.status_code, response.message)
            except Exception as exc:
                logger.warning("Qwen VL call failed (%s/%s): %s", attempt + 1, retries, exc)

            if attempt < retries - 1:
                time.sleep(0.5)

        return "抱歉，图片理解服务暂时不可用，请稍后再试。"

    def chat_with_image(self, text: str, image_path: str, temperature: float = 0.2) -> str:
        return self._chat_with_image(
            [{"role": "user", "content": text}],
            temperature=temperature,
            retries=self.default_retries,
            image_path=image_path,
        )

    def _strip_thinking(self, content: str) -> str:
        content = (content or "").strip()
        if "<think>" in content and "</think>" in content:
            content = content.split("</think>")[-1].strip()
        return content

    def _merge_stream_piece(self, current: str, piece: str) -> str:
        """DashScope stream chunks may be cumulative text or incremental deltas."""
        if not piece:
            return current
        if not current:
            return piece
        if piece.startswith(current):
            return piece
        if current.endswith(piece):
            return current
        max_overlap = min(len(current), len(piece))
        for size in range(max_overlap, 0, -1):
            if current[-size:] == piece[:size]:
                return current + piece[size:]
        return current + piece

    def _normalize_multimodal_content(self, content) -> str:
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", item)))
                else:
                    parts.append(str(item))
            return "\n".join(parts).strip()
        return str(content).strip()
