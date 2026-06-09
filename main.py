import base64
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, Security
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from agent.llm_client import QwenClient
from agent.workflow import CustomerServiceWorkflow
from conversation.manager import ConversationManager
from rag.query_planner import QueryPlanner
from rag.retriever import MultimodalRetriever


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

components: Dict[str, Any] = {}
REQUIRE_BEARER_TOKEN = os.getenv("REQUIRE_BEARER_TOKEN", "1") != "0"
API_BEARER_TOKEN = os.getenv("API_BEARER_TOKEN", "").strip()
bearer_scheme = HTTPBearer(auto_error=False)


def save_base64_image(base64_str: str) -> str:
    """Decode a Base64 data URI image and save it under temp_uploads."""
    if not base64_str:
        return ""

    try:
        ext = "png"
        if "," in base64_str:
            header, base64_str = base64_str.split(",", 1)
            header = header.lower()
            if "image/jpeg" in header or "image/jpg" in header:
                ext = "jpg"
            elif "image/gif" in header:
                ext = "gif"
            elif "image/webp" in header:
                ext = "webp"

        img_data = base64.b64decode(base64_str)
        save_dir = os.path.join(os.getcwd(), "temp_uploads")
        os.makedirs(save_dir, exist_ok=True)

        temp_path = os.path.join(save_dir, f"img_{uuid.uuid4().hex}.{ext}")
        with open(temp_path, "wb") as f:
            f.write(img_data)

        logger.info("Image saved: %s", temp_path)
        return temp_path
    except Exception as exc:
        logger.error("Base64 image decode/save failed: %s", exc)
        return ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 30)
    logger.info("Initializing customer-service agent components...")
    retriever = MultimodalRetriever(top_k=5)
    planner = QueryPlanner()
    llm = QwenClient()
    cm = ConversationManager()
    components["workflow"] = CustomerServiceWorkflow(retriever, planner, llm, cm)
    logger.info("All components are ready.")
    logger.info("=" * 30)
    try:
        yield
    finally:
        workflow = components.get("workflow")
        if workflow and getattr(workflow, "retriever", None):
            workflow.retriever.close()
        components.clear()


app = FastAPI(title="Multimodal Customer Service Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户的问题字符串")
    images: List[str] = Field(default=[], description="Base64格式图片列表")
    session_id: Optional[str] = Field(None, description="会话ID")
    stream: bool = Field(default=False, description="是否流式返回")


class ChatResponseData(BaseModel):
    answer: str
    session_id: str
    timestamp: int


class FinalResponse(BaseModel):
    code: int = 0
    msg: str = "success"
    data: ChatResponseData


@app.post("/chat", response_model=FinalResponse)
async def chat_endpoint(
    chat_req: ChatRequest,
    credentials: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
):
    """Competition-compatible multimodal customer-service endpoint."""
    if REQUIRE_BEARER_TOKEN:
        supplied_token = credentials.credentials.strip() if credentials else ""

        if not supplied_token or (API_BEARER_TOKEN and supplied_token != API_BEARER_TOKEN):
            session_id = chat_req.session_id or "unauthorized"
            msg = "Unauthorized"
            answer = "请在 Authorization 请求头中提供有效的 Bearer Token。"
            status_code = 401
            if supplied_token and API_BEARER_TOKEN and supplied_token != API_BEARER_TOKEN:
                msg = "Forbidden"
                status_code = 403
                answer = "Bearer Token 无效，请检查后重试。"

            return JSONResponse(
                status_code=status_code,
                content={
                    "code": status_code,
                    "msg": msg,
                    "data": {
                        "answer": answer,
                        "session_id": session_id,
                        "timestamp": int(time.time()),
                    },
                },
            )

    try:
        workflow: CustomerServiceWorkflow = components["workflow"]
        session_id = chat_req.session_id or str(uuid.uuid4())[:12]

        image_paths: List[str] = []
        for img_b64 in chat_req.images[:3]:
            path = save_base64_image(img_b64)
            if path and os.path.exists(path):
                image_paths.append(path)

        result = workflow.answer(chat_req.question, session_id=session_id, image_paths=image_paths)
        return FinalResponse(
            data=ChatResponseData(
                answer=result["answer"],
                session_id=session_id,
                timestamp=int(time.time()),
            )
        )
    except Exception as exc:
        logger.error("Request processing failed: %s", exc, exc_info=True)
        return FinalResponse(
            code=500,
            msg="Internal Server Error",
            data=ChatResponseData(
                answer="抱歉，系统处理出错，请稍后再试。",
                session_id="err",
                timestamp=int(time.time()),
            ),
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
