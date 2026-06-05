import os
import logging
import uuid
import time
import base64
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Header, Request
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn

# --- 导入底层组件 ---
from rag.retriever import MultimodalRetriever
from rag.query_planner import QueryPlanner
from agent.llm_client import QwenClient
from conversation.manager import ConversationManager
from conversation.state import Turn, ConversationState
from prompts.rag_template import build_system_prompt, build_user_prompt

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("CompetitonAPI")

# --- 工具函数：处理 Base64 图片 ---

logger = logging.getLogger(__name__)

def save_base64_image(base64_str: str) -> str:
    """
    将赛题要求的 Base64 格式图片解码并保存为临时文件。
    支持自动识别数据头 (Data URI) 并根据内容确定后缀。
    """
    if not base64_str:
        return ""
        
    try:
        # 1. 处理 Data URI 前缀 (例如: data:image/jpeg;base64,xxxx)
        ext = "png"  # 默认后缀
        if "," in base64_str:
            header, base64_str = base64_str.split(",", 1)
            # 尝试从头部提取真实后缀
            if "image/jpeg" in header or "image/jpg" in header:
                ext = "jpg"
            elif "image/gif" in header:
                ext = "gif"

        # 2. 解码数据
        img_data = base64.b64decode(base64_str)

        # 3. 创建临时目录 (建议使用绝对路径防止权限问题)
        save_dir = os.path.join(os.getcwd(), "temp_uploads")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        # 4. 生成唯一文件名
        file_name = f"img_{uuid.uuid4().hex}.{ext}"
        temp_path = os.path.join(save_dir, file_name)

        # 5. 写入文件
        with open(temp_path, "wb") as f:
            f.write(img_data)
            
        logger.info(f"图片保存成功: {temp_path}")
        return temp_path

    except Exception as e:
        logger.error(f"Base64图片解码或保存失败: {str(e)}")
        return ""

# --- 全局组件容器 ---
components: Dict[str, Any] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时预加载，确保这里的键名和下面调用时一致"""
    logger.info("="*30)
    logger.info("正在初始化赛题指定组件...")
    components["retriever"] = MultimodalRetriever(top_k=5)
    components["planner"] = QueryPlanner()
    components["llm"] = QwenClient(model="qwq-plus") # 比赛推荐模型
    components["cm"] = ConversationManager()
    logger.info("所有组件就绪，准备迎接评测！")
    logger.info("="*30)
    yield
    components.clear()

app = FastAPI(title="具有多模态能力的客服智能体", lifespan=lifespan)

# --- 赛题标准数据模型 ---
class ChatRequest(BaseModel):
    question: str = Field(..., description="用户的问题字符串")
    images: List[str] = Field(default=[], description="Base64格式图片列表")
    session_id: Optional[str] = Field(None, description="会话ID")
    stream: bool = Field(default=False, description="是否流式返回(本代码默认同步)")

class ChatResponseData(BaseModel):
    answer: str
    session_id: str
    timestamp: int

class FinalResponse(BaseModel):
    code: int = 0
    msg: str = "success"
    data: ChatResponseData

# --- 核心接口 /chat ---
@app.post("/chat", response_model=FinalResponse)
async def chat_endpoint(request: Request, chat_req: ChatRequest, authorization: Optional[str] = Header(None)):
    """
    完全符合赛题规范的对话接口 - 支持多图处理与稳健的Base64解码
    """
    # 1. 简易身份验证
    if not authorization or "Bearer" not in authorization:
        pass

    try:
        # 组件初始化
        retriever: MultimodalRetriever = components["retriever"]
        planner: QueryPlanner = components["planner"]
        llm: QwenClient = components["llm"]
        cm: ConversationManager = components["cm"]

        # 2. 初始化会话状态
        session_id = chat_req.session_id or str(uuid.uuid4())[:12]
        state: ConversationState = cm.load(session_id)

        # 3. 【核心修改】处理多模态图片 (支持 0-3 张)
        image_paths = []
        if chat_req.images:
            # 循环保存所有图片，并获取路径列表
            for img_b64 in chat_req.images[:3]: # 严格遵守赛题限制，最多处理3张
                path = save_base64_image(img_b64)
                if path and os.path.exists(path):
                    image_paths.append(path)
            
            if image_paths:
                logger.info(f"收到图片请求，共 {len(image_paths)} 张，存为: {image_paths}")

        # 4. 指代消解
        resolved_query = cm.resolve_anaphora(chat_req.question, state)

        # 5. RAG 路由逻辑 (基于是否有图片选择路径)
        all_chunks, seen_cids = [], []
        sub_queries = [resolved_query]
        
        # 定义主图片路径用于 LLM 接口调用 (如果你的 llm.chat 只支持传一个路径，则传第一张)
        main_image_path = image_paths[0] if image_paths else None

        if image_paths:
        # --- 多模态理解模式 ---
            search_result = retriever.retrieve(resolved_query)
            all_chunks = search_result.get("chunks", [])
            seen_cids = [ch.get("chunk_id", "") for ch in all_chunks]
    
            # 修复 1：把 'content' 改成 'text'，并且限制只取前2个片段，每个片段最多200字（专治第5题超时）
            context_text = "\n".join([f"- {ch.get('text', '')[:200]}" for ch in all_chunks[:2]])
    
            # 修复 2：给带图的问题也套上“紧箍咒”
            user_prompt = f"""参考资料：{context_text}，用户问题：{resolved_query}
                【回答要求】
                1. 直接给出核心答案，严禁输出“总结”、“场景分析”等废话标题。
                2. 使用 1. 2. 3. 简单分点。
                3. 总字数严格控制在 150 字以内！不要脑补不相关的内容。"""
        
        
        if image_paths:
            # --- 多模态理解模式 ---
            # 传第一张图片给检索器进行相关知识检索 (或根据你的 retriever 定义修改)
            search_result = retriever.retrieve(resolved_query)
            all_chunks = search_result.get("chunks", [])
            seen_cids = [ch["chunk_id"] for ch in all_chunks]
            
            context_text = "\n".join([f"- {ch.get('content', '')}" for ch in all_chunks[:3]])
            user_prompt = f"参考知识：{context_text}\n问题：{resolved_query}"
        else:
            # --- 传统文字 RAG 模式 ---
            prod = cm.detect_product(resolved_query)
            if prod: state.detected_product = prod
            
            sub_queries = planner.split(resolved_query)
            for sq in sub_queries:
                res = retriever.retrieve(sq)
                for ch in res.get("chunks", []):
                    if ch["chunk_id"] not in seen_cids:
                        all_chunks.append(ch)
                        seen_cids.append(ch["chunk_id"])
            user_prompt = build_user_prompt(resolved_query, sub_queries, all_chunks, [])

        # 6. 构造 Prompt 并调用 LLM 生成回答
        history_text = state.get_history_text(max_turns=2)
        final_prompt = f"{history_text}\n\n{user_prompt}" if history_text else user_prompt
        messages = [{"role": "user", "content": final_prompt}]
        
        # 传入 main_image_path 给大模型。如果模型支持多图，建议将 image_paths 整个传入
        raw_answer = llm.chat(messages, image_path=main_image_path)

        # 7. 答案清洗
        if isinstance(raw_answer, list) and len(raw_answer) > 0:
            final_answer = raw_answer[0].get('text', str(raw_answer))
        elif isinstance(raw_answer, dict):
            final_answer = raw_answer.get('text', str(raw_answer))
        else:
            final_answer = str(raw_answer)

        # 8. 保存对话状态
        state.add_turn(Turn(role="user", content=chat_req.question, sub_queries=sub_queries))
        state.add_turn(Turn(role="assistant", content=final_answer, retrieved_chunks=seen_cids))
        cm.save(state)

        # 9. 构造标准响应
        return FinalResponse(
            data=ChatResponseData(
                answer=final_answer,
                session_id=session_id,
                timestamp=int(time.time())
            )
        )

    except Exception as e:
        logger.error(f"处理请求失败: {e}", exc_info=True)
        return FinalResponse(
            code=500, 
            msg="Internal Server Error", 
            data=ChatResponseData(answer="抱歉，系统处理出错，请稍后再试。", session_id="err", timestamp=int(time.time()))
        )
if __name__ == "__main__":
    # 监听 8000 端口
    uvicorn.run(app, host="0.0.0.0", port=8000)