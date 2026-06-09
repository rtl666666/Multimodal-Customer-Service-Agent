#!/usr/bin/env python3
"""Batch-generate answers for competition question files using the same workflow as /chat."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_client import QwenClient
from agent.workflow import CustomerServiceWorkflow
from conversation.manager import ConversationManager
from rag.query_planner import QueryPlanner
from rag.retriever import MultimodalRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / "batch_process.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("batch")


def main() -> None:
    questions_path = PROJECT_ROOT / "data" / "competition" / "questions.json"
    checkpoint_path = PROJECT_ROOT / "data" / "competition" / "checkpoint.jsonl"
    output_path = PROJECT_ROOT / "data" / "competition" / "submission.json"

    questions = load_questions(questions_path)
    results = load_checkpoint(checkpoint_path)
    start_idx = len(results)
    logger.info("Loaded %s questions, starting at %s", len(questions), start_idx + 1)

    workflow = CustomerServiceWorkflow(
        retriever=MultimodalRetriever(top_k=5),
        planner=QueryPlanner(),
        llm=QwenClient(),
        conversation_manager=ConversationManager(),
    )

    for idx in range(start_idx, len(questions)):
        q = questions[idx]
        qid = q.get("id", idx + 1)
        question = q.get("question", "")
        session_id = f"batch_{qid}"
        logger.info("[%s/%s] question id=%s", idx + 1, len(questions), qid)

        try:
            image_paths = normalize_image_paths(q)
            result = workflow.answer(question, session_id=session_id, image_paths=image_paths)
            item = {
                "id": qid,
                "question": question,
                "answer": result["answer"],
                "route": result["route"],
                "route_confidence": result["route_confidence"],
                "sub_queries": result["sub_queries"],
                "images": [img.get("filename", "") for img in result["images"][:5]],
                "citations": list({
                    f"{ch.get('source_file', '未知')} 第{ch.get('start_page', '?')}页"
                    for ch in result["chunks"]
                }),
                "quality_warnings": result["warnings"],
                "chunks_count": len(result["chunks"]),
                "images_count": len(result["images"]),
                "session_id": session_id,
            }
        except Exception as exc:
            logger.error("Question %s failed: %s", qid, exc, exc_info=True)
            item = {
                "id": qid,
                "question": question,
                "answer": f"抱歉，系统处理出错：{exc}",
                "error": str(exc),
            }

        results.append(item)
        if (idx + 1) % 5 == 0 or idx == len(questions) - 1:
            save_checkpoint(results, checkpoint_path)
        time.sleep(0.2)

    submission = {
        "total": len(results),
        "success": sum(1 for r in results if not r.get("error")),
        "failed": sum(1 for r in results if r.get("error")),
        "answers": results,
    }
    output_path.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote %s", output_path)


def load_questions(path: Path) -> List[Dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data if isinstance(data, list) else data.get("questions", [])
    return questions


def load_checkpoint(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_checkpoint(results: List[Dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def normalize_image_paths(q: Dict) -> List[str]:
    image = q.get("image") or q.get("image_path")
    if not image:
        return []
    if isinstance(image, list):
        return [str(x) for x in image if x]
    return [str(image)]


if __name__ == "__main__":
    main()
