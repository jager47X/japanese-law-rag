"""日本法令RAGチャットのFastAPIサーバー。"""
import os
import sys
import uuid

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))

from backend.chat_engine import chat, clear_session
from backend.rag_engine import query as rag_query

app = FastAPI(title="日本法令RAGチャット")


# --------------------------------------------------------------------------
# チャットAPI
# --------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    top_k: int = 5


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str
    no_results: bool


@app.post("/api/chat", response_model=ChatResponse)
def api_chat(req: ChatRequest):
    """チャットメッセージを送信し、AI回答を取得する。"""
    session_id = req.session_id or str(uuid.uuid4())
    result = chat(req.message, session_id=session_id, top_k=req.top_k)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=session_id,
        no_results=result["no_results"],
    )


@app.post("/api/clear")
def api_clear(session_id: str = "default"):
    """会話履歴をクリアする。"""
    clear_session(session_id)
    return {"status": "cleared"}


# --------------------------------------------------------------------------
# 旧検索API（後方互換性）
# --------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


@app.post("/api/query")
def api_query(req: QueryRequest):
    """RAGクエリAPIエンドポイント。"""
    results = rag_query(req.query, top_k=req.top_k)
    out = []
    for r in results:
        doc = r["document"]
        out.append({
            "id": doc.id,
            "title": doc.title,
            "content": doc.content,
            "path": doc.path,
            "depth": doc.depth,
            "score": r["score"],
            "summary": r.get("summary", ""),
            "meta_summary": doc.metadata.get("summary", ""),
        })
    return {"results": out}


# --------------------------------------------------------------------------
# フロントエンド配信
# --------------------------------------------------------------------------

@app.get("/")
def index():
    """チャットUIを配信する。"""
    return FileResponse(os.path.join(os.path.dirname(__file__), "frontend", "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
