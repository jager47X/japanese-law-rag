"""日本法令RAG検索のFastAPIサーバー。"""
import os
import sys

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))

from backend.rag_engine import query as rag_query

app = FastAPI(title="日本法令RAG検索")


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


@app.get("/")
def index():
    """フロントエンドHTMLを配信する。"""
    return FileResponse(os.path.join(os.path.dirname(__file__), "frontend", "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
