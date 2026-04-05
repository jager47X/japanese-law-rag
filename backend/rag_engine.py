"""RAG engine: FAISS search + ARF pipeline + OpenAI summarization + Voyage embeddings."""
import os
import pickle

import faiss
import numpy as np
import voyageai
from dotenv import load_dotenv
from openai import OpenAI

from arf import DocumentConfig, Pipeline, Triage

from backend.indexer import INDEX_PATH, DOCS_PATH, VOYAGE_MODEL

load_dotenv()

_voyage_client: voyageai.Client | None = None
_index: faiss.Index | None = None
_docs: list[dict] | None = None
_pipeline: Pipeline | None = None


def _get_voyage_client() -> voyageai.Client:
    global _voyage_client
    if _voyage_client is None:
        _voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    return _voyage_client


def _load_index() -> tuple[faiss.Index, list[dict]]:
    global _index, _docs
    if _index is None:
        _index = faiss.read_index(INDEX_PATH)
        with open(DOCS_PATH, "rb") as f:
            _docs = pickle.load(f)
    return _index, _docs


def embed_query(text: str) -> list[float]:
    """Embed a query string using Voyage AI."""
    client = _get_voyage_client()
    result = client.embed([text], model=VOYAGE_MODEL, input_type="query")
    return result.embeddings[0]


def search_fn(embedding: list[float], top_k: int) -> list[tuple[dict, float]]:
    """FAISS similarity search."""
    index, docs = _load_index()
    query_vec = np.array([embedding], dtype=np.float32)
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append((docs[idx], float(score)))
    return results


def _get_openai_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        return None
    return OpenAI(api_key=api_key)


def summarize_fn(query: str, doc, context_list) -> str:
    """Generate an answer using OpenAI given the query and retrieved document."""
    client = _get_openai_client()
    if client is None:
        return ""

    doc_text = f"【{doc.title}】\n{doc.content}"

    context_text = ""
    if context_list:
        for ctx in context_list:
            context_text += f"\n- {ctx.title}: {ctx.content}"

    prompt = f"""あなたは日本法の専門家です。以下の法令条文に基づいて、ユーザーの質問に日本語で回答してください。
条文に書かれていない内容は推測せず、条文の内容のみに基づいて回答してください。

【参照条文】
{doc_text}
{f"【関連条文】{context_text}" if context_text else ""}

【質問】
{query}

【回答】"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def get_pipeline() -> Pipeline:
    """Get or create the ARF pipeline."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    config = DocumentConfig(
        id_field="id",
        title_field="title",
        text_fields=["text", "summary"],
        hierarchy=["chapter", "article"],
    )

    triage = Triage(
        min_score=0.20,
        accept_threshold=0.50,
        verify_threshold=0.30,
        gap=0.30,
    )

    client = _get_openai_client()

    _pipeline = Pipeline(
        doc_config=config,
        triage=triage,
        search_fn=search_fn,
        embed_fn=embed_query,
        summarize_fn=summarize_fn if client else None,
    )
    return _pipeline


def query(user_query: str, top_k: int = 5) -> list[dict]:
    """Run a RAG query and return results."""
    pipeline = get_pipeline()
    return pipeline.run(user_query, top_k=top_k)
