"""RAG engine: FAISS search + full ARF pipeline + OpenAI + Voyage embeddings.

Uses all applicable ARF features:
- search_fn: FAISS vector search
- embed_fn: Voyage AI embeddings
- llm_fn: OpenAI LLM verification for uncertain candidates (score blending)
- rephrase_fn: OpenAI query rephrasing on empty results
- preprocess_fn: Query normalization
- keyword_fn: Simple keyword matching merged with vector search
- moderate_fn: Basic query moderation
- summarize_fn: OpenAI answer generation
- resolve_fn: Parent document resolution from hierarchy
- cache_lookup/cache_store/link_fn: In-memory rephrase-graph cache
"""
import os
import pickle
import re
from typing import Optional

import faiss
import numpy as np
import voyageai
from dotenv import load_dotenv
from openai import OpenAI

from arf import DocumentConfig, Pipeline, Triage

from backend.indexer import INDEX_PATH, DOCS_PATH, VOYAGE_MODEL

load_dotenv()

_voyage_client: voyageai.Client | None = None
_openai_client: OpenAI | None = None
_index: faiss.Index | None = None
_docs: list[dict] | None = None
_pipeline: Pipeline | None = None

# In-memory rephrase-graph cache
_query_cache: dict[str, dict] = {}


# --------------------------------------------------------------------------
# Clients & index loading
# --------------------------------------------------------------------------

def _get_voyage_client() -> voyageai.Client:
    global _voyage_client
    if _voyage_client is None:
        _voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    return _voyage_client


def _get_openai_client() -> OpenAI | None:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your-"):
            return None
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _load_index() -> tuple[faiss.Index, list[dict]]:
    global _index, _docs
    if _index is None:
        _index = faiss.read_index(INDEX_PATH)
        with open(DOCS_PATH, "rb") as f:
            _docs = pickle.load(f)
    return _index, _docs


# --------------------------------------------------------------------------
# ARF function slots
# --------------------------------------------------------------------------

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


def keyword_fn(query: str) -> list[tuple[dict, float]]:
    """Simple keyword matching against all indexed documents.

    Returns documents whose title or text contains query terms,
    scored by term overlap ratio. ARF merges these with vector results.
    """
    _, docs = _load_index()
    query_tokens = set(re.findall(r"\w+", query.lower()))
    if not query_tokens:
        return []

    results = []
    for doc in docs:
        title = (doc.get("title") or "").lower()
        text = (doc.get("text") or "").lower()
        combined = f"{title} {text}"
        doc_tokens = set(re.findall(r"\w+", combined))

        overlap = query_tokens & doc_tokens
        if overlap:
            score = len(overlap) / len(query_tokens)
            results.append((doc, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:10]


def preprocess_fn(query: str) -> str:
    """Normalize the query text before processing."""
    query = query.strip()
    query = re.sub(r"\s+", " ", query)
    # Normalize common legal query patterns
    query = query.replace("について教えて", "")
    query = query.replace("とは何ですか", "")
    query = query.replace("を説明してください", "")
    return query.strip()


def moderate_fn(query: str) -> bool:
    """Basic content moderation — returns True if the query is safe."""
    if not query or len(query.strip()) < 2:
        return False
    if len(query) > 1000:
        return False
    return True


def llm_fn(query: str, document: dict) -> str:
    """LLM-based relevance verification for uncertain candidates.

    Returns a score string (0-9) that ARF's score_parser will parse
    and blend with the retrieval score.
    """
    client = _get_openai_client()
    if client is None:
        return "5"

    doc_title = document.get("title", "")
    doc_text = document.get("text", "")

    prompt = f"""あなたは日本法の関連性判定システムです。
以下のユーザー質問と法令条文の関連度を0-9のスコアで評価してください。

0 = 全く関連なし
5 = ある程度関連あり
9 = 非常に高い関連性

【質問】{query}
【条文タイトル】{doc_title}
【条文内容】{doc_text}

スコアのみを数字で回答してください。
Score:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def rephrase_fn(query: str, previous_attempts: list[str]) -> Optional[str]:
    """Rephrase a query using OpenAI when no results are found.

    ARF calls this automatically and retries the search with the rephrased query.
    """
    client = _get_openai_client()
    if client is None:
        return None

    prev_text = "、".join(previous_attempts) if previous_attempts else "なし"

    prompt = f"""以下の日本法に関する検索クエリで結果が見つかりませんでした。
同じ意味で別の表現に言い換えてください。法律用語を使ってください。

元のクエリ: {query}
過去の試行: {prev_text}

言い換えたクエリのみを回答してください。"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50,
        temperature=0.7,
    )
    rephrased = response.choices[0].message.content.strip()
    return rephrased if rephrased and rephrased != query else None


def resolve_fn(parent_id: str) -> Optional[dict]:
    """Resolve a parent document by ID for hierarchy traversal."""
    _, docs = _load_index()
    for doc in docs:
        if doc.get("id") == parent_id:
            return doc
    return None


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


# --------------------------------------------------------------------------
# Cache functions (in-memory rephrase-graph cache)
# --------------------------------------------------------------------------

def cache_lookup(query: str) -> Optional[dict]:
    """Look up cached results for a query in the rephrase graph."""
    return _query_cache.get(query.lower())


def cache_store(query: str, results: list) -> None:
    """Store results in the rephrase-graph cache."""
    _query_cache[query.lower()] = {"results": results}


def link_fn(source_query: str, target_query: str) -> None:
    """Link two queries in the rephrase graph."""
    key = source_query.lower()
    node = _query_cache.get(key, {})
    node["next"] = target_query.lower()
    _query_cache[key] = node


# --------------------------------------------------------------------------
# Pipeline setup
# --------------------------------------------------------------------------

def get_pipeline() -> Pipeline:
    """Get or create the ARF pipeline with all function slots wired up."""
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

    has_openai = _get_openai_client() is not None

    _pipeline = Pipeline(
        doc_config=config,
        triage=triage,
        # Required
        search_fn=search_fn,
        embed_fn=embed_query,
        # LLM verification for uncertain candidates (score blending)
        llm_fn=llm_fn if has_openai else None,
        # Query preprocessing & moderation
        preprocess_fn=preprocess_fn,
        moderate_fn=moderate_fn,
        # Keyword matching merged with vector results
        keyword_fn=keyword_fn,
        # Rephrase & retry on empty results
        rephrase_fn=rephrase_fn if has_openai else None,
        # Parent document resolution
        resolve_fn=resolve_fn,
        # Answer generation
        summarize_fn=summarize_fn if has_openai else None,
        # Rephrase-graph cache
        cache_lookup=cache_lookup,
        cache_store=cache_store,
        link_fn=link_fn,
    )
    return _pipeline


def query(user_query: str, top_k: int = 5) -> list[dict]:
    """Run a RAG query and return results."""
    pipeline = get_pipeline()
    return pipeline.run(user_query, top_k=top_k)
