"""ARFを使用してFAISSインデックスを構築・保存する。"""
import json
import os
import pickle

import faiss
import numpy as np
import voyageai
from dotenv import load_dotenv

from arf import DocumentConfig, ingest_documents

load_dotenv()

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "japanese_laws.json")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "index")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
DOCS_PATH = os.path.join(INDEX_DIR, "documents.pkl")

VOYAGE_MODEL = "voyage-3-large"

_client: voyageai.Client | None = None


def get_client() -> voyageai.Client:
    global _client
    if _client is None:
        _client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    return _client


def embed_text(text: str) -> list[float]:
    """Voyage AIでテキストを埋め込みベクトルに変換する。"""
    client = get_client()
    result = client.embed([text], model=VOYAGE_MODEL, input_type="document")
    return result.embeddings[0]


def build_index() -> None:
    """法令データを読み込み、ARFでインジェストし、FAISSインデックスを構築する。"""
    with open(DATA_PATH, encoding="utf-8") as f:
        raw_docs = json.load(f)

    config = DocumentConfig(
        id_field="id",
        title_field="title",
        text_fields=["text", "summary"],
        hierarchy=["chapter", "article"],
    )

    stored: list[dict] = []

    def store_fn(enriched_doc: dict) -> None:
        stored.append(enriched_doc)

    result = ingest_documents(
        raw_docs,
        config=config,
        embed_fn=embed_text,
        store_fn=store_fn,
    )
    print(f"インジェスト: {result.processed}件処理, {result.skipped}件スキップ, {result.errors}件エラー")

    embeddings = []
    docs_for_index = []
    for doc in stored:
        emb = doc.get("embedding")
        if emb:
            embeddings.append(emb)
            docs_for_index.append(doc)

    if not embeddings:
        print("埋め込みベクトルがありません。")
        return

    matrix = np.array(embeddings, dtype=np.float32)
    dim = matrix.shape[1]

    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(matrix)
    index.add(matrix)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    with open(DOCS_PATH, "wb") as f:
        pickle.dump(docs_for_index, f)

    print(f"FAISSインデックス構築完了: {index.ntotal}ベクトル, 次元={dim}")
    print(f"保存先: {INDEX_PATH}")


if __name__ == "__main__":
    build_index()
