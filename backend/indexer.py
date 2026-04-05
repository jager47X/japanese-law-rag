"""ARFを使用してFAISSインデックスを構築・保存する。

大規模データセット（数万条文）に対応するため、
Voyage AIの埋め込みをバッチ処理で行う。
"""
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
EMBED_BATCH_SIZE = 128  # Voyage AIのバッチ上限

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


def embed_texts_batch(texts: list[str]) -> list[list[float]]:
    """Voyage AIでテキストをバッチ埋め込みする。"""
    client = get_client()
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        result = client.embed(batch, model=VOYAGE_MODEL, input_type="document")
        all_embeddings.extend(result.embeddings)
        if i + EMBED_BATCH_SIZE < len(texts):
            print(f"\r  埋め込み: {min(i + EMBED_BATCH_SIZE, len(texts))}/{len(texts)}", end="", flush=True)
    if len(texts) > EMBED_BATCH_SIZE:
        print()
    return all_embeddings


def build_index() -> None:
    """法令データを読み込み、ARFでインジェストし、FAISSインデックスを構築する。"""
    with open(DATA_PATH, encoding="utf-8") as f:
        raw_docs = json.load(f)

    print(f"法令データ読み込み: {len(raw_docs)}件")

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

    # 大規模データ: IVFインデックスを使用（1万以上のベクトル）
    if matrix.shape[0] >= 10000:
        nlist = min(int(np.sqrt(matrix.shape[0])), 1024)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        faiss.normalize_L2(matrix)
        index.train(matrix)
        index.add(matrix)
        index.nprobe = min(nlist // 4, 64)
        print(f"IVFインデックス構築: nlist={nlist}, nprobe={index.nprobe}")
    else:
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
