"""オフラインテスト: ランダム埋め込みで既存データのパイプラインを検証する。

外部API不要。FAISSインデックス構築 → 10クエリのテストを実行する。
"""
import json
import os
import pickle
import sys
import re
import numpy as np
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "japanese_laws.json")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "index")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
DOCS_PATH = os.path.join(INDEX_DIR, "documents.pkl")

EMBED_DIM = 256  # テスト用の低次元


def deterministic_embed(text: str) -> list[float]:
    """テキストのハッシュに基づく決定的な疑似埋め込み。

    同じテキストは同じベクトル、類似テキストはある程度近いベクトルを返す。
    """
    np.random.seed(hash(text) % (2**31))
    vec = np.random.randn(EMBED_DIM).astype(np.float32)
    # テキスト中のキーワードで次元を偏らせる（類似性のシミュレーション）
    keywords = {
        "憲法": 0, "法律": 1, "民法": 2, "刑法": 3, "労働": 4,
        "商法": 5, "会社": 6, "刑事": 7, "平等": 8, "自由": 9,
        "人権": 10, "戦争": 11, "平和": 12, "損害": 13, "賠償": 14,
        "窃盗": 15, "殺人": 16, "防衛": 17, "権利": 18, "義務": 19,
        "表現": 20, "検閲": 21, "生存": 22, "労働時間": 23, "債務": 24,
        "不動産": 25, "登記": 26, "改正": 27, "国民投票": 28, "逮捕": 29,
    }
    for kw, dim_idx in keywords.items():
        if kw in text:
            vec[dim_idx] += 3.0
    return vec.tolist()


def build_test_index():
    """テスト用FAISSインデックスを構築する。"""
    with open(DATA_PATH, encoding="utf-8") as f:
        raw_docs = json.load(f)

    print(f"法令データ: {len(raw_docs)}件")

    docs_for_index = []
    embeddings = []

    for doc in raw_docs:
        text = f"{doc.get('title', '')} {doc.get('text', '')}"
        emb = deterministic_embed(text)
        doc["embedding"] = emb
        embeddings.append(emb)
        docs_for_index.append(doc)

    matrix = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(matrix)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(docs_for_index, f)

    print(f"テストインデックス構築完了: {index.ntotal}ベクトル")
    return index, docs_for_index


def search(query: str, index, docs, top_k=3):
    """テスト用検索関数。"""
    q_emb = np.array([deterministic_embed(query)], dtype=np.float32)
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append((docs[idx], float(score)))
    return results


def keyword_search(query: str, docs, top_k=3):
    """キーワードマッチング。"""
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
    return results[:top_k]


TEST_QUERIES = [
    ("表現の自由について", "kenpo_21"),
    ("殺人罪の刑罰は？", "keiho_199"),
    ("正当防衛の要件", "keiho_36"),
    ("不法行為の損害賠償", "minpo_709"),
    ("労働時間の上限", "rodoho_32"),
    ("法の下の平等", "kenpo_14"),
    ("戦争放棄とは", "kenpo_9"),
    ("債務不履行の損害賠償", "minpo_415"),
    ("窃盗罪について", "keiho_235"),
    ("会社法の目的", "kaishaho_1"),
]


def main():
    print("=" * 60)
    print("オフラインテスト: 10クエリの検索精度検証")
    print("=" * 60)

    index, docs = build_test_index()

    vector_hits = 0
    keyword_hits = 0
    combined_hits = 0

    for i, (query, expected_id) in enumerate(TEST_QUERIES):
        print(f"\n--- クエリ {i+1}: {query} ---")
        print(f"    期待ID: {expected_id}")

        # ベクトル検索
        vec_results = search(query, index, docs, top_k=5)
        vec_ids = [r[0]["id"] for r in vec_results]
        vec_hit = expected_id in vec_ids
        if vec_hit:
            vector_hits += 1
            vec_rank = vec_ids.index(expected_id) + 1
        else:
            vec_rank = "-"

        # キーワード検索
        kw_results = keyword_search(query, docs, top_k=5)
        kw_ids = [r[0]["id"] for r in kw_results]
        kw_hit = expected_id in kw_ids
        if kw_hit:
            keyword_hits += 1

        # 統合（重複排除、ベクトル優先）
        combined_ids = list(dict.fromkeys(vec_ids + kw_ids))[:5]
        comb_hit = expected_id in combined_ids
        if comb_hit:
            combined_hits += 1

        print(f"    ベクトル検索: {'HIT' if vec_hit else 'MISS'} (順位: {vec_rank})")
        print(f"      Top-5: {vec_ids}")
        for r in vec_results[:3]:
            print(f"        {r[0]['id']}: {r[0]['title'][:40]} (スコア: {r[1]:.3f})")

        print(f"    キーワード検索: {'HIT' if kw_hit else 'MISS'}")
        print(f"      Top-5: {kw_ids}")

        print(f"    統合結果: {'HIT' if comb_hit else 'MISS'}")

    print("\n" + "=" * 60)
    print("テスト結果サマリー")
    print("=" * 60)
    total = len(TEST_QUERIES)
    print(f"  ベクトル検索 Top-5 精度: {vector_hits}/{total} ({vector_hits/total*100:.0f}%)")
    print(f"  キーワード検索 Top-5 精度: {keyword_hits}/{total} ({keyword_hits/total*100:.0f}%)")
    print(f"  統合検索 Top-5 精度: {combined_hits}/{total} ({combined_hits/total*100:.0f}%)")

    if combined_hits == total:
        print("\n全クエリで正しい条文を検索できました。")
    else:
        missed = [q for q, eid in TEST_QUERIES
                  if eid not in list(dict.fromkeys(
                      [r[0]["id"] for r in search(q, index, docs, 5)] +
                      [r[0]["id"] for r in keyword_search(q, docs, 5)]
                  ))[:5]]
        print(f"\n検索失敗クエリ: {missed}")
        print("注: テスト用の疑似埋め込みのため、実際のVoyage AI埋め込みでは精度が向上します。")


if __name__ == "__main__":
    main()
