"""ARFのtrainerを使用してMLP再ランキングモデルを学習する。

既存の法令データから合成クエリ-ドキュメントペアを作成し、
ARFの15特徴量を抽出して、キャリブレーション済みMLP分類器を学習する。
学習済みモデルはパイプラインのpredict_fnとして保存される。
"""
import json
import os
import pickle
import sys

import faiss
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv

load_dotenv()

from arf import DocumentConfig
from arf.features import FeatureExtractor
from arf.trainer import train_reranker

from backend.indexer import DOCS_PATH, INDEX_PATH, VOYAGE_MODEL

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "index")
RERANKER_PATH = os.path.join(MODEL_DIR, "reranker.joblib")

# 合成クエリと関連ドキュメントID（正例）のマッピング
TRAINING_QUERIES = [
    ("戦争放棄について", ["kenpo_9"]),
    ("武力行使の禁止", ["kenpo_9"]),
    ("平和主義とは", ["kenpo_9"]),
    ("法の下の平等とは", ["kenpo_14"]),
    ("差別の禁止", ["kenpo_14"]),
    ("平等権について", ["kenpo_14"]),
    ("表現の自由について", ["kenpo_21"]),
    ("検閲の禁止", ["kenpo_21"]),
    ("言論の自由", ["kenpo_21"]),
    ("生存権とは", ["kenpo_25"]),
    ("健康で文化的な生活", ["kenpo_25"]),
    ("社会保障の義務", ["kenpo_25"]),
    ("基本的人権とは", ["kenpo_11"]),
    ("人権の永久不可侵", ["kenpo_11"]),
    ("幸福追求権", ["kenpo_13"]),
    ("個人の尊重", ["kenpo_13"]),
    ("憲法改正の手続き", ["kenpou_96"]),
    ("国民投票", ["kenpou_96"]),
    ("信義則とは", ["minpo_1"]),
    ("権利濫用の禁止", ["minpo_1"]),
    ("民法の基本原則", ["minpo_1"]),
    ("公序良俗違反", ["minpo_90"]),
    ("不法行為の損害賠償", ["minpo_709"]),
    ("過失責任", ["minpo_709"]),
    ("債務不履行", ["minpo_415"]),
    ("損害賠償請求", ["minpo_415", "minpo_709"]),
    ("不動産登記の対抗要件", ["minpo_177"]),
    ("物権変動", ["minpo_177"]),
    ("殺人罪の刑罰", ["keiho_199"]),
    ("人を殺した場合の罪", ["keiho_199"]),
    ("窃盗罪とは", ["keiho_235"]),
    ("他人の物を盗む", ["keiho_235"]),
    ("正当防衛の要件", ["keiho_36"]),
    ("過剰防衛", ["keiho_36"]),
    ("急迫不正の侵害", ["keiho_36"]),
    ("労働時間の上限", ["rodoho_32"]),
    ("週40時間労働", ["rodoho_32"]),
    ("労働条件の基本原則", ["rodoho_1"]),
    ("商法の適用範囲", ["shoho_1"]),
    ("商慣習", ["shoho_1"]),
    ("会社法の目的", ["kaishaho_1"]),
    ("会社の設立", ["kaishaho_1"]),
    ("逮捕状による逮捕", ["keisoho_199"]),
    ("通常逮捕の要件", ["keisoho_199"]),
]


def load_docs_and_index():
    """保存済みドキュメントとFAISSインデックスを読み込む。"""
    with open(DOCS_PATH, "rb") as f:
        docs = pickle.load(f)
    index = faiss.read_index(INDEX_PATH)
    return docs, index


def embed_query(text: str) -> list[float]:
    """Voyage AIでクエリを埋め込みベクトルに変換する。"""
    import voyageai
    client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    result = client.embed([text], model=VOYAGE_MODEL, input_type="query")
    return result.embeddings[0]


def generate_training_data():
    """合成クエリ-ドキュメントペアから特徴量ベクトルとラベルを生成する。"""
    docs, index = load_docs_and_index()

    config = DocumentConfig(
        id_field="id",
        title_field="title",
        text_fields=["text", "summary"],
        hierarchy=["chapter", "article"],
    )
    extractor = FeatureExtractor(config)

    X = []
    y = []

    for query_text, relevant_ids in TRAINING_QUERIES:
        # クエリ埋め込み
        q_emb = embed_query(query_text)
        q_vec = np.array([q_emb], dtype=np.float32)
        faiss.normalize_L2(q_vec)

        # 全ドキュメントに対するFAISSスコア取得
        scores, indices = index.search(q_vec, index.ntotal)

        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            candidates.append((docs[idx], float(score)))

        if not candidates:
            continue

        # 各候補の特徴量を抽出
        features_batch = extractor.extract_batch(
            query=query_text,
            results=candidates,
            query_embedding=q_emb,
        )

        for (doc, score), features in zip(candidates, features_batch):
            vec = extractor.to_vector(features)
            label = 1 if doc["id"] in relevant_ids else 0
            X.append(vec)
            y.append(label)

    return np.array(X), np.array(y)


def train():
    """MLP再ランキングモデルを学習して保存する。"""
    print("学習データ生成中...")
    X, y = generate_training_data()
    print(f"学習データ: {X.shape[0]}サンプル, {X.shape[1]}特徴量")
    print(f"  正例: {y.sum()}, 負例: {(1 - y).sum()}")

    result = train_reranker(
        X, y,
        architecture=(64, 32, 16),
        max_iter=500,
        calibrate=True,
        feature_names=FeatureExtractor.feature_names(),
        save_path=RERANKER_PATH,
    )

    print(f"評価指標: {result['metrics']}")
    print(f"モデル保存先: {RERANKER_PATH}")


if __name__ == "__main__":
    train()
