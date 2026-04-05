"""RAGエンジン: FAISS検索 + ARF全機能パイプライン + OpenAI + Voyage AI

ARFの全機能を活用:
- search_fn: FAISSベクトル検索
- embed_fn: Voyage AI埋め込み
- llm_fn: OpenAIによる不確実候補のLLM検証（スコアブレンディング）
- predict_fn: MLP再ランキングモデルによるコスト最適化ルーティング
- rephrase_fn: 結果なし時のOpenAIクエリ言い換え
- preprocess_fn: クエリ正規化
- keyword_fn: キーワードマッチングとベクトル結果の統合
- moderate_fn: クエリ検証
- summarize_fn: OpenAI回答生成
- resolve_fn: 階層構造の親ドキュメント解決
- cache_lookup/cache_store/link_fn: インメモリ言い換えグラフキャッシュ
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

# インメモリ言い換えグラフキャッシュ
_query_cache: dict[str, dict] = {}

# MLPリランカーモデルのパス
RERANKER_PATH = os.path.join(os.path.dirname(__file__), "..", "index", "reranker.joblib")


# --------------------------------------------------------------------------
# クライアント・インデックス読み込み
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
        # IVFインデックスの場合、nprobeを設定
        if hasattr(_index, "nprobe"):
            _index.nprobe = min(64, _index.nlist // 4) if hasattr(_index, "nlist") else 16
        with open(DOCS_PATH, "rb") as f:
            _docs = pickle.load(f)
    return _index, _docs


def _load_predict_fn():
    """学習済みMLP再ランキングモデルを読み込み、predict_fnとして返す。"""
    if not os.path.exists(RERANKER_PATH):
        return None
    from arf.trainer import load_reranker
    return load_reranker(RERANKER_PATH)


# --------------------------------------------------------------------------
# ARF関数スロット
# --------------------------------------------------------------------------

def embed_query(text: str) -> list[float]:
    """Voyage AIでクエリ文字列を埋め込みベクトルに変換する。"""
    client = _get_voyage_client()
    result = client.embed([text], model=VOYAGE_MODEL, input_type="query")
    return result.embeddings[0]


def search_fn(embedding: list[float], top_k: int) -> list[tuple[dict, float]]:
    """FAISS類似度検索。"""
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
    """全インデックス文書に対するキーワードマッチング。

    タイトルまたは本文にクエリ語を含む文書を返す。
    ARFがベクトル検索結果と重複排除・統合する。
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
    """検索前にクエリテキストを正規化する。"""
    query = query.strip()
    query = re.sub(r"\s+", " ", query)
    # よくある質問パターンの末尾を除去
    query = query.replace("について教えて", "")
    query = query.replace("とは何ですか", "")
    query = query.replace("を説明してください", "")
    return query.strip()


def moderate_fn(query: str) -> bool:
    """基本的なクエリ検証。Trueなら安全。"""
    if not query or len(query.strip()) < 2:
        return False
    if len(query) > 1000:
        return False
    return True


def llm_fn(query: str, document: dict) -> str:
    """不確実候補に対するLLM関連性検証。

    0-9のスコア文字列を返す。ARFのscore_parserがパースし、
    検索スコアとブレンディングする。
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
    """結果なし時にOpenAIでクエリを言い換える。

    ARFが自動的にこれを呼び出し、言い換えたクエリで再検索する。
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
    """IDで親ドキュメントを検索し、階層構造を辿る。"""
    _, docs = _load_index()
    for doc in docs:
        if doc.get("id") == parent_id:
            return doc
    return None


def summarize_fn(query: str, doc, context_list) -> str:
    """OpenAIでクエリと検索結果から回答を生成する。"""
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
# キャッシュ関数（インメモリ言い換えグラフ）
# --------------------------------------------------------------------------

def cache_lookup(query: str) -> Optional[dict]:
    """言い換えグラフからキャッシュ結果を検索する。"""
    return _query_cache.get(query.lower())


def cache_store(query: str, results: list) -> None:
    """言い換えグラフにクエリ結果を保存する。"""
    _query_cache[query.lower()] = {"results": results}


def link_fn(source_query: str, target_query: str) -> None:
    """言い換えグラフで二つのクエリをリンクする。"""
    key = source_query.lower()
    node = _query_cache.get(key, {})
    node["next"] = target_query.lower()
    _query_cache[key] = node


# --------------------------------------------------------------------------
# パイプライン構築
# --------------------------------------------------------------------------

def get_pipeline() -> Pipeline:
    """ARFパイプラインを全機能スロットを接続して構築・取得する。"""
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
        min_score=0.10,
        accept_threshold=0.40,
        verify_threshold=0.20,
        gap=0.40,
    )

    has_openai = _get_openai_client() is not None
    predict_fn = _load_predict_fn()

    _pipeline = Pipeline(
        doc_config=config,
        triage=triage,
        # 必須: ベクトル検索と埋め込み
        search_fn=search_fn,
        embed_fn=embed_query,
        # MLP再ランキング（コスト最適化ルーティング）
        predict_fn=predict_fn,
        # LLM検証（不確実候補のスコアブレンディング）
        llm_fn=llm_fn if has_openai else None,
        # クエリ前処理・モデレーション
        preprocess_fn=preprocess_fn,
        moderate_fn=moderate_fn,
        # キーワードマッチング（ベクトル結果と統合）
        keyword_fn=keyword_fn,
        # 言い換え再試行
        rephrase_fn=rephrase_fn if has_openai else None,
        # 親ドキュメント解決
        resolve_fn=resolve_fn,
        # 回答生成
        summarize_fn=summarize_fn if has_openai else None,
        # 言い換えグラフキャッシュ
        cache_lookup=cache_lookup,
        cache_store=cache_store,
        link_fn=link_fn,
        # MLP確率ゾーン（低めに設定し、不確実な候補をLLM検証に回す）
        predict_zones=(0.02, 0.15),
    )
    return _pipeline


def query(user_query: str, top_k: int = 5) -> list[dict]:
    """RAGクエリを実行し結果を返す。"""
    pipeline = get_pipeline()
    return pipeline.run(user_query, top_k=top_k)
