# japanese-law-rag

[Advanced RAG Framework (ARF)](https://github.com/jager47X/ARF) + FAISS + FastAPI による日本法令RAG検索システム。

## セットアップ

```bash
pip install -r requirements.txt
```

`.env.example` を `.env` にコピーしてAPIキーを設定:

```bash
cp .env.example .env
```

## インデックス構築

```bash
python -m backend.indexer
```

## MLP再ランキングモデル学習

```bash
python -m backend.train_reranker
```

## 起動

```bash
python app.py
```

ブラウザで http://localhost:8000 を開く。

## アーキテクチャ

- **データ**: 日本の実際の法令条文（憲法・民法・刑法等） `data/japanese_laws.json`
- **埋め込み**: Voyage AI `voyage-3-large`（1024次元）
- **ベクトル検索**: FAISS（内積検索）
- **RAGパイプライン**: ARF（`advanced-rag-framework`）全機能活用
  - ベクトル検索 + キーワードマッチング統合
  - MLPリランカーによるコスト最適化ルーティング
  - LLM検証（不確実候補のスコアブレンディング）
  - クエリ言い換え再試行
  - 言い換えグラフキャッシュ
  - クエリ前処理・モデレーション
  - 階層構造の親ドキュメント解決
- **LLM**: OpenAI GPT-4o-mini（回答生成・関連性検証）
- **フロントエンド**: FastAPI + バニラHTML/JS
