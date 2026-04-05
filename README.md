# japanese-law-rag

[Advanced RAG Framework (ARF)](https://github.com/jager47X/ARF) + FAISS + LangChain + FastAPI による日本法令RAGチャットシステム。

## セットアップ

```bash
pip install -r requirements.txt
```

`.env.example` を `.env` にコピーしてAPIキーを設定:

```bash
cp .env.example .env
```

## 法令データ取得

e-Gov法令APIから全法令（約9,300件）をダウンロードし `data/japanese_laws.json` に保存:

```bash
# 全法令を一括ダウンロード（推奨）
python -m backend.fetch_laws

# 憲法・法律のみ
python -m backend.fetch_laws --category 2

# テスト用に100件まで
python -m backend.fetch_laws --limit 100

# API経由で取得（フォールバック）
python -m backend.fetch_laws --api --category 2
```

カテゴリ: 1=全法令, 2=憲法・法律, 3=政令・勅令, 4=府省令・規則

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

- **データ**: e-Gov法令API経由で取得した全法令条文（約9,300法令） `data/japanese_laws.json`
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
- **チャット**: LangChain（会話履歴管理・RAG統合）
- **LLM**: OpenAI GPT-4o-mini（回答生成・関連性検証）
- **フロントエンド**: FastAPI + チャットUI（バニラHTML/JS）
