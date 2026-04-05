# japanese-law-rag

Japanese law RAG search system using [Advanced RAG Framework (ARF)](https://github.com/jager47X/ARF), FAISS, and Streamlit.

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your OpenAI API key (optional — enables AI explanations):

```bash
cp .env.example .env
```

## Build Index

```bash
python -m backend.indexer
```

## Run

```bash
streamlit run app.py
```

## Architecture

- **Data**: Real Japanese law articles (Constitution, Civil Code, Penal Code, etc.) in `data/japanese_laws.json`
- **Embedding**: `intfloat/multilingual-e5-small` via sentence-transformers
- **Vector Store**: FAISS (inner product search)
- **RAG Pipeline**: ARF (`advanced-rag-framework`) handles ingestion, triage, and scoring
- **LLM**: OpenAI GPT-4o-mini for answer generation (optional)
- **Frontend**: Streamlit
